import asyncio
import json
import threading
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from subprocess import TimeoutExpired

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from services.api.app.durable_state import DurableState
from services.api.app.models import (
    ArtifactRecord,
    CacheEntryRecord,
    CacheGrantRecord,
    ContextManifestRecord,
    QueueItemRecord,
    RunRecord,
    TaskCapabilityRecord,
    TaskRecord,
    TemporalRunRecord,
    TemporalTaskAttemptRecord,
    ToolCallRecord,
    TraceEventRecord,
    UsageRecord,
)
from services.api.app.providers import ModelProvider, ProviderResult
from services.api.app.runtime import RunService
from services.api.app.schemas import RunCreate
from services.api.app.tools import ToolGateway
from services.api.tests.test_durable_admission import admission_db as admission_db
from services.api.tests.test_durable_ownership import bind_run, only_item, uid
from services.api.tests.test_runtime import UnchangedVersionControl
from services.worker.durable_contracts import (
    AdvanceRequest,
    AdvanceStatus,
    CoordinatorState,
    DiagnosticCode,
    EffectKind,
    EffectPhase,
    InspectRequest,
    InspectStatus,
    TargetKind,
)


class DeliveryDied(BaseException):
    """Simulate loss of the delivery without its in-process failure handler."""


class ScriptedProvider(ModelProvider):
    def __init__(self):
        self.steps = []
        self.calls = []
        self.observe = None

    async def generate(self, prompt, model):
        index = len(self.calls)
        self.calls.append((prompt, model))
        if self.observe is not None:
            await self.observe(index)
        candidate = self.steps[index]
        if isinstance(candidate, BaseException):
            raise candidate
        return ProviderResult(candidate, 2, 3, "internally_metered")


@dataclass
class Scenario:
    factory: object
    service: RunService
    provider: ScriptedProvider
    settings: object
    request: AdvanceRequest
    authority: object
    task_id: str
    workspace: Path

    async def advance(self, *, fresh=False, admission_open=lambda: True):
        authority = replace(self.authority, delivery_uuid=uid()) if fresh else self.authority
        return (await self.service.advance_run(
            self.request, authority=authority, admission_open=admission_open,
        )).status

    async def inspect(self):
        return (await self.service.inspect_run(
            InspectRequest(self.request.run_uuid, self.request.first_chain_uuid),
            authority=self.authority,
        )).status

    async def rows(self):
        async with self.factory() as session:
            return (
                await session.get(TemporalTaskAttemptRecord, self.request.target_uuid),
                await session.get(TaskRecord, self.task_id),
                await session.get(QueueItemRecord, self.request.target_uuid),
                await session.get(RunRecord, self.request.run_uuid),
                await session.get(TemporalRunRecord, self.request.run_uuid),
            )

    async def receipts(self, model):
        async with self.factory() as session:
            return list((await session.scalars(select(model).where(
                model.run_id == self.request.run_uuid,
            ))).all())

    async def expire(self):
        async with self.factory.begin() as session:
            attempt = await session.get(TemporalTaskAttemptRecord, self.request.target_uuid)
            item = await session.get(QueueItemRecord, self.request.target_uuid)
            expired = datetime.now(UTC) - timedelta(seconds=1)
            item.lease_expires_at = attempt.owner_expires_at = expired

@pytest.fixture
async def scenario(admission_db, tmp_path):
    factory, settings = admission_db
    settings.code_context_enabled = False
    settings.max_task_attempts = 2
    settings.max_tool_calls_per_task = 2
    provider = ScriptedProvider()
    service = RunService(provider, False, UnchangedVersionControl())
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    try:
        run = await service.create(RunCreate(
            objective="Synthetic effect test", workspace_root=str(workspace),
            approve_write_tools=True,
        ))
        authority, chain = await bind_run(factory, settings, run.id)
        item = await only_item(factory, run.id)
        async with factory.begin() as session:
            capability = await session.scalar(select(TaskCapabilityRecord).where(
                TaskCapabilityRecord.task_id == item.task_id,
            ))
            capability.permissions = [
                "model:invoke", "tool:workspace.write_file", "tool:workspace.run_command",
            ]
        yield Scenario(
            factory, service, provider, settings,
            AdvanceRequest(run.id, chain, TargetKind.TASK, item.id, 1),
            authority, item.task_id, workspace,
        )
    finally:
        await service.aclose()


def tool(name, arguments, key=None):
    return "TOOL_CALL: " + json.dumps({
        "name": name, "arguments": arguments, "idempotency_key": key,
    })


def write(content="one", key="write-1"):
    return tool("workspace.write_file", {"path": "result.txt", "content": content}, key)


command = tool("workspace.run_command", {"command": ["npm", "test"]})


async def grant_handoff(scenario, shape, content):
    run_id = scenario.request.run_uuid
    async with scenario.factory.begin() as session:
        capability = await session.scalar(select(TaskCapabilityRecord).where(
            TaskCapabilityRecord.task_id == scenario.task_id,
        ))
        if "read:granted-artifacts" not in capability.permissions:
            capability.permissions = [*capability.permissions, "read:granted-artifacts"]
        source = TaskRecord(
            run_id=run_id, objective="Synthetic upstream task", dependencies=[],
            model_profile="fast", status="succeeded", output=content,
        )
        session.add(source)
        await session.flush()
        entry = CacheEntryRecord(
            run_id=run_id, source_task_id=source.id, output=content, state="validated",
        )
        session.add(entry)
        await session.flush()
        item_id = f"cache:{entry.id}"
        if shape == "artifact":
            artifact = ArtifactRecord(
                run_id=run_id, source_task_id=source.id, cache_entry_id=entry.id,
                content=content, content_hash=sha256(content.encode()).hexdigest(),
            )
            session.add(artifact)
            await session.flush()
            item_id = f"artifact:{artifact.id}"
        grant = CacheGrantRecord(
            run_id=run_id, recipient=f"task:{scenario.task_id}", entry_ids=[entry.id],
            purpose="synthetic upstream handoff",
        )
        session.add(grant)
        await session.flush()
        return capability.id, grant.id, item_id


@pytest.mark.parametrize("change", ["capability", "grant"])
@pytest.mark.parametrize("shape", ["artifact", "legacy_cache_entry"])
@pytest.mark.parametrize("boundary", ["first_marker", "committed_marker", "tool_loop", "fallback"])
async def test_provider_admission_rechecks_selected_handoff(
    scenario, monkeypatch, change, shape, boundary,
):
    handoff = "synthetic-granted-upstream-evidence"
    if boundary == "first_marker":
        scenario.settings.context_token_budget = 64
        handoff += " extended context" * 100
    capability_id, grant_id, item_id = await grant_handoff(scenario, shape, handoff)
    scenario.settings.max_task_attempts = 2 if boundary == "fallback" else 1
    scenario.provider.steps = {
        "first_marker": [], "committed_marker": [], "tool_loop": [write()], "fallback": [" "],
    }[boundary]
    expected_calls = len(scenario.provider.steps)
    target = {"fallback": (2, 1), "tool_loop": (1, 3)}.get(boundary, (1, 1))
    visited = []
    admit = DurableState.admit_task_effect

    async def withdraw_at_provider(state, claim, outer, inner, kind, **kwargs):
        if kind is not EffectKind.PROVIDER or (outer, inner) != target:
            return await admit(state, claim, outer, inner, kind, **kwargs)
        if boundary == "committed_marker":
            effect = await admit(state, claim, outer, inner, kind, **kwargs)
            attempt, *_ = await scenario.rows()
            assert effect is not None and attempt.effect_phase == EffectPhase.ADMITTED
        manifest, = await scenario.receipts(ContextManifestRecord)
        selected, = [item for item in manifest.selected if item["id"] == item_id]
        if boundary == "first_marker":
            assert selected["metadata"]["compacted"] == "true"
        async with scenario.factory.begin() as session:
            if change == "capability":
                capability = await session.get(TaskCapabilityRecord, capability_id)
                capability.permissions = [p for p in capability.permissions
                                          if p != "read:granted-artifacts"]
            else:
                grant = await session.get(CacheGrantRecord, grant_id)
                other_run = RunRecord(
                    objective="Other synthetic run", token_limit=100, cost_limit_usd=1,
                )
                session.add(other_run)
                await session.flush()
                session.add_all([
                    CacheGrantRecord(run_id=grant.run_id, recipient=f"task:{uid()}",
                                     entry_ids=list(grant.entry_ids), purpose="other task"),
                    CacheGrantRecord(run_id=other_run.id, recipient=grant.recipient,
                                     entry_ids=list(grant.entry_ids), purpose="other run"),
                ])
                grant.entry_ids = []
        visited.append((outer, inner))
        if boundary == "committed_marker":
            return effect
        return await admit(state, claim, outer, inner, kind, **kwargs)

    monkeypatch.setattr(DurableState, "admit_task_effect", withdraw_at_provider)
    expected_status = (
        AdvanceStatus.BLOCKED if boundary == "committed_marker" else AdvanceStatus.PROGRESSED
    )
    assert await scenario.advance() is expected_status
    assert visited == [target]
    assert len(scenario.provider.calls) == expected_calls
    assert all(handoff in prompt for prompt, _ in scenario.provider.calls)
    receipts = await scenario.receipts(UsageRecord)
    assert [receipt.total_tokens for receipt in receipts] == [5] * expected_calls
    attempt, task, *_ = await scenario.rows()
    assert attempt.effect_phase == (
        EffectPhase.UNCERTAIN if boundary == "committed_marker" else EffectPhase.SETTLED
    )
    assert task.output is None
    if boundary == "tool_loop":
        assert (scenario.workspace / "result.txt").read_text() == "one"
        assert len(await scenario.receipts(ToolCallRecord)) == 1


@pytest.mark.parametrize("change", ["none", "unused_grant", "unused_capability"])
async def test_only_selected_handoffs_require_current_grants(scenario, monkeypatch, change):
    handoff = "synthetic-upstream-evidence"
    if change == "unused_capability":
        scenario.settings.context_token_budget = 16
        handoff *= 20
    capability_id, grant_id, item_id = await grant_handoff(scenario, "legacy_cache_entry", handoff)
    if change == "unused_grant":
        scenario.settings.context_token_budget = 24
        _, grant_id, item_id = await grant_handoff(scenario, "legacy_cache_entry", "omit" * 100)
    scenario.provider.steps = ["Complete"]
    prepare = scenario.service._prepare_task

    async def check_then_edit(*args, **kwargs):
        prepared = await prepare(*args, **kwargs)
        manifest, = await scenario.receipts(ContextManifestRecord)
        expected_items = manifest.selected if change == "none" else manifest.omitted
        assert item_id in {item["id"] for item in expected_items}
        async with scenario.factory.begin() as session:
            if change == "unused_grant":
                grant = await session.get(CacheGrantRecord, grant_id)
                grant.entry_ids = []
            if change == "unused_capability":
                capability = await session.get(TaskCapabilityRecord, capability_id)
                capability.permissions = [p for p in capability.permissions
                                          if p != "read:granted-artifacts"]
        return prepared

    monkeypatch.setattr(scenario.service, "_prepare_task", check_then_edit)
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    (prompt, _), = scenario.provider.calls
    assert (handoff in prompt) is (change != "unused_capability")
    assert (await scenario.rows())[1].output == "Complete"


async def test_a1_t2_three_providers_and_receipt_reuse(scenario, monkeypatch):
    scenario.settings.max_task_attempts = 1
    scenario.provider.steps = [write(), write(), "Complete"]
    observed = []
    gateway_execute = ToolGateway.execute
    loop = asyncio.get_running_loop()

    async def verify(kind, inner):
        attempt, _, _, _, _ = await scenario.rows()
        assert (attempt.attempt_cap, attempt.outer_attempt, attempt.inner_step) == (1, 1, inner)
        assert attempt.effect_kind == kind and attempt.effect_phase == EffectPhase.ADMITTED
        assert attempt.uncheckpointed_work
        observed.append((kind, inner))

    async def provider_observe(index):
        await verify(EffectKind.PROVIDER, (1, 3, 4)[index])

    def gateway_observe(self, *args):
        asyncio.run_coroutine_threadsafe(verify(EffectKind.TOOL, 2), loop).result()
        return gateway_execute(self, *args)

    scenario.provider.observe = provider_observe
    monkeypatch.setattr(ToolGateway, "execute", gateway_observe)
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    assert observed == [
        (EffectKind.PROVIDER, 1), (EffectKind.TOOL, 2),
        (EffectKind.PROVIDER, 3), (EffectKind.PROVIDER, 4),
    ]
    attempt, task, queue, *_ = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.SETTLED and not attempt.uncheckpointed_work
    assert task.output == "Complete" and queue.status == "completed"
    assert [entry.total_tokens for entry in await scenario.receipts(UsageRecord)] == [5, 5, 5]
    assert len(await scenario.receipts(ToolCallRecord)) == 1
    assert len(await scenario.receipts(ArtifactRecord)) == 1
    assert len(await scenario.receipts(CacheGrantRecord)) == 1
    assert (scenario.workspace / "result.txt").read_text() == "one"
    assert await scenario.advance(fresh=True) is AdvanceStatus.REUSED
    assert len(scenario.provider.calls) == 3


async def test_invalid_write_preimage_records_and_reuses_failed_receipt(scenario, monkeypatch):
    scenario.settings.max_task_attempts = 1
    invalid = tool("workspace.write_file", {"content": "synthetic"}, "invalid-write")
    scenario.provider.steps = [invalid, invalid, "Handled the tool failure."]
    captures = []
    capture = ToolGateway._capture_preimage

    def observe_preimage(self, request):
        captures.append(request.idempotency_key)
        return capture(self, request)

    def unexpected_dispatch(*args):
        pytest.fail("Invalid preimage input reached tool dispatch")

    monkeypatch.setattr(ToolGateway, "_capture_preimage", observe_preimage)
    monkeypatch.setattr(ToolGateway, "_dispatch", unexpected_dispatch)
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    assert captures == ["invalid-write"]
    assert not list(scenario.workspace.iterdir())
    attempt, task, queue, _, registration = await scenario.rows()
    assert (attempt.outer_attempt, attempt.effect_phase) == (1, EffectPhase.SETTLED)
    assert registration.uncertainty_code is None
    assert task.output == "Handled the tool failure." and queue.status == "completed"
    receipt, = await scenario.receipts(ToolCallRecord)
    assert (receipt.status, receipt.idempotency_key) == ("failed", "invalid-write")
    assert receipt.result_excerpt == "path must be a non-empty string."
    assert receipt.approval_state == "approved" and receipt.side_effect
    assert receipt.rollback_status == "not_required" and receipt.rollback_json == {}
    assert [entry.total_tokens for entry in await scenario.receipts(UsageRecord)] == [5, 5, 5]
    for prompt, _ in scenario.provider.calls[1:]:
        assert "Tool status: failed" in prompt
        assert receipt.result_excerpt in prompt
    assert await scenario.advance(fresh=True) is AdvanceStatus.REUSED
    assert len(scenario.provider.calls) == 3


@pytest.mark.parametrize("failure", ["unreadable_preimage", "oversized_postimage"])
async def test_ambiguous_write_capture_does_not_publish_a_receipt(scenario, failure):
    path = scenario.workspace / "result.txt"
    if failure == "unreadable_preimage":
        expected = b"\xff"
        path.write_bytes(expected)
        request = write()
    else:
        old = "prefix a suffix"
        path.write_text(old)
        # The replacement meets the 500,000-character input limit but the rewritten
        # result exceeds the 2,000,000-byte limit during rollback capture.
        new = "\U0001f642" * 500_000
        expected = old.replace("a", new).encode()
        async with scenario.factory.begin() as session:
            capability = await session.scalar(select(TaskCapabilityRecord).where(
                TaskCapabilityRecord.task_id == scenario.task_id,
            ))
            capability.permissions = [*capability.permissions, "tool:workspace.replace_text"]
        request = tool("workspace.replace_text", {
            "path": path.name, "old": "a", "new": new,
        }, "oversized-postimage")
    scenario.provider.steps = [request, "Unexpected continuation"]

    assert await scenario.advance() is AdvanceStatus.BLOCKED
    attempt, task, _, _, registration = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.UNCERTAIN
    assert registration.uncertainty_code == DiagnosticCode.TOOL_OUTCOME_UNKNOWN
    assert task.output is None and path.read_bytes() == expected
    assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED
    assert len(scenario.provider.calls) == 1 and path.read_bytes() == expected
    assert not await scenario.receipts(ToolCallRecord)
    assert [entry.total_tokens for entry in await scenario.receipts(UsageRecord)] == [5]


async def test_known_invalid_fallback_spends_next_outer_and_preserves_usage(scenario):
    scenario.provider.steps = [" ", "Recovered"]
    seen = []

    async def observe(_):
        attempt, *_ = await scenario.rows()
        seen.append((attempt.outer_attempt, attempt.inner_step, attempt.effect_phase))
    scenario.provider.observe = observe
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    assert seen == [(1, 1, EffectPhase.ADMITTED), (2, 1, EffectPhase.ADMITTED)]
    assert [model for _, model in scenario.provider.calls] == [
        scenario.settings.model_for("fast"), scenario.settings.fallback_for(),
    ]
    assert [row.total_tokens for row in await scenario.receipts(UsageRecord)] == [5, 5]
    assert (await scenario.rows())[1].output == "Recovered"


@pytest.mark.parametrize("boundary", ["before_marker", "after_marker", "after_effect"])
async def test_provider_death_boundaries(scenario, monkeypatch, boundary):
    scenario.settings.max_task_attempts = 1
    scenario.provider.steps = ["Complete"]
    admit = DurableState.admit_task_effect

    async def lose_delivery(self, *args, **kwargs):
        if boundary == "after_marker":
            effect = await admit(self, *args, **kwargs)
            assert effect.kind is EffectKind.PROVIDER
        raise DeliveryDied

    async def after_effect(_):
        attempt, *_ = await scenario.rows()
        assert attempt.effect_phase == EffectPhase.ADMITTED
        raise DeliveryDied

    if boundary == "after_effect":
        scenario.provider.observe = after_effect
    else:
        monkeypatch.setattr(DurableState, "admit_task_effect", lose_delivery)
    with pytest.raises(DeliveryDied):
        await scenario.advance()
    attempt, task, _, _, run = await scenario.rows()
    assert attempt.outer_attempt == 1 and task.output is None and run.uncertainty_code is None
    assert attempt.effect_phase == (
        EffectPhase.PRISTINE if boundary == "before_marker" else EffectPhase.ADMITTED
    )
    assert len(scenario.provider.calls) == int(boundary == "after_effect")
    assert await scenario.advance(fresh=True) is AdvanceStatus.WAITING
    assert await scenario.inspect() is InspectStatus.WAITING
    await scenario.expire()
    if boundary == "before_marker":
        assert await scenario.inspect() is InspectStatus.READY
        monkeypatch.setattr(DurableState, "admit_task_effect", admit)
        assert await scenario.advance(fresh=True) is AdvanceStatus.PROGRESSED
        attempt, task, *_ = await scenario.rows()
        assert (attempt.outer_attempt, attempt.claim_epoch, task.output) == (1, 2, "Complete")
    else:
        assert await scenario.inspect() is InspectStatus.BLOCKED
        assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED
        attempt, task, _, run, registration = await scenario.rows()
        assert attempt.effect_phase == EffectPhase.UNCERTAIN and task.output is None
        assert run.status == "failed"
        assert registration.uncertainty_code == DiagnosticCode.PROVIDER_OUTCOME_UNKNOWN
        assert not await scenario.receipts(UsageRecord)
        assert len(scenario.provider.calls) == int(boundary == "after_effect")


@pytest.mark.parametrize("result_text", [command, tool("git.status", {})])
async def test_sticky_after_command_forbids_restart_on_later_invalid(
    scenario, monkeypatch, result_text,
):
    commands = []
    loop = asyncio.get_running_loop()
    async with scenario.factory.begin() as session:
        capability = await session.scalar(select(TaskCapabilityRecord).where(
            TaskCapabilityRecord.task_id == scenario.task_id,
        ))
        capability.permissions = [*capability.permissions, "tool:git.status"]

    def run_command(self, argv, cwd):
        attempt, *_ = asyncio.run_coroutine_threadsafe(scenario.rows(), loop).result()
        assert attempt.effect_kind == EffectKind.COMMAND
        assert attempt.effect_phase == EffectPhase.ADMITTED
        commands.append(argv)
        (cwd / "command-effect.txt").write_text("one")
        return "exit_code=0"

    scenario.provider.steps = [result_text, " ", "Wrong fallback"]
    monkeypatch.setattr(ToolGateway, "_run", run_command)
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    attempt, task, _, _, registration = await scenario.rows()
    assert (attempt.outer_attempt, attempt.inner_step, attempt.effect_phase) == (
        1, 3, EffectPhase.SETTLED,
    )
    assert task.status == "failed" and task.output is None and registration.uncertainty_code is None
    assert len(scenario.provider.calls) == 2 and len(commands) == 1
    assert [row.total_tokens for row in await scenario.receipts(UsageRecord)] == [5, 5]
    receipt, = await scenario.receipts(ToolCallRecord)
    assert receipt.side_effect is False
    assert (scenario.workspace / "command-effect.txt").read_text() == "one"

@pytest.mark.parametrize("receipt", ["first_usage", "tool", "output"])
async def test_committed_write_with_lost_ack_is_proven_once(scenario, monkeypatch, receipt):
    scenario.provider.steps = [write(), "Complete"]
    lost = []

    async def commit(session):
        attempt = await session.get(
            TemporalTaskAttemptRecord, scenario.request.target_uuid,
        )
        matches = {
            "first_usage": attempt.inner_step == 1 and attempt.effect_phase == EffectPhase.RECORDED,
            "tool": attempt.inner_step == 2 and attempt.effect_phase == EffectPhase.RECORDED,
            "output": attempt.effect_phase == EffectPhase.SETTLED,
        }
        await session.commit()
        if matches[receipt] and not lost:
            lost.append((attempt.outer_attempt, attempt.inner_step))
            return False
        return True

    monkeypatch.setattr(scenario.service, "_commit_durable_write", commit)
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    assert lost == [(1, {"first_usage": 1, "tool": 2, "output": 3}[receipt])]
    assert await scenario.advance(fresh=True) is AdvanceStatus.REUSED
    assert (await scenario.rows())[1].output == "Complete"
    assert len(scenario.provider.calls) == 2
    assert len(await scenario.receipts(UsageRecord)) == 2
    assert len(await scenario.receipts(ToolCallRecord)) == 1
    assert len(await scenario.receipts(ArtifactRecord)) == 1
    assert (scenario.workspace / "result.txt").read_text() == "one"


async def test_output_commit_without_evidence_stops(scenario, monkeypatch):
    scenario.provider.steps = ["Complete"]

    async def no_ack(session):
        await session.rollback()
        return False

    monkeypatch.setattr(scenario.service, "_commit_durable_write", no_ack)
    assert await scenario.advance() is AdvanceStatus.BLOCKED
    assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED
    attempt, task, _, _, registration = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.UNCERTAIN and task.output is None
    assert registration.uncertainty_code == DiagnosticCode.TASK_COMMIT_UNKNOWN
    assert len(scenario.provider.calls) == 1
    assert not await scenario.receipts(UsageRecord)
    assert not await scenario.receipts(ArtifactRecord)


@pytest.mark.parametrize(("response", "kind", "diagnostic"), [
    (write(), EffectKind.TOOL, DiagnosticCode.TOOL_OUTCOME_UNKNOWN),
    (command, EffectKind.COMMAND, DiagnosticCode.COMMAND_OUTCOME_UNKNOWN),
])
@pytest.mark.parametrize("boundary", ["before_marker", "after_marker", "after_effect"])
async def test_tool_and_command_death_boundaries(
    scenario, monkeypatch, response, kind, diagnostic, boundary,
):
    scenario.provider.steps = [response, "Duplicate"]
    gateway = ToolGateway.execute
    admit = DurableState.admit_task_effect
    observed = []
    loop = asyncio.get_running_loop()

    async def lose_delivery(self, *args, **kwargs):
        expected_kind = args[3]
        if expected_kind is not kind:
            return await admit(self, *args, **kwargs)
        if boundary == "after_marker":
            effect = await admit(self, *args, **kwargs)
            assert effect.kind is kind
        raise DeliveryDied

    def command_effect(self, argv, cwd):
        (cwd / "result.txt").write_text("one")
        return "exit_code=0"

    def lose_after_effect(self, *args):
        attempt, *_ = asyncio.run_coroutine_threadsafe(scenario.rows(), loop).result()
        assert attempt.effect_kind == kind and attempt.effect_phase == EffectPhase.ADMITTED
        observed.append(gateway(self, *args).status)
        raise DeliveryDied

    monkeypatch.setattr(ToolGateway, "_run", command_effect)
    if boundary == "after_effect":
        monkeypatch.setattr(ToolGateway, "execute", lose_after_effect)
    else:
        monkeypatch.setattr(DurableState, "admit_task_effect", lose_delivery)
    with pytest.raises(DeliveryDied):
        await scenario.advance()
    attempt, _, _, _, registration = await scenario.rows()
    assert registration.uncertainty_code is None
    assert attempt.effect_phase == (
        EffectPhase.RECORDED if boundary == "before_marker" else EffectPhase.ADMITTED
    )
    assert observed == (["succeeded"] if boundary == "after_effect" else [])
    assert (scenario.workspace / "result.txt").exists() == (boundary == "after_effect")
    assert await scenario.advance(fresh=True) is AdvanceStatus.WAITING
    await scenario.expire()
    assert await scenario.inspect() is InspectStatus.BLOCKED
    assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED
    attempt, task, _, _, registration = await scenario.rows()
    assert registration.uncertainty_code == (
        DiagnosticCode.CONVERSATION_OUTCOME_UNKNOWN if boundary == "before_marker" else diagnostic
    )
    assert task.output is None and len(scenario.provider.calls) == 1
    assert not await scenario.receipts(ToolCallRecord)
    assert len(await scenario.receipts(UsageRecord)) == 1

async def test_cancelled_activity_drains_thread_and_records_exact_late_receipt(
    scenario, monkeypatch,
):
    scenario.provider.steps = [write(), "Duplicate"]
    entered, finish = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    execute = ToolGateway.execute

    def gated_tool(self, *args):
        loop.call_soon_threadsafe(entered.set)
        assert finish.wait(8), "test must release the synthetic tool"
        return execute(self, *args)

    monkeypatch.setattr(ToolGateway, "execute", gated_tool)
    owner = asyncio.create_task(scenario.advance())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        attempt, *_ = await scenario.rows()
        assert attempt.effect_kind == EffectKind.TOOL
        assert attempt.effect_phase == EffectPhase.ADMITTED
        await scenario.service.cancel(scenario.request.run_uuid)
        owner.cancel()
        assert await scenario.advance(fresh=True) is AdvanceStatus.WAITING
        assert await scenario.inspect() is InspectStatus.WAITING
        assert not owner.done()
        await scenario.expire()
        assert await scenario.inspect() is InspectStatus.BLOCKED
    finally:
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await owner
    attempt, task, _, run, registration = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.RECORDED and attempt.uncheckpointed_work
    assert task.output is None and run.status == "cancelled"
    assert registration.uncertainty_code == DiagnosticCode.TOOL_OUTCOME_UNKNOWN
    assert (scenario.workspace / "result.txt").read_text() == "one"
    assert len(await scenario.receipts(ToolCallRecord)) == 1
    assert len(await scenario.receipts(UsageRecord)) == 1
    assert len(scenario.provider.calls) == 1
    assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED


async def test_driver_loss_stops_renewal_and_preserves_only_late_usage(scenario):
    scenario.settings.task_lease_seconds = 1
    scenario.provider.steps = ["Stale output"]
    entered, finish = asyncio.Event(), asyncio.Event()

    async def pause(_):
        entered.set()
        await finish.wait()
    scenario.provider.observe = pause
    owner = asyncio.create_task(scenario.advance())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        attempt, *_ = await scenario.rows()
        before_renewal = attempt.owner_expires_at
        async with asyncio.timeout(5):
            while (await scenario.rows())[0].owner_expires_at <= before_renewal:
                await asyncio.sleep(.02)
        async with scenario.factory.begin() as session:
            registration = await session.get(TemporalRunRecord, scenario.request.run_uuid)
            registration.coordinator_state = CoordinatorState.CLOSED
        attempt, *_ = await scenario.rows()
        expiry_at_loss = attempt.owner_expires_at
        await asyncio.sleep(.45)
        attempt, *_ = await scenario.rows()
        assert attempt.owner_expires_at == expiry_at_loss
    finally:
        finish.set()
    assert await owner is AdvanceStatus.BLOCKED
    attempt, task, _, run, registration = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.RECORDED
    assert task.output is None and run.status == "failed"
    assert registration.uncertainty_code == DiagnosticCode.CONVERSATION_OUTCOME_UNKNOWN
    assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED
    assert len(scenario.provider.calls) == 1
    assert [row.total_tokens for row in await scenario.receipts(UsageRecord)] == [5]


@pytest.mark.parametrize("error", [TimeoutError("timeout"), OSError("provider transport")])
async def test_provider_error_never_falls_back_or_invents_usage(scenario, error):
    scenario.provider.steps = [write(), error, "Duplicate"]
    assert await scenario.advance() is AdvanceStatus.BLOCKED
    assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED
    attempt, task, _, run, registration = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.UNCERTAIN and attempt.outer_attempt == 1
    assert task.output is None and run.status == "failed"
    assert registration.uncertainty_code == DiagnosticCode.PROVIDER_OUTCOME_UNKNOWN
    assert len(scenario.provider.calls) == 2
    assert [row.total_tokens for row in await scenario.receipts(UsageRecord)] == [5]
    assert len(await scenario.receipts(ToolCallRecord)) == 1
    uncertain = [event for event in await scenario.receipts(TraceEventRecord)
                 if event.kind == "durable_execution_uncertain"]
    assert len(uncertain) == 1

async def test_durable_response_cache_reuses_without_spending_an_outer(scenario):
    scenario.settings.response_cache_enabled = True
    scenario.provider.steps = ["Cached result"]

    async def remove_tools(task_id):
        async with scenario.factory.begin() as session:
            capability = await session.scalar(select(TaskCapabilityRecord).where(
                TaskCapabilityRecord.task_id == task_id,
            ))
            capability.permissions = ["model:invoke"]

    await remove_tools(scenario.task_id)
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    second = await scenario.service.create(RunCreate(
        objective="Synthetic effect test", workspace_root=str(scenario.workspace),
    ))
    authority, chain = await bind_run(scenario.factory, scenario.settings, second.id)
    item = await only_item(scenario.factory, second.id)
    await remove_tools(item.task_id)
    second_scenario = replace(
        scenario, task_id=item.task_id, authority=authority,
        request=AdvanceRequest(second.id, chain, TargetKind.TASK, item.id, 1),
    )
    assert await second_scenario.advance() is AdvanceStatus.PROGRESSED
    attempt, task, *_ = await second_scenario.rows()
    assert task.output == "Cached result" and attempt.effect_phase == EffectPhase.SETTLED
    assert attempt.outer_attempt == attempt.inner_step == 0
    assert len(scenario.provider.calls) == 1
    assert [row.total_tokens for row in await second_scenario.receipts(UsageRecord)] == [0]


async def test_spent_fallback_boundary_keeps_original_cap_on_redelivery(scenario, monkeypatch):
    scenario.settings.max_task_attempts = 2
    scenario.provider.steps = [" ", " ", "Duplicate"]
    begin = DurableState.begin_outer

    async def crash_before_fallback(self, claim, *, admission_open):
        attempt, *_ = await scenario.rows()
        if attempt.effect_phase == EffectPhase.KNOWN_FAILURE:
            raise DeliveryDied
        return await begin(self, claim, admission_open=admission_open)

    monkeypatch.setattr(DurableState, "begin_outer", crash_before_fallback)
    with pytest.raises(DeliveryDied):
        await scenario.advance()
    attempt, *_ = await scenario.rows()
    assert (attempt.attempt_cap, attempt.outer_attempt, attempt.effect_phase) == (
        2, 1, EffectPhase.KNOWN_FAILURE,
    )
    assert not attempt.uncheckpointed_work
    scenario.settings.max_task_attempts = 1
    await scenario.expire()
    assert await scenario.inspect() is InspectStatus.READY
    monkeypatch.setattr(DurableState, "begin_outer", begin)
    assert await scenario.advance(fresh=True) is AdvanceStatus.PROGRESSED
    attempt, task, *_ = await scenario.rows()
    assert (attempt.attempt_cap, attempt.outer_attempt, attempt.effect_phase) == (
        2, 2, EffectPhase.SETTLED,
    )
    assert task.status == "failed"
    assert len(scenario.provider.calls) == 2
    assert await scenario.advance(fresh=True) is AdvanceStatus.REUSED

async def test_permission_denial_retains_key_before_fallback(scenario, monkeypatch):
    request = scenario.request
    scenario.provider.steps = [
        write(), tool("workspace.run_command", {"command": ["npm", "test"]}, "write-1"),
    ]
    async with scenario.factory.begin() as session:
        run = await session.get(RunRecord, request.run_uuid)
        run.write_tools_approved = False

    def unexpected(*args):
        pytest.fail("A denied key must not be available to a different physical command")

    monkeypatch.setattr(ToolGateway, "execute", unexpected)
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    attempt, task, *_ = await scenario.rows()
    assert (attempt.outer_attempt, attempt.inner_step) == (2, 1)
    assert task.status == "failed"
    receipt, = await scenario.receipts(ToolCallRecord)
    assert (receipt.status, receipt.idempotency_key) == ("denied", "write-1")
    assert receipt.tool_name == "workspace.write_file" and receipt.rollback_status == "not_required"
    assert "content_hash" in receipt.arguments_json["content"]
    kinds = [entry.kind for entry in await scenario.receipts(TraceEventRecord)]
    assert kinds.count("tool_denied") == kinds.count("tool_idempotency_conflict") == 1


async def test_worker_gate_closes_after_tool_marker_before_thread_entry(scenario, monkeypatch):
    scenario.provider.steps = [write(), "Duplicate"]
    admits = scenario.service._admit_durable_step
    worker_open = True

    async def close_after_marker(*args, **kwargs):
        nonlocal worker_open
        effect, policy = await admits(*args, **kwargs)
        if effect is not None and effect.kind == EffectKind.TOOL:
            attempt, *_ = await scenario.rows()
            assert attempt.effect_kind == EffectKind.TOOL
            assert attempt.effect_phase == EffectPhase.ADMITTED
            worker_open = False
        return effect, policy

    monkeypatch.setattr(scenario.service, "_admit_durable_step", close_after_marker)
    assert await scenario.advance(admission_open=lambda: worker_open) is AdvanceStatus.BLOCKED
    assert not (scenario.workspace / "result.txt").exists()
    assert not await scenario.receipts(ToolCallRecord)
    assert len(scenario.provider.calls) == 1

async def test_output_staging_loses_authority_but_keeps_exact_usage(scenario, monkeypatch):
    scenario.provider.steps = ["stale output"]
    stage = scenario.service._stage_task_output
    worker_open = True

    async def close_after_staging(*args, **kwargs):
        nonlocal worker_open
        await stage(*args, **kwargs)
        worker_open = False

    monkeypatch.setattr(scenario.service, "_stage_task_output", close_after_staging)
    assert await scenario.advance(admission_open=lambda: worker_open) is AdvanceStatus.BLOCKED
    attempt, task, _, _, registration = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.RECORDED and task.output is None
    assert registration.uncertainty_code == DiagnosticCode.CONVERSATION_OUTCOME_UNKNOWN
    assert [entry.total_tokens for entry in await scenario.receipts(UsageRecord)] == [5]
    assert not await scenario.receipts(ArtifactRecord)
    assert not await scenario.receipts(CacheGrantRecord)


async def test_marker_commit_reply_loss_is_reconciled_before_physical_provider(
    scenario, monkeypatch,
):
    scenario.provider.steps = ["Complete"]

    commit = AsyncSession.commit
    lost = []

    async def lose_ack(session):
        admitted = any(
            isinstance(row, TemporalTaskAttemptRecord)
            and row.effect_phase == EffectPhase.ADMITTED
            and row.effect_kind == EffectKind.PROVIDER
            for row in session.dirty
        )
        await commit(session)
        if admitted and not lost:
            lost.append(True)
            raise OSError("reply lost after SQL committed")

    async def observe(_):
        attempt, _, _, _, _ = await scenario.rows()
        assert lost and attempt.effect_phase == EffectPhase.ADMITTED

    monkeypatch.setattr(AsyncSession, "commit", lose_ack)
    scenario.provider.observe = observe
    assert await scenario.advance() is AdvanceStatus.PROGRESSED
    assert lost == [True] and len(scenario.provider.calls) == 1
    assert len(await scenario.receipts(UsageRecord)) == 1


async def test_suppressed_partial_command_is_uncertain(scenario, monkeypatch):
    scenario.provider.steps = [command, "Duplicate"]

    def partial(self, argv, cwd):
        (cwd / "command-effect.txt").write_text("partial")
        raise TimeoutExpired(argv, 1)

    monkeypatch.setattr(ToolGateway, "_run", partial)
    assert await scenario.advance() is AdvanceStatus.BLOCKED
    attempt, task, _, _, registration = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.UNCERTAIN
    assert registration.uncertainty_code == DiagnosticCode.COMMAND_OUTCOME_UNKNOWN
    assert (scenario.workspace / "command-effect.txt").read_text() == "partial"
    assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED
    assert len(scenario.provider.calls) == 1 and task.output is None
    assert not await scenario.receipts(ToolCallRecord)
    assert [entry.total_tokens for entry in await scenario.receipts(UsageRecord)] == [5]
