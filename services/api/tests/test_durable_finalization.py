import asyncio
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path

import pytest
from sqlalchemy import select

from services.api.app.durable_state import DurableState
from services.api.app.models import (
    CacheEntryRecord,
    CacheGrantRecord,
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    ToolCallRecord,
    TraceEventRecord,
    VersionRecord,
    WorkflowRevisionRecord,
)
from services.api.app.providers import MockProvider
from services.api.app.runtime import RunService
from services.api.app.schemas import ApprovalInput, RunCreate
from services.api.app.tools import ToolCertainty, ToolGateway, ToolResult
from services.api.app.version_control import SnapshotCertainty, VersionSnapshot
from services.api.tests.test_durable_admission import admission_db as admission_db
from services.api.tests.test_durable_ownership import bind_run, uid
from services.worker.durable_contracts import (
    AdvanceRequest,
    AdvanceStatus,
    AdvanceTarget,
    CleanupPhase,
    CoordinatorState,
    DiagnosticCode,
    FinalizerPhase,
    InspectRequest,
    InspectStatus,
    TargetKind,
    TimeoutClass,
)


class DeliveryDied(BaseException):
    """A delivery disappeared without running its normal cleanup."""


class CountingGit:
    def __init__(self):
        self.calls = []
        self.on_snapshot = None
        self.result = VersionSnapshot("created", "fake-head", "Saved the synthetic workspace.")

    def snapshot(self, **kwargs):
        self.calls.append(kwargs)
        if self.on_snapshot is not None:
            self.on_snapshot()
        return self.result


@dataclass
class Finalization:
    service: RunService
    factory: object
    settings: object
    git: CountingGit
    run_id: str
    chain: str
    authority: object
    workspace: Path

    async def inspect(self):
        return await self.service.inspect_run(
            InspectRequest(self.run_id, self.chain), authority=self.authority,
        )

    async def advance(self, target, *, admission_open=lambda: True, authority=None):
        return (await self.service.advance_run(
            AdvanceRequest(
                self.run_id, self.chain, target.kind, target.target_uuid, target.revision,
            ),
            authority=authority or replace(self.authority, delivery_uuid=uid()),
            admission_open=admission_open,
        )).status

    async def get(self, model, key=None):
        async with self.factory() as session:
            return await session.get(model, key or self.run_id)

    async def records(self, model):
        async with self.factory() as session:
            return (await session.scalars(select(model).where(model.run_id == self.run_id))).all()

    async def expire(self):
        async with self.factory.begin() as session:
            row = await session.get(TemporalRunRecord, self.run_id)
            row.finalizer_expires_at = datetime.now(UTC) - timedelta(seconds=5)

    async def complete(
        self, role=None, output=None, *, fail=False, missing=False, grant=True,
        independent_revision=False,
    ):
        async with self.factory.begin() as session:
            run = await session.get(RunRecord, self.run_id)
            run.status = "running"
            tasks = (await session.scalars(select(TaskRecord).where(
                TaskRecord.run_id == run.id, TaskRecord.cycle == run.current_cycle,
            ))).all()
            assert tasks and (role is None or any(task.agent_role == role for task in tasks))
            entry_ids = []
            for task in tasks:
                if task.agent_role == role and missing:
                    task.agent_role = "general"
                item = await session.scalar(select(QueueItemRecord).where(
                    QueueItemRecord.task_id == task.id,
                ))
                task.status = "failed" if fail else "succeeded"
                item.status = "failed" if fail else "completed"
                task.output = output if task.agent_role == role else f"Completed {task.agent_role}."
                if independent_revision:
                    task.workflow_revision = 71
                entry = CacheEntryRecord(
                    id=uid(), run_id=run.id, source_task_id=task.id, output=task.output or "Result",
                    state="validated",
                )
                session.add(entry)
                entry_ids.append(entry.id)
            if grant:
                session.add(CacheGrantRecord(
                    run_id=run.id, recipient=f"consolidator:{run.id}", entry_ids=entry_ids,
                    purpose="Approved synthetic results",
                ))

    async def pending_writes(self):
        (self.workspace / "sample.txt").write_text("current", encoding="utf-8")
        async with self.factory.begin() as session:
            task = await session.scalar(select(TaskRecord).where(TaskRecord.run_id == self.run_id))
            older, newer = uid(), uid()
            for index, (call_id, before, after) in enumerate((
                (older, "base", "first"), (newer, "first", "current"),
            )):
                session.add(ToolCallRecord(
                    id=call_id, run_id=self.run_id, task_id=task.id, tool_name="write_file",
                    status="succeeded", result_excerpt="Saved", result_hash=sha256(
                        after.encode(),
                    ).hexdigest(), side_effect=True, rollback_status="pending",
                    rollback_json={
                        "path": "sample.txt", "before": before, "existed": True,
                        "after_hash": sha256(after.encode()).hexdigest(),
                    },
                    created_at=datetime.now(UTC) + timedelta(seconds=index),
                ))
        return older, newer


@pytest.fixture
async def finalization(admission_db, tmp_path):
    factory, settings = admission_db
    git = CountingGit()
    service = RunService(MockProvider(), False, git)
    workspace = tmp_path / "private-workspace"
    workspace.mkdir()

    async def create(workflow="delivery_cycle", **kwargs):
        run = await service.create(RunCreate(
            objective="Synthetic finalization", workflow=workflow, workspace_root=str(workspace),
            **kwargs,
        ))
        authority, chain = await bind_run(factory, settings, run.id)
        return Finalization(service, factory, settings, git, run.id, chain, authority, workspace)

    try:
        yield create
    finally:
        await service.aclose()


async def snapshot_target(case):
    inspection = await case.inspect()
    assert inspection.status is InspectStatus.READY
    target, = inspection.targets
    assert target.kind is TargetKind.SNAPSHOT and target.timeout is TimeoutClass.FINALIZER_5M
    return target


async def prepared_snapshot(create):
    case = await create()
    await case.complete("evaluator", "GOAL_ACHIEVED: yes")
    return case, await snapshot_target(case)


@pytest.mark.parametrize(("workflow", "role", "output", "event"), [
    ("delivery_cycle", "evaluator", "GOAL_ACHIEVED: yes", "goal_accepted"),
    ("review_repair", "reviewer", "REPAIR_REQUIRED: no", "review_accepted"),
    ("refinement", "refinement_evaluator", "REFINEMENT_COMPLETE: yes", "refinement_accepted"),
    ("human_approval", None, None, "approved_execution_verified"),
])
async def test_accepted_templates_consume_exact_snapshot_once(
    finalization, workflow, role, output, event,
):
    case = await finalization(workflow)
    if workflow == "human_approval":
        await case.complete()
        assert (await case.inspect()).status is InspectStatus.APPROVAL
        assert (await case.inspect()).status is InspectStatus.APPROVAL
        await case.service.decide_approval(case.run_id, ApprovalInput(decision="approve"))
    await case.complete(role, output, independent_revision=workflow == "delivery_cycle")
    cycle = 2 if workflow == "human_approval" else 1
    older, newer = await case.pending_writes()
    target = await snapshot_target(case)
    assert target.revision == cycle
    assert await snapshot_target(case) == target
    registration = await case.get(TemporalRunRecord)
    assert registration.finalizer_phase == FinalizerPhase.PREPARED
    assert not case.git.calls and not await case.records(VersionRecord)
    assert event not in [trace.kind for trace in await case.records(TraceEventRecord)]
    assert (await case.get(RunRecord)).status == "running"

    loop = asyncio.get_running_loop()

    async def marker():
        async with case.factory.begin() as session:
            row = await session.get(TemporalRunRecord, case.run_id)
            assert row.finalizer_phase == FinalizerPhase.ADMITTED
            assert row.finalizer_target_uuid == target.target_uuid
            assert await session.get(VersionRecord, target.target_uuid) is None
            # An independent write can commit from inside the adapter.
            row.relay_retries += 1

    case.git.on_snapshot = lambda: asyncio.run_coroutine_threadsafe(marker(), loop).result(5)
    assert await case.advance(target) is AdvanceStatus.PROGRESSED
    assert await case.advance(target) is AdvanceStatus.REUSED
    assert (await case.get(RunRecord)).status == "running"
    assert event not in [trace.kind for trace in await case.records(TraceEventRecord)]
    receipt = await case.get(VersionRecord, target.target_uuid)
    registration = await case.get(TemporalRunRecord)
    assert receipt.cycle == cycle and registration.finalizer_receipt_id == receipt.id
    assert (await case.get(ToolCallRecord, older)).rollback_status == "pending"
    assert (await case.inspect()).status is InspectStatus.TERMINAL
    assert (await case.inspect()).status is InspectStatus.TERMINAL
    assert await case.advance(target) is AdvanceStatus.STALE
    assert (await case.get(RunRecord)).status == "succeeded"
    assert (await case.get(ToolCallRecord, newer)).rollback_status == "committed"
    events = [trace.kind for trace in await case.records(TraceEventRecord)]
    assert events.count(event) == events.count("stable_version_saved") == 1
    assert case.git.calls == [
        {"run_id": case.run_id, "cycle": cycle, "workspace_root": str(case.workspace)},
    ]


@pytest.mark.parametrize(("workflow", "options"), [
    ("standard", {}),
    ("conditional", {"conditional": {
        "condition": True, "if_true": "Use workspace", "if_false": "No workspace",
    }}),
    ("map_reduce", {"map_reduce": {"items": ["First", "Second"]}}),
])
async def test_non_snapshot_templates_consolidate_in_sql(finalization, workflow, options):
    case = await finalization(workflow, **options)
    await case.complete()
    assert (await case.inspect()).status is InspectStatus.TERMINAL
    assert (await case.get(RunRecord)).status == "succeeded"
    assert not case.git.calls and not await case.records(VersionRecord)


@pytest.mark.parametrize(("workflow", "role", "output", "event"), [
    ("delivery_cycle", "evaluator", "GOAL_ACHIEVED: no", "goal_not_achieved"),
    ("review_repair", "reviewer", "REPAIR_REQUIRED: yes", "repair_requested"),
    ("refinement", "refinement_evaluator", "REFINEMENT_COMPLETE: no", "refinement_continued"),
])
async def test_continuation_keeps_original_sql_only_revision(
    finalization, workflow, role, output, event,
):
    case = await finalization(workflow, max_cycles=2)
    await case.complete(role, output)
    inspection = await case.inspect()
    assert inspection.status is InspectStatus.READY
    assert all(target.kind is TargetKind.TASK and target.revision == 2
               for target in inspection.targets)
    assert (await case.get(RunRecord)).current_cycle == 2
    revisions = await case.records(WorkflowRevisionRecord)
    assert {(r.revision, r.status) for r in revisions} == {(1, "superseded"), (2, "active")}
    trace = await case.records(TraceEventRecord)
    assert [row.kind for row in trace].count(event) == 1
    assert not case.git.calls and not await case.records(VersionRecord)


@pytest.mark.parametrize(("workflow", "role", "output", "missing", "error"), [
    ("delivery_cycle", "evaluator", None, True, "no evaluator"),
    ("delivery_cycle", "evaluator", "GOAL_ACHIEVED: no", False, "delivery-cycle limit"),
    ("review_repair", "reviewer", None, True, "no reviewer"),
    ("review_repair", "reviewer", "No marker", False, "omitted"),
    ("review_repair", "reviewer", "REPAIR_REQUIRED: yes", False, "revision limit"),
    ("refinement", "refinement_evaluator", None, True, "omitted"),
    ("refinement", "refinement_evaluator", "No marker", False, "omitted"),
    ("refinement", "refinement_evaluator", "REFINEMENT_COMPLETE: no", False, "revision limit"),
])
async def test_validation_and_limit_failures_prepare_rollback_in_sql(
    finalization, workflow, role, output, missing, error,
):
    case = await finalization(workflow, max_cycles=1)
    await case.complete(role, output, missing=missing)
    _, newer = await case.pending_writes()
    inspection = await case.inspect()
    target, = inspection.targets
    assert target.kind is TargetKind.ROLLBACK and target.target_uuid == newer
    run = await case.get(RunRecord)
    assert run.status == "failed" and error in run.error
    assert (await case.get(ToolCallRecord, newer)).rollback_status == "pending"
    assert not case.git.calls and not await case.records(VersionRecord)


@pytest.mark.parametrize("status", ["unchanged", "unavailable", "failed"])
async def test_known_snapshot_status_retains_original_acceptance(finalization, status):
    case, target = await prepared_snapshot(finalization)
    case.git.result = VersionSnapshot(status, None, "Known synthetic outcome")
    assert await case.advance(target) is AdvanceStatus.PROGRESSED
    assert (await case.inspect()).status is InspectStatus.TERMINAL
    assert (await case.get(RunRecord)).status == "succeeded"
    assert (await case.get(VersionRecord, target.target_uuid)).status == status


async def rollback_target(case, expected_id):
    inspection = await case.inspect()
    assert inspection.status is InspectStatus.READY
    target, = inspection.targets
    assert target.kind is TargetKind.ROLLBACK and target.target_uuid == expected_id
    return target


async def prepared_rollback(create, monkeypatch, nth):
    case = await create("standard")
    await case.complete(fail=True)
    older, newer = await case.pending_writes()
    calls = []
    rollback = ToolGateway.rollback
    loop = asyncio.get_running_loop()

    async def observe_marker(payload):
        async with case.factory.begin() as session:
            row = await session.get(TemporalRunRecord, case.run_id)
            assert row.finalizer_phase == FinalizerPhase.ADMITTED
            source = await session.get(ToolCallRecord, row.finalizer_target_uuid)
            assert source.rollback_status == "pending" and source.rollback_json == payload
            row.relay_retries += 1

    def counting_rollback(gateway, payload):
        asyncio.run_coroutine_threadsafe(observe_marker(payload), loop).result(5)
        calls.append(payload["before"])
        return rollback(gateway, payload)

    monkeypatch.setattr(ToolGateway, "rollback", counting_rollback)
    target = await rollback_target(case, newer)
    if nth == 2:
        assert await case.advance(target) is AdvanceStatus.PROGRESSED
        target = await rollback_target(case, older)
    return case, target, calls, older, newer


async def test_two_writes_roll_back_individually_in_reverse_order(finalization, monkeypatch):
    case, target, calls, older, newer = await prepared_rollback(finalization, monkeypatch, 1)
    path = case.workspace / "sample.txt"
    assert path.read_text() == "current" and calls == []
    assert await case.advance(target) is AdvanceStatus.PROGRESSED
    assert await case.advance(target) is AdvanceStatus.REUSED
    assert calls == ["first"] and path.read_text() == "first"
    assert (await case.get(ToolCallRecord, older)).rollback_status == "pending"
    previous = target
    target = await rollback_target(case, older)
    assert await case.advance(previous) is AdvanceStatus.STALE
    assert await case.advance(target) is AdvanceStatus.PROGRESSED
    assert (await case.inspect()).status is InspectStatus.TERMINAL
    assert (await case.get(RunRecord)).status == "failed"
    assert (await case.get(TemporalRunRecord)).cleanup_phase == CleanupPhase.SETTLED
    assert (await case.get(ToolCallRecord, newer)).rollback_status == "succeeded"
    assert (await case.get(ToolCallRecord, older)).rollback_status == "succeeded"
    assert calls == ["first", "base"] and path.read_text() == "base"


@pytest.mark.parametrize("effect", ["snapshot", "rollback_1", "rollback_2"])
@pytest.mark.parametrize("fault", [
    "marker_rollback", "marker_ack", "marker_died", "physical_died",
    "receipt_rollback", "receipt_ack",
])
async def test_each_effect_uses_committed_marker_and_does_not_repeat(
    finalization, monkeypatch, effect, fault,
):
    if effect == "snapshot":
        case, target = await prepared_snapshot(finalization)
        calls = case.git.calls
    else:
        case, target, calls, _, _ = await prepared_rollback(
            finalization, monkeypatch, int(effect[-1]),
        )
    before = len(calls)

    if fault in {"marker_rollback", "marker_ack"}:
        commit = DurableState._try_commit

        async def marker_commit(session):
            admitted = any(isinstance(row, TemporalRunRecord)
                           and row.finalizer_phase == FinalizerPhase.ADMITTED
                           for row in session.dirty)
            if admitted:
                if fault == "marker_rollback":
                    await session.rollback()
                else:
                    await session.commit()
                return False
            return await commit(session)

        with monkeypatch.context() as patch:
            patch.setattr(DurableState, "_try_commit", staticmethod(marker_commit))
            observed = await case.advance(target)
        if fault == "marker_rollback":
            assert observed is AdvanceStatus.WAITING and len(calls) == before
            assert (await case.get(TemporalRunRecord)).finalizer_phase == FinalizerPhase.PREPARED
            assert await case.advance(target) is AdvanceStatus.PROGRESSED
        else:
            assert observed is AdvanceStatus.PROGRESSED
    elif fault in {"receipt_rollback", "receipt_ack"}:
        commit = case.service._commit_durable_write

        async def receipt_commit(session):
            settled = any(isinstance(row, TemporalRunRecord)
                          and row.finalizer_phase == FinalizerPhase.SETTLED
                          for row in session.dirty)
            if settled:
                if fault == "receipt_ack":
                    await session.commit()
                    await case.inspect()
                else:
                    await session.rollback()
                return False
            return await commit(session)

        monkeypatch.setattr(case.service, "_commit_durable_write", receipt_commit)
        status = AdvanceStatus.REUSED if fault == "receipt_ack" else AdvanceStatus.BLOCKED
        assert await case.advance(target) is status
    else:
        admit = DurableState.admit_finalizer

        async def lose_after_marker(state, *args, **kwargs):
            assert await admit(state, *args, **kwargs)
            raise DeliveryDied

        async def lose_after_effect(*args):
            raise DeliveryDied

        if fault == "marker_died":
            monkeypatch.setattr(DurableState, "admit_finalizer", lose_after_marker)
        else:
            monkeypatch.setattr(case.service, "_store_finalizer_receipt", lose_after_effect)
        with pytest.raises(DeliveryDied):
            await case.advance(target)
        assert (await case.inspect()).status is InspectStatus.WAITING
        assert await case.advance(target) is AdvanceStatus.WAITING
        await case.expire()
    if fault in {"marker_died", "physical_died", "receipt_rollback"}:
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        assert await case.advance(target) is AdvanceStatus.BLOCKED
        registration = await case.get(TemporalRunRecord)
        expected = (DiagnosticCode.SNAPSHOT_OUTCOME_UNKNOWN if effect == "snapshot"
                    else DiagnosticCode.ROLLBACK_OUTCOME_UNKNOWN)
        assert registration.uncertainty_code == expected
        assert registration.cleanup_phase == CleanupPhase.UNCERTAIN
        if effect != "snapshot":
            assert (await case.get(ToolCallRecord, target.target_uuid)).rollback_status == "pending"
        else:
            assert not await case.records(VersionRecord)

    assert len(calls) == before + (fault != "marker_died")
    if fault in {"marker_rollback", "marker_ack", "receipt_ack"}:
        assert await case.advance(target) in {AdvanceStatus.REUSED, AdvanceStatus.STALE}
        assert len(calls) == before + 1
        if effect == "snapshot":
            assert (await case.get(VersionRecord, target.target_uuid)).status == "created"
        else:
            receipt = await case.get(ToolCallRecord, target.target_uuid)
            assert receipt.rollback_status == "succeeded"


async def test_cancellation_discards_unadmitted_snapshot_and_suppresses_git(finalization):
    case, target = await prepared_snapshot(finalization)
    view = await case.service.cancel(case.run_id)
    assert view.status == "cancelled"
    assert await case.advance(target) is AdvanceStatus.STALE
    observation = await case.inspect()
    assert all(candidate.kind is not TargetKind.SNAPSHOT for candidate in observation.targets)
    assert (await case.get(TemporalRunRecord)).finalizer_phase != FinalizerPhase.ADMITTED
    assert not case.git.calls and not await case.records(VersionRecord)


@pytest.mark.parametrize("window", ["during_effect", "after_receipt"])
async def test_terminal_snapshot_receipt_requires_followup(finalization, window):
    case, target = await prepared_snapshot(finalization)
    entered, finish = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    async def hold():
        entered.set()
        await finish.wait()

    case.git.on_snapshot = lambda: asyncio.run_coroutine_threadsafe(hold(), loop).result(5)
    running = asyncio.create_task(case.advance(target))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await case.pending_writes()
        original = await case.get(TemporalRunRecord)
        assert await case.advance(target) is AdvanceStatus.WAITING
        assert (await case.inspect()).status is InspectStatus.WAITING
        if window == "during_effect":
            await case.service.cancel(case.run_id)
            cancelled = await case.get(TemporalRunRecord)
            assert cancelled.finalizer_owner == original.finalizer_owner
            assert cancelled.finalizer_epoch == original.finalizer_epoch
            assert cancelled.finalizer_expires_at == original.finalizer_expires_at
            assert (await case.inspect()).status is InspectStatus.WAITING
        finish.set()
        assert await running is AdvanceStatus.PROGRESSED
        if window == "after_receipt":
            await case.service.cancel(case.run_id)
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        terminal = await case.get(RunRecord)
        registration = await case.get(TemporalRunRecord)
        receipt = await case.get(VersionRecord, target.target_uuid)
        assert terminal.status == "cancelled" and terminal.final_output is None
        assert receipt.status == "created" and len(case.git.calls) == 1
        assert registration.cleanup_phase == CleanupPhase.BLOCKED
        assert registration.diagnostic_code == DiagnosticCode.CLEANUP_REQUIRED
        assert registration.finalizer_phase is None
        assert all(call.rollback_status == "pending" for call in await case.records(ToolCallRecord))
        events = [trace.kind for trace in await case.records(TraceEventRecord)]
        assert "goal_accepted" not in events and "run_succeeded" not in events
    finally:
        finish.set()
        await asyncio.gather(running, return_exceptions=True)


@pytest.mark.parametrize("block", ["worker", "deadline", "lease", "wrong_route", "driver"])
async def test_full_admission_rechecked_after_finalizer_thread_wait(
    finalization, monkeypatch, block,
):
    case, target = await prepared_snapshot(finalization)
    enter, release = asyncio.Event(), asyncio.Event()
    allowed = True
    mutate = case.service.code_context_cache.mutate
    run_effect = case.service._run_finalizer_effect

    async def gated_mutate(*args, **kwargs):
        enter.set()
        await release.wait()
        return await mutate(*args, **kwargs)

    monkeypatch.setattr(case.service.code_context_cache, "mutate", gated_mutate)
    if block == "deadline":
        async def close_deadline(execution):
            execution.deadline = 0
            return await run_effect(execution)

        monkeypatch.setattr(case.service, "_run_finalizer_effect", close_deadline)
    delivery = asyncio.create_task(case.advance(target, admission_open=lambda: allowed))
    try:
        await asyncio.wait_for(enter.wait(), 5)
        if block == "worker":
            allowed = False
        elif block == "lease":
            await case.expire()
        elif block == "wrong_route":
            case.settings.temporal_task_queue = "different-route"
        elif block == "driver":
            async with case.factory.begin() as session:
                registration = await session.get(TemporalRunRecord, case.run_id)
                registration.coordinator_state = CoordinatorState.CLOSED
        release.set()
        assert await delivery is AdvanceStatus.WAITING
        assert not case.git.calls and not await case.records(VersionRecord)
        assert (await case.get(TemporalRunRecord)).finalizer_phase == FinalizerPhase.PREPARED
    finally:
        release.set()
        await asyncio.gather(delivery, return_exceptions=True)


async def test_driver_loss_after_marker_and_before_dispatch_fences_effect(
    finalization, monkeypatch,
):
    case, target = await prepared_snapshot(finalization)
    admit = DurableState.admit_finalizer

    async def close_driver(state, *args, **kwargs):
        assert await admit(state, *args, **kwargs)
        async with case.factory.begin() as session:
            row = await session.get(TemporalRunRecord, case.run_id)
            row.coordinator_state = CoordinatorState.CLOSED
        return True

    monkeypatch.setattr(DurableState, "admit_finalizer", close_driver)
    assert await case.advance(target) is AdvanceStatus.BLOCKED
    assert not case.git.calls and not await case.records(VersionRecord)
    assert (await case.get(TemporalRunRecord)).uncertainty_code == (
        DiagnosticCode.SNAPSHOT_OUTCOME_UNKNOWN
    )


@pytest.mark.parametrize("status", ["conflict", "failed"])
async def test_known_rollback_problem_records_receipt_then_runs_other_item(
    finalization, monkeypatch, status,
):
    case, target, calls, older, newer = await prepared_rollback(finalization, monkeypatch, 1)
    rollback = ToolGateway.rollback

    def known_problem(gateway, payload):
        if payload["before"] == "first":
            calls.append("first")
            if status == "failed":
                return ToolResult("failed", "Invalid rollback input.", True, "approved")
            (case.workspace / "sample.txt").write_text("someone else's edit", encoding="utf-8")
        return rollback(gateway, payload)

    monkeypatch.setattr(ToolGateway, "rollback", known_problem)
    assert await case.advance(target) is AdvanceStatus.PROGRESSED
    assert (await case.get(ToolCallRecord, newer)).rollback_status == status
    target = await rollback_target(case, older)
    assert await case.advance(target) is AdvanceStatus.PROGRESSED
    assert (await case.get(ToolCallRecord, older)).rollback_status == "conflict"
    assert (await case.inspect()).status is InspectStatus.BLOCKED
    row = await case.get(TemporalRunRecord)
    assert row.cleanup_phase == CleanupPhase.BLOCKED and row.uncertainty_code is None
    assert row.diagnostic_code == DiagnosticCode.CLEANUP_FAILED
    assert calls[-1] == "base"


@pytest.mark.parametrize("effect", ["snapshot", "rollback_1", "rollback_2"])
async def test_typed_partial_effect_stops_finalization_and_remaining_cleanup(
    finalization, monkeypatch, effect,
):
    if effect == "snapshot":
        case, target = await prepared_snapshot(finalization)
        calls = case.git.calls
        case.git.result = VersionSnapshot(
            "failed", None, "Git operation timed out after staging", SnapshotCertainty.UNKNOWN,
        )
    else:
        case, target, calls, older, _ = await prepared_rollback(
            finalization, monkeypatch, int(effect[-1]),
        )

        def partial_rollback(gateway, payload):
            calls.append(payload["before"])
            (case.workspace / "sample.txt").write_text("partial restore", encoding="utf-8")
            return ToolResult(
                "failed", "Write interrupted", True, "approved", certainty=ToolCertainty.UNKNOWN,
            )

        monkeypatch.setattr(ToolGateway, "rollback", partial_rollback)
    before = len(calls)
    assert await case.advance(target) is AdvanceStatus.BLOCKED
    assert (await case.inspect()).status is InspectStatus.BLOCKED
    assert await case.advance(target) is AdvanceStatus.BLOCKED
    assert len(calls) == before + 1
    assert (await case.get(TemporalRunRecord)).cleanup_phase == CleanupPhase.UNCERTAIN
    assert not await case.records(VersionRecord)
    if effect != "snapshot":
        assert (case.workspace / "sample.txt").read_text() == "partial restore"
        assert (await case.get(ToolCallRecord, older)).rollback_status == "pending"


@pytest.mark.parametrize("stage", ["prepared_rollback", "settled_rollback", "settled_snapshot"])
async def test_missing_source_never_advances_to_new_effect(finalization, monkeypatch, stage):
    if stage == "settled_snapshot":
        case, target = await prepared_snapshot(finalization)
        assert await case.advance(target) is AdvanceStatus.PROGRESSED
        model = VersionRecord
        calls = case.git.calls
    else:
        case, target, calls, _, _ = await prepared_rollback(finalization, monkeypatch, 1)
        model = ToolCallRecord
        if stage == "settled_rollback":
            assert await case.advance(target) is AdvanceStatus.PROGRESSED
    before = len(calls)
    async with case.factory.begin() as session:
        await session.delete(await session.get(model, target.target_uuid))
    first = await case.inspect()
    assert first.status is InspectStatus.BLOCKED and not first.targets
    assert await case.advance(target) is AdvanceStatus.BLOCKED
    assert len(calls) == before
    assert (await case.get(TemporalRunRecord)).finalizer_target_uuid == target.target_uuid


async def test_renewal_stops_after_driver_loss_while_shutdown_drains(finalization):
    case, target = await prepared_snapshot(finalization)
    case.settings.task_lease_seconds = 2
    entered, finish = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    async def hold():
        entered.set()
        await finish.wait()

    case.git.on_snapshot = lambda: asyncio.run_coroutine_threadsafe(hold(), loop).result(5)
    delivery = asyncio.create_task(case.advance(target))
    shutdown = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        start = await case.get(TemporalRunRecord)
        async with asyncio.timeout(3):
            while True:
                await asyncio.sleep(0.05)
                renewed = await case.get(TemporalRunRecord)
                if renewed.finalizer_expires_at > start.finalizer_expires_at:
                    break
        async with case.factory.begin() as session:
            row = await session.get(TemporalRunRecord, case.run_id)
            row.coordinator_state = CoordinatorState.CLOSED
        await asyncio.sleep(0.8)
        closed = await case.get(TemporalRunRecord)
        assert closed.finalizer_expires_at == renewed.finalizer_expires_at
        assert closed.finalizer_owner == renewed.finalizer_owner
        shutdown = asyncio.create_task(case.service.aclose())
        await asyncio.sleep(0)
        assert not shutdown.done()
        assert not await case.records(VersionRecord)
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await delivery
        await shutdown
        receipt = await case.get(VersionRecord, target.target_uuid)
        assert receipt.status == "created" and len(case.git.calls) == 1
        assert (await case.get(TemporalRunRecord)).finalizer_phase == FinalizerPhase.SETTLED
    finally:
        finish.set()
        await asyncio.gather(delivery, return_exceptions=True)
        if shutdown is not None:
            await asyncio.gather(shutdown, return_exceptions=True)


@pytest.mark.parametrize("window", ["during_effect", "after_receipt"])
async def test_closed_driver_cannot_accept_a_settled_snapshot(finalization, window):
    case, target = await prepared_snapshot(finalization)
    entered, finish = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    async def block_effect():
        entered.set()
        await finish.wait()

    if window == "during_effect":
        case.git.on_snapshot = lambda: asyncio.run_coroutine_threadsafe(
            block_effect(), loop,
        ).result(5)
    delivery = asyncio.create_task(case.advance(target))
    try:
        if window == "during_effect":
            await asyncio.wait_for(entered.wait(), 5)
        else:
            assert await delivery is AdvanceStatus.PROGRESSED
        async with case.factory.begin() as session:
            registration = await session.get(TemporalRunRecord, case.run_id)
            registration.coordinator_state = CoordinatorState.CLOSED
        finish.set()
        assert await delivery is AdvanceStatus.PROGRESSED
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        assert await case.advance(target) is AdvanceStatus.REUSED
        assert (await case.get(RunRecord)).status == "running"
        receipt = await case.get(VersionRecord, target.target_uuid)
        assert receipt.status == "created"
        assert len(case.git.calls) == 1
        events = [trace.kind for trace in await case.records(TraceEventRecord)]
        assert "goal_accepted" not in events and "run_succeeded" not in events
    finally:
        finish.set()
        await asyncio.gather(delivery, return_exceptions=True)


@pytest.mark.parametrize("workflow", ["standard", "delivery_cycle", "human_approval"])
async def test_missing_consolidation_grant_keeps_original_snapshot_policy(finalization, workflow):
    case = await finalization(workflow)
    if workflow == "human_approval":
        await case.complete(grant=False)
        assert (await case.inspect()).status is InspectStatus.APPROVAL
        await case.service.decide_approval(case.run_id, ApprovalInput(decision="approve"))
    role = "evaluator" if workflow == "delivery_cycle" else None
    await case.complete(role, "GOAL_ACHIEVED: yes", grant=False)
    if workflow != "standard":
        target = await snapshot_target(case)
        assert await case.advance(target) is AdvanceStatus.PROGRESSED
    assert (await case.inspect()).status is InspectStatus.TERMINAL
    run = await case.get(RunRecord)
    assert run.status == "failed" and "granted to the consolidator" in run.error
    assert len(case.git.calls) == (workflow != "standard")


@pytest.mark.parametrize("effect", ["snapshot", "rollback_1", "rollback_2"])
async def test_exact_late_receipt_does_not_reopen_uncertain_terminal_run(
    finalization, monkeypatch, effect,
):
    entered, finish = asyncio.Event(), asyncio.Event()
    loop = asyncio.get_running_loop()

    async def hold():
        entered.set()
        await finish.wait()

    def wait_for_release():
        asyncio.run_coroutine_threadsafe(hold(), loop).result(5)

    if effect == "snapshot":
        case, target = await prepared_snapshot(finalization)
        calls = case.git.calls
        case.git.on_snapshot = wait_for_release
    else:
        case, target, calls, _, _ = await prepared_rollback(
            finalization, monkeypatch, int(effect[-1]),
        )
        rollback = ToolGateway.rollback

        def paused(gateway, payload):
            result = rollback(gateway, payload)
            wait_for_release()
            return result

        monkeypatch.setattr(ToolGateway, "rollback", paused)
    before = len(calls)
    delivery = asyncio.create_task(case.advance(target))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        if effect == "snapshot":
            await case.service.cancel(case.run_id)
        owner = await case.get(TemporalRunRecord)
        await case.expire()
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        uncertain = await case.get(TemporalRunRecord)
        assert uncertain.finalizer_phase == FinalizerPhase.UNCERTAIN
        assert uncertain.finalizer_owner == owner.finalizer_owner
        assert uncertain.finalizer_epoch == owner.finalizer_epoch
        finish.set()
        assert await delivery is AdvanceStatus.PROGRESSED
        assert await case.advance(target) is AdvanceStatus.REUSED
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        settled = await case.get(TemporalRunRecord)
        assert settled.finalizer_phase is None and settled.uncertainty_code is not None
        assert settled.cleanup_phase == CleanupPhase.UNCERTAIN
        assert (await case.get(RunRecord)).status == (
            "cancelled" if effect == "snapshot" else "failed"
        )
        if effect == "snapshot":
            assert (await case.get(VersionRecord, target.target_uuid)).status == "created"
        else:
            receipt = await case.get(ToolCallRecord, target.target_uuid)
            assert receipt.rollback_status == "succeeded"
        assert len(calls) == before + 1
        assert await case.advance(target) is AdvanceStatus.STALE
    finally:
        finish.set()
        await asyncio.gather(delivery, return_exceptions=True)


@pytest.mark.parametrize("workflow", ["standard", "human_approval"])
async def test_ineligible_template_rejects_a_prepared_snapshot(finalization, workflow):
    case = await finalization(workflow)
    await case.complete()
    async with case.factory.begin() as session:
        registration = await session.get(TemporalRunRecord, case.run_id)
        registration.finalizer_kind = TargetKind.SNAPSHOT
        registration.finalizer_target_uuid = uid()
        registration.finalizer_revision = 1
        registration.finalizer_phase = FinalizerPhase.PREPARED
        target = AdvanceTarget(
            TargetKind.SNAPSHOT, registration.finalizer_target_uuid, 1, TimeoutClass.FINALIZER_5M,
        )
    assert (await case.inspect()).status is InspectStatus.BLOCKED
    assert await case.advance(target) is AdvanceStatus.STALE
    assert not case.git.calls
