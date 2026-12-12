import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from services.api.app.durable_state import DurableState, RelayQueue
from services.api.app.models import (
    ApprovalRecord,
    CacheGrantRecord,
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    TemporalTaskAttemptRecord,
    ToolCallRecord,
    TraceEventRecord,
    UsageRecord,
    VersionRecord,
    WorkflowRevisionRecord,
)
from services.api.app.providers import MockProvider
from services.api.app.runtime import RunService
from services.api.app.schemas import ApprovalInput
from services.api.tests.test_durable_admission import admission_db as admission_db
from services.api.tests.test_durable_effects import scenario as scenario
from services.api.tests.test_durable_effects import write
from services.api.tests.test_durable_finalization import finalization as finalization
from services.api.tests.test_durable_finalization import prepared_rollback, prepared_snapshot
from services.api.tests.test_durable_ownership import uid
from services.worker.durable_contracts import (
    AdvanceRequest,
    AdvanceStatus,
    AdvanceTarget,
    CleanupPhase,
    CoordinatorState,
    DiagnosticCode,
    EffectPhase,
    FinalizerPhase,
    InspectRequest,
    InspectStatus,
    StartPhase,
    TargetKind,
    TimeoutClass,
)


async def parked_gate(finalization):
    case = await finalization("human_approval")
    await case.complete()
    inspection = await case.inspect()
    assert inspection.status is InspectStatus.APPROVAL and inspection.observed_generation == 0
    return case


async def release_start_reservation(case):
    async with case.factory.begin() as session:
        registration = await session.get(TemporalRunRecord, case.run_id)
        registration.relay_expires_at = datetime.now(UTC) - timedelta(seconds=1)


async def assert_exact_approval(case):
    decisions = await case.records(ApprovalRecord)
    assert [(row.workflow_revision, row.decision) for row in decisions] == [(1, "approve")]
    revisions = {row.revision: row for row in await case.records(WorkflowRevisionRecord)}
    assert set(revisions) == {1, 2} and revisions[1].status == "approved"
    protected = {row.id for row in await case.records(TaskRecord) if row.workflow_revision == 2}
    assert protected == set(revisions[2].task_ids) and protected
    grants = await case.records(CacheGrantRecord)
    for task_id in protected:
        assert sum(grant.recipient == f"task:{task_id}" for grant in grants) == 1
    events = await case.records(TraceEventRecord)
    assert sum(event.kind == "approval_granted" for event in events) == 1


async def test_approval_before_wait_and_stale_wake_ack_cannot_consume_new_intent(finalization):
    case = await parked_gate(finalization)
    await release_start_reservation(case)
    state = DurableState(case.factory)
    route = case.settings.temporal_route
    case.settings.workflow_backend = "local"
    approval = ApprovalInput(decision="approve", comment="Internal approval comment")
    assert (await case.service.decide_approval(case.run_id, approval)).status == "running"
    assert not case.service._jobs
    with pytest.raises(ValueError, match="approval gate"):
        await case.service.decide_approval(case.run_id, approval)
    await assert_exact_approval(case)
    first, = await state.reserve_relay(route, RelayQueue.DISPATCH, limit=1, lease_seconds=30)
    assert first.generation == 1
    # Inspection sees approval before the workflow would enter its signal wait.
    for _ in range(2):
        inspection = await case.inspect()
        assert inspection.status is InspectStatus.READY and inspection.observed_generation == 1
    assert (await case.get(TemporalRunRecord)).delivered_generation == 0
    assert (await case.service.cancel(case.run_id)).status == "cancelled"
    # A delayed delivery can acknowledge only its captured generation.
    assert await state.finish_relay(first, delivered_generation=1)
    assert not await state.finish_relay(first, delivered_generation=1)
    second, = await state.reserve_relay(route, RelayQueue.DISPATCH, limit=1, lease_seconds=30)
    assert second.generation == 2
    assert not await state.drain(second)
    # SQL observes the second decision even when the signal's delivery ACK is lost.
    for _ in range(2):
        inspection = await case.inspect()
        assert inspection.status is InspectStatus.TERMINAL and inspection.observed_generation == 2
    await case.service.cancel(case.run_id)
    registration = await case.get(TemporalRunRecord)
    assert registration.desired_generation == registration.observed_generation == 2
    assert registration.delivered_generation == 1 and registration.dispatch_due_at is not None
    assert registration.coordinator_state == CoordinatorState.OPEN
    assert sum(row.kind == "run_cancelled" for row in await case.records(TraceEventRecord)) == 1


@pytest.mark.parametrize("decision", ["approve", "reject", "cancel"])
@pytest.mark.parametrize("committed", [False, True])
async def test_only_exact_audit_resolves_decision_commit_loss(
    finalization, monkeypatch, decision, committed,
):
    case = await parked_gate(finalization)
    audit_kind = {
        "approve": "approval_granted", "reject": "approval_rejected", "cancel": "run_cancelled",
    }[decision]
    commit = AsyncSession.commit
    faulted = False

    async def lose_ack(session):
        nonlocal faulted
        if faulted or not any(isinstance(row, TraceEventRecord) and row.kind == audit_kind
                              for row in session.new):
            return await commit(session)
        faulted = True
        if committed:
            await commit(session)
        raise OSError("Synthetic decision acknowledgement lost")

    async def decide():
        if decision == "cancel":
            return await case.service.cancel(case.run_id)
        return await case.service.decide_approval(case.run_id, ApprovalInput(decision=decision))

    monkeypatch.setattr(AsyncSession, "commit", lose_ack)
    if not committed:
        with pytest.raises(OSError, match="acknowledgement lost"):
            await decide()
        assert (await case.get(RunRecord)).status == "waiting_approval"
        assert (await case.get(TemporalRunRecord)).desired_generation == 0
        assert not await case.records(ApprovalRecord)
    result = await decide()
    expected = {"approve": "running", "reject": "failed", "cancel": "cancelled"}[decision]
    assert faulted and result.status == expected
    assert (await case.get(TemporalRunRecord)).desired_generation == 1
    if decision == "approve":
        await assert_exact_approval(case)
    if decision == "cancel":
        await decide()
    else:
        with pytest.raises(ValueError, match="approval gate"):
            await decide()
    events = await case.records(TraceEventRecord)
    assert sum(event.kind == audit_kind for event in events) == 1


@pytest.mark.parametrize("competitor", ["cancel", "approve"])
async def test_concurrent_decisions_share_the_sql_run_lock(finalization, competitor):
    case = await parked_gate(finalization)
    alternative = RunService(MockProvider(), True)
    approval = ApprovalInput(decision="approve")
    try:
        competing = (alternative.cancel(case.run_id) if competitor == "cancel" else
                     alternative.decide_approval(case.run_id, approval))
        results = await asyncio.gather(
            case.service.decide_approval(case.run_id, approval), competing, return_exceptions=True,
        )
        assert not alternative._jobs
    finally:
        await alternative.aclose()
    registration = await case.get(TemporalRunRecord)
    if competitor == "approve":
        assert sum(isinstance(result, ValueError) for result in results) == 1
        assert registration.desired_generation == 1
        await assert_exact_approval(case)
    else:
        assert not isinstance(results[1], BaseException)
        assert (await case.get(RunRecord)).status == "cancelled"
        if isinstance(results[0], ValueError):
            assert registration.desired_generation == 1
            assert not await case.records(ApprovalRecord)
        else:
            assert not isinstance(results[0], BaseException)
            assert registration.desired_generation == 2
            await assert_exact_approval(case)
        events = await case.records(TraceEventRecord)
        assert sum(event.kind == "run_cancelled" for event in events) == 1


@pytest.mark.parametrize("decision", ["reject", "cancel"])
async def test_parked_terminal_decision_defers_exact_rollbacks_to_inspection(
    finalization, monkeypatch, decision,
):
    case = await parked_gate(finalization)
    older, newer = await case.pending_writes()

    async def unexpected_legacy_rollback(*args):
        pytest.fail("Temporal controls must defer all physical rollback")

    monkeypatch.setattr(case.service, "_rollback_workspace_changes", unexpected_legacy_rollback)
    if decision == "reject":
        view = await case.service.decide_approval(case.run_id, ApprovalInput(decision="reject"))
        assert view.status == "failed"
    else:
        view = await case.service.cancel(case.run_id)
        assert view.status == "cancelled"
    await case.service.cancel(case.run_id)
    registration = await case.get(TemporalRunRecord)
    assert registration.cleanup_phase == CleanupPhase.PENDING
    assert registration.desired_generation == 1 and registration.delivered_generation == 0
    assert (case.workspace / "sample.txt").read_text() == "current"
    await release_start_reservation(case)
    state = DurableState(case.factory)
    relay, = await state.reserve_relay(
        case.settings.temporal_route, RelayQueue.DISPATCH, limit=1, lease_seconds=30,
    )
    assert not await state.drain(relay)
    for target_uuid in (newer, older):
        inspection = await case.inspect()
        target, = inspection.targets
        assert inspection.observed_generation == 1 and target.kind is TargetKind.ROLLBACK
        assert target.target_uuid == target_uuid
        assert await case.advance(target) is AdvanceStatus.PROGRESSED
        assert await case.advance(target) is AdvanceStatus.REUSED
    assert (await case.inspect()).status is InspectStatus.TERMINAL
    assert (await case.get(TemporalRunRecord)).cleanup_phase == CleanupPhase.SETTLED
    assert (case.workspace / "sample.txt").read_text() == "base"
    assert {row.rollback_status for row in await case.records(ToolCallRecord)} == {"succeeded"}
    assert not await state.drain(relay)
    row = await case.get(TemporalRunRecord)
    assert await state.observe_coordinator(
        relay, namespace_uuid=row.namespace_uuid, state=CoordinatorState.CLOSED,
        first_chain_uuid=case.chain,
    )
    assert await state.drain(relay)
    assert (await case.get(TemporalRunRecord)).start_phase == StartPhase.DRAINED


async def test_settled_snapshot_gets_followup_in_same_cancel_transaction(finalization):
    case, target = await prepared_snapshot(finalization)
    assert await case.advance(target) is AdvanceStatus.PROGRESSED
    assert (await case.get(TemporalRunRecord)).finalizer_phase == FinalizerPhase.SETTLED
    await case.pending_writes()
    await case.service.cancel(case.run_id)
    row = await case.get(TemporalRunRecord)
    assert row.cleanup_phase == CleanupPhase.BLOCKED and row.desired_generation == 1
    assert row.diagnostic_code == DiagnosticCode.CLEANUP_REQUIRED
    assert row.finalizer_receipt_id == target.target_uuid
    assert (await case.get(VersionRecord, target.target_uuid)).status == "created"
    await release_start_reservation(case)
    state = DurableState(case.factory)
    relay, = await state.reserve_relay(
        case.settings.temporal_route, RelayQueue.DISPATCH, limit=1, lease_seconds=30,
    )
    assert await state.observe_coordinator(
        relay, namespace_uuid=row.namespace_uuid, state=CoordinatorState.OPEN,
        first_chain_uuid=case.chain,
    )
    assert (await case.get(TemporalRunRecord)).diagnostic_code is None
    for _ in range(2):
        assert (await case.inspect()).status is InspectStatus.BLOCKED
        execution = await case.service.execution(case.run_id)
        assert execution.execution_state == "blocked"
        assert execution.temporal.diagnostic_code is None
        assert execution.temporal.cleanup_diagnostic_code == DiagnosticCode.CLEANUP_REQUIRED
        assert execution.temporal.cleanup_diagnostic_age_seconds >= 0
    assert (case.workspace / "sample.txt").read_text() == "current"
    assert all(row.rollback_status == "pending" for row in await case.records(ToolCallRecord))
    events = await case.records(TraceEventRecord)
    assert len([event for event in events if event.kind == "durable_execution_blocked"]) == 1
    summary = await case.service.trace_summary(case.run_id)
    assert sum(event.kind == "durable_execution_blocked" for event in summary.events) == 1
    assert sum(event.kind == "run_succeeded" for event in events) == 0
    assert (await case.get(RunRecord)).final_output is None


@pytest.mark.parametrize("stage", ["prepared_rollback", "settled_rollback", "settled_snapshot"])
async def test_missing_finalizer_source_is_reported_once(finalization, monkeypatch, stage):
    if stage == "settled_snapshot":
        case, target = await prepared_snapshot(finalization)
        assert await case.advance(target) is AdvanceStatus.PROGRESSED
        model, calls = VersionRecord, case.git.calls
    else:
        case, target, calls, _, _ = await prepared_rollback(finalization, monkeypatch, 1)
        model = ToolCallRecord
        if stage == "settled_rollback":
            assert await case.advance(target) is AdvanceStatus.PROGRESSED
    before = len(calls)
    async with case.factory.begin() as session:
        await session.delete(await session.get(model, target.target_uuid))
    if stage == "settled_rollback":
        assert await case.advance(target) is AdvanceStatus.BLOCKED
    assert (await case.inspect()).status is InspectStatus.BLOCKED
    diagnosed = (await case.get(TemporalRunRecord)).diagnostic_at
    assert (await case.inspect()).status is InspectStatus.BLOCKED
    assert await case.advance(target) is AdvanceStatus.BLOCKED
    assert len(calls) == before
    row = await case.get(TemporalRunRecord)
    assert row.finalizer_target_uuid == target.target_uuid
    assert row.cleanup_phase == CleanupPhase.BLOCKED
    assert row.diagnostic_code == DiagnosticCode.CLEANUP_REQUIRED
    execution = await case.service.execution(case.run_id)
    assert execution.execution_state == "blocked" and execution.temporal.cleanup_phase == "blocked"
    health = await case.service.readiness()
    assert health.temporal.blocked == health.temporal.cleanup_blocked == 1
    full = await case.records(TraceEventRecord)
    blocked = [event for event in full if event.kind == "durable_execution_blocked"]
    summary = await case.service.trace_summary(case.run_id)
    assert len(blocked) == 1 and row.diagnostic_at == diagnosed and diagnosed is not None
    assert "recorded finalizer source is unavailable" in blocked[0].message
    assert sum(event.kind == "durable_execution_blocked" for event in summary.events) == 1


async def test_cancel_retains_admitted_task_and_late_usage_without_overlapping_cleanup(scenario):
    scenario.provider.steps = [write(), "Late answer must never become task output"]
    entered, finish = asyncio.Event(), asyncio.Event()

    async def pause_second_response(index):
        if index == 1:
            entered.set()
            await finish.wait()

    scenario.provider.observe = pause_second_response
    delivery = asyncio.create_task(scenario.advance())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        before, *_ = await scenario.rows()
        assert before.effect_phase == EffectPhase.ADMITTED
        await scenario.service.cancel(scenario.request.run_uuid)
        after, task, item, run, registration = await scenario.rows()
        assert (after.owner, after.claim_epoch, after.owner_expires_at) == (
            before.owner, before.claim_epoch, before.owner_expires_at,
        )
        assert run.status == task.status == item.status == "cancelled"
        assert item.lease_expires_at is None and registration.cleanup_phase == CleanupPhase.PENDING
        assert await scenario.inspect() is InspectStatus.WAITING
        assert registration.finalizer_phase is None
        await scenario.expire()
        assert await scenario.inspect() is InspectStatus.BLOCKED
    finally:
        finish.set()
        await asyncio.gather(delivery, return_exceptions=True)
    assert await delivery is AdvanceStatus.BLOCKED
    attempt, task, _, run, registration = await scenario.rows()
    assert attempt.effect_phase == EffectPhase.RECORDED and attempt.uncheckpointed_work
    assert run.status == "cancelled" and task.output is None
    assert registration.cleanup_phase == CleanupPhase.UNCERTAIN
    assert registration.uncertainty_code == DiagnosticCode.PROVIDER_OUTCOME_UNKNOWN
    assert [row.total_tokens for row in await scenario.receipts(UsageRecord)] == [5, 5]
    assert [row.rollback_status for row in await scenario.receipts(ToolCallRecord)] == ["pending"]
    assert await scenario.advance(fresh=True) is AdvanceStatus.BLOCKED
    assert len(scenario.provider.calls) == 2
    assert (scenario.workspace / "result.txt").read_text() == "one"


async def test_missing_workspace_is_marked_once_by_matching_activity(finalization):
    case = await finalization("standard")
    case.workspace.rmdir()
    unauthorized = replace(case.authority, verified_first_execution_uuid=uid())
    request = InspectRequest(case.run_id, case.chain)
    observation = await case.service.inspect_run(request, authority=unauthorized)
    assert observation.status is InspectStatus.BLOCKED
    assert (await case.get(TemporalRunRecord)).diagnostic_code is None
    for _ in range(2):
        assert (await case.inspect()).status is InspectStatus.BLOCKED
    registration = await case.get(TemporalRunRecord)
    assert registration.diagnostic_code == DiagnosticCode.WORKSPACE_UNAVAILABLE
    assert registration.diagnostic_at is not None
    events = await case.records(TraceEventRecord)
    blocks = [event.metadata_json["code"] for event in events
              if event.kind == "durable_execution_blocked"]
    assert blocks == [DiagnosticCode.WORKSPACE_UNAVAILABLE.value]
    case.workspace.mkdir()
    assert (await case.inspect()).status is InspectStatus.READY
    assert (await case.get(TemporalRunRecord)).diagnostic_code is None


@pytest.mark.parametrize("kind", [TargetKind.TASK, TargetKind.SNAPSHOT])
@pytest.mark.parametrize("expected", [AdvanceStatus.WAITING, AdvanceStatus.STALE])
async def test_idle_named_turn_commits_workspace_recovery(finalization, kind, expected):
    if kind is TargetKind.TASK:
        case = await finalization("standard")
        target, = (await case.inspect()).targets
        if expected is AdvanceStatus.WAITING:
            request = AdvanceRequest(
                case.run_id, case.chain, kind, target.target_uuid, target.revision,
            )
            claim = await case.service._claim_durable_target(
                request, authority=case.authority, admission_open=lambda: True,
            )
            assert claim.owner == case.authority.delivery_uuid
    else:
        case, target = await prepared_snapshot(finalization)
    if expected is AdvanceStatus.STALE:
        target = replace(target, revision=target.revision + 1)

    case.workspace.rmdir()
    assert (await case.inspect()).status is InspectStatus.BLOCKED
    case.workspace.mkdir()
    assert await case.advance(target, admission_open=lambda: kind is TargetKind.TASK) is expected
    registration = await case.get(TemporalRunRecord)
    assert registration.diagnostic_code is registration.diagnostic_at is None
    assert (await case.service.readiness()).temporal.blocked == 0
    assert not case.git.calls
    assert not await case.records(UsageRecord)


@pytest.mark.parametrize("fail_claim", [False, True])
async def test_workspace_recovery_shares_locked_claim_transaction(
    finalization, monkeypatch, fail_claim,
):
    case = await finalization("standard")
    target, = (await case.inspect()).targets
    case.workspace.rmdir()
    assert (await case.inspect()).status is InspectStatus.BLOCKED
    case.workspace.mkdir()
    observe_workspace = case.service._observe_workspace
    add_event = case.service._event
    locked_transaction = None

    async def capture_transaction(session, *args):
        nonlocal locked_transaction
        locked_transaction = session.sync_session.get_transaction()
        assert locked_transaction is not None
        await observe_workspace(session, *args)

    async def observe_staged_claim(session, run, kind, *args):
        event = await add_event(session, run, kind, *args)
        if kind == "task_claimed":
            assert session.sync_session.get_transaction() is locked_transaction
            await session.flush()
            registration = await case.get(TemporalRunRecord)
            assert registration.diagnostic_code == DiagnosticCode.WORKSPACE_UNAVAILABLE
            assert await case.get(TemporalTaskAttemptRecord, target.target_uuid) is None
            if fail_claim:
                raise RuntimeError("Claim interrupted")
        return event

    monkeypatch.setattr(case.service, "_observe_workspace", capture_transaction)
    monkeypatch.setattr(case.service, "_event", observe_staged_claim)
    request = AdvanceRequest(
        case.run_id, case.chain, target.kind, target.target_uuid, target.revision,
    )
    if fail_claim:
        with pytest.raises(RuntimeError, match="Claim interrupted"):
            await case.service._claim_durable_target(
                request, authority=case.authority, admission_open=lambda: True,
            )
    else:
        claim = await case.service._claim_durable_target(
            request, authority=case.authority, admission_open=lambda: True,
        )
        assert claim.owner == case.authority.delivery_uuid

    registration = await case.get(TemporalRunRecord)
    item = await case.get(QueueItemRecord, target.target_uuid)
    attempt = await case.get(TemporalTaskAttemptRecord, target.target_uuid)
    events = await case.records(TraceEventRecord)
    assert sum(row.kind == "task_claimed" for row in events) == int(not fail_claim)
    if fail_claim:
        assert registration.diagnostic_code == DiagnosticCode.WORKSPACE_UNAVAILABLE
        assert item.status == "queued" and attempt is None
    else:
        assert registration.diagnostic_code is None
        assert item.status == "claimed" and attempt.owner == case.authority.delivery_uuid


@pytest.mark.parametrize("committed", [False, True])
async def test_finalizer_claim_ack_loss_does_not_retry_commit(finalization, monkeypatch, committed):
    case, target = await prepared_snapshot(finalization)
    case.workspace.rmdir()
    assert (await case.inspect()).status is InspectStatus.BLOCKED
    case.workspace.mkdir()
    commit = AsyncSession.commit
    attempts = 0

    async def lose_ack(session):
        nonlocal attempts
        attempts += 1
        assert attempts == 1
        if committed:
            await commit(session)
        raise ConnectionError("Commit acknowledgement unavailable")

    monkeypatch.setattr(AsyncSession, "commit", lose_ack)
    assert await case.advance(target, authority=case.authority) is AdvanceStatus.WAITING
    assert attempts == 1 and not case.git.calls
    registration = await case.get(TemporalRunRecord)
    assert registration.finalizer_phase == FinalizerPhase.PREPARED
    assert registration.finalizer_epoch == int(committed)
    assert registration.finalizer_owner == (case.authority.delivery_uuid if committed else None)
    diagnostic = None if committed else DiagnosticCode.WORKSPACE_UNAVAILABLE
    assert registration.diagnostic_code == diagnostic


@pytest.mark.parametrize("lease_seconds", [-60, 60])
@pytest.mark.parametrize("application_status", ["running", "cancelled"])
async def test_claim_without_guard_records_uncertainty_without_reclaiming(
    finalization, lease_seconds, application_status,
):
    case = await finalization("standard")
    await case.pending_writes()
    worker = uid()
    async with case.factory.begin() as session:
        item = await session.scalar(select(QueueItemRecord).where(
            QueueItemRecord.run_id == case.run_id,
        ))
        task = await session.get(TaskRecord, item.task_id)
        run = await session.get(RunRecord, case.run_id)
        registration = await session.get(TemporalRunRecord, case.run_id)
        run.status = application_status
        task.status = "running"
        item.status, item.worker_id = "claimed", worker
        item.lease_expires_at = datetime.now(UTC) + timedelta(seconds=lease_seconds)
        registration.cleanup_phase = CleanupPhase.PENDING
    lease_before = (await case.get(QueueItemRecord, item.id)).lease_expires_at
    usage_before = {row.id for row in await case.records(UsageRecord)}
    unauthorized = replace(case.authority, verified_first_execution_uuid=uid())
    result = await case.service.inspect_run(
        InspectRequest(case.run_id, case.chain), authority=unauthorized,
    )
    assert result.status is InspectStatus.BLOCKED
    untouched = await case.get(TemporalRunRecord)
    assert untouched.uncertainty_code is None and untouched.desired_generation == 0
    assert not any(event.kind == "durable_execution_uncertain"
                   for event in await case.records(TraceEventRecord))

    target = AdvanceTarget(TargetKind.TASK, item.id, task.workflow_revision, TimeoutClass.TASK_1H)
    for _ in range(2):
        result = await case.inspect()
        assert result.status is InspectStatus.BLOCKED and not result.targets
        assert result.observed_generation == 1
        assert await case.advance(target) is AdvanceStatus.BLOCKED
    execution = await case.service.execution(case.run_id)
    assert execution.application_status == (
        "failed" if application_status == "running" else application_status
    )
    assert execution.execution_state == "uncertain"
    assert execution.temporal.uncertainty_code is DiagnosticCode.TASK_COMMIT_UNKNOWN
    assert execution.temporal.uncertainty_age_seconds is not None
    assert execution.temporal.cleanup_phase is CleanupPhase.UNCERTAIN
    assert execution.temporal.live_owners == 0 and execution.claimed_tasks == 1
    health = await case.service.readiness()
    assert health.temporal.uncertain == 1 and health.temporal.blocked == 0

    cancelled = await case.service.cancel(case.run_id)
    assert cancelled.status == execution.application_status
    assert (await case.get(TemporalRunRecord)).desired_generation == 1
    after = await case.get(QueueItemRecord, item.id)
    assert (after.status, after.worker_id, after.lease_expires_at) == (
        "claimed", worker, lease_before,
    )
    assert await case.get(TemporalTaskAttemptRecord, item.id) is None
    assert {row.id for row in await case.records(UsageRecord)} == usage_before
    assert all(row.rollback_status == "pending" for row in await case.records(ToolCallRecord))
    assert (case.workspace / "sample.txt").read_text() == "current"
    full = await case.service.trace(case.run_id)
    summary = await case.service.trace_summary(case.run_id)
    for trace in (full, summary):
        assert sum(event.kind == "durable_execution_uncertain" for event in trace.events) == 1
