import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from services.api.app import runtime
from services.api.app.durable_state import (
    DurableState,
    RelayQueue,
    TaskClaim,
    lock_registration,
    request_wake,
    sql_now,
)
from services.api.app.models import (
    ArtifactRecord,
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    TemporalTaskAttemptRecord,
    UsageRecord,
    VersionRecord,
)
from services.api.app.providers import MockProvider
from services.api.app.runtime import LostLease, QueueClaim, RunService
from services.api.app.schemas import ApprovalInput, RunCreate
from services.api.tests.test_durable_admission import admission_db as admission_db
from services.api.tests.test_runtime import UnchangedVersionControl
from services.worker.durable_contracts import (
    ActivityAuthority,
    AdvanceRequest,
    AdvanceStatus,
    InspectRequest,
    InspectStatus,
    TargetKind,
    TimeoutClass,
    workflow_id_for,
)


def uid():
    return str(uuid4())


def admission_open():
    return True


async def bind_run(factory, settings, run_id, *, attest=True):
    state = DurableState(factory)
    route = settings.temporal_route
    reservation, = await state.reserve_relay(route, RelayQueue.DISPATCH, limit=1, lease_seconds=30)
    assert reservation.run_id == run_id
    namespace, chain = uid(), uid()
    assert await state.begin_start(
        reservation, namespace_uuid=namespace, retention_seconds=86_400,
    )
    authority = ActivityAuthority(
        route, route.namespace, route.task_queue, workflow_id_for(run_id),
        chain, uid(), chain,
    )
    if attest:
        assert await state.attest_activity_chain(authority, chain, namespace)
    return authority, chain


async def add_task(session, run_id, priority, profile="cheap", depends=(), revision=1):
    task = TaskRecord(
        id=uid(), run_id=run_id, objective="Synthetic task", model_profile=profile,
        dependencies=list(depends), workflow_revision=revision,
    )
    session.add(task)
    await session.flush()
    item = QueueItemRecord(id=uid(), run_id=run_id, task_id=task.id, priority=priority)
    session.add(item)
    return item, task


async def only_item(factory, run_id):
    async with factory() as session:
        return await session.scalar(select(QueueItemRecord).where(QueueItemRecord.run_id == run_id))


@pytest.fixture
async def service():
    runtime_service = RunService(MockProvider(), False, UnchangedVersionControl())
    try:
        yield runtime_service
    finally:
        await runtime_service.aclose()


@pytest.mark.asyncio
async def test_every_local_entry_respects_registration_before_limits(
    admission_db, service, monkeypatch,
):
    factory, settings = admission_db
    temporal = await service.create(RunCreate(objective="Temporal queue"))
    authority, chain = await bind_run(factory, settings, temporal.id)
    item = await only_item(factory, temporal.id)
    async with factory.begin() as session:
        original = await session.get(QueueItemRecord, item.id)
        original.priority = 200
        for priority in range(150, 110, -1):
            await add_task(session, temporal.id, priority)
    outcome = await service._claim_durable_target(
        AdvanceRequest(temporal.id, chain, TargetKind.TASK, item.id, 1),
        authority=authority, admission_open=admission_open,
    )
    assert isinstance(outcome, TaskClaim)
    local_claim = QueueClaim(item.id, temporal.id, item.task_id, 1)
    assert not await service._heartbeat_claim(local_claim, authority.delivery_uuid)
    await service._settle_claim(local_claim, authority.delivery_uuid)
    assert (await only_item_status(factory, item.id)) == ("claimed", authority.delivery_uuid)
    async with factory() as session:
        with pytest.raises(LostLease):
            await service._fence(session, temporal.id, item.task_id)
    settings.code_context_enabled = True

    async def unexpected_repository(*args):
        pytest.fail("Local code-context access reached a registered run")

    monkeypatch.setattr(service, "_repository_context", unexpected_repository)
    with pytest.raises(LostLease):
        await service._execute_task(temporal.id, item.task_id)
    settings.code_context_enabled = False
    with pytest.raises(LostLease):
        await service._execute_task(temporal.id, item.task_id)

    async with factory.begin() as session:
        claimed = await session.get(QueueItemRecord, item.id)
        claimed.lease_expires_at = datetime.now(UTC) - timedelta(seconds=5)
        attempt = await session.get(TemporalTaskAttemptRecord, item.id)
        attempt.owner_expires_at = claimed.lease_expires_at
    assert not await service.work_once("local", temporal.id)
    assert await service._idle_status(temporal.id)
    await service.execute(temporal.id)

    failed = await service.create(RunCreate(objective="Idle Temporal finalization"))
    failed_item = await only_item(factory, failed.id)
    async with factory.begin() as session:
        failed_task = await session.get(TaskRecord, failed_item.task_id)
        failed_task.status = "failed"

    async def unexpected_rollback(*args):
        pytest.fail("Legacy finalizer reached an effect on a registered run")

    monkeypatch.setattr(service, "_rollback_workspace_changes", unexpected_rollback)
    await service._finalize_run(failed.id)
    settings.workflow_backend = "local"
    legacy = await service.create(RunCreate(objective="Local queue behind >32 Temporal tasks"))
    settings.workflow_backend = "temporal"
    assert await service.work_once("local")
    assert not await service.work_once("local")
    assert (await service.get(legacy.id)).status == "succeeded"
    assert (await service.get(failed.id)).status == "pending"
    assert (await only_item_status(factory, item.id)) == ("claimed", authority.delivery_uuid)
    async with factory() as session:
        assert await session.scalar(select(func.count()).select_from(ArtifactRecord).where(
            ArtifactRecord.run_id == temporal.id,
        )) == 0
        assert await session.scalar(select(func.count()).select_from(UsageRecord).where(
            UsageRecord.run_id == temporal.id,
        )) == 0


async def only_item_status(factory, item_id):
    async with factory() as session:
        item = await session.get(QueueItemRecord, item_id)
        return item.status, item.worker_id


@pytest.mark.asyncio
async def test_activity_authority_requires_route_chain_and_an_existing_workspace(
    admission_db, service,
):
    factory, settings = admission_db
    created = await service.create(RunCreate(objective="Synthetic authority"))
    authority, chain = await bind_run(factory, settings, created.id, attest=False)
    request = InspectRequest(created.id, chain)
    item = await only_item(factory, created.id)
    advance = AdvanceRequest(created.id, chain, TargetKind.TASK, item.id, 1)
    assert (await service.inspect_run(request, authority=authority)).status is InspectStatus.BLOCKED
    assert (await service.advance_run(
        advance, authority=authority, admission_open=admission_open,
    )).status is AdvanceStatus.BLOCKED

    async with factory() as session:
        row = await session.get(TemporalRunRecord, created.id)
        namespace = row.namespace_uuid
        assert row.first_chain_uuid is None
    state = DurableState(factory)
    assert await state.attest_activity_chain(authority, chain, namespace)
    async with factory.begin() as session:
        await runtime.transaction_gate(session, created.id)
        row = await lock_registration(session, created.id)
        request_wake(row, await sql_now(session))

    continued = replace(authority, execution_run_uuid=uid(), verified_first_execution_uuid=None)
    wrong_route = replace(authority.route, address="another.test:7233")
    invalid = (
        (request, replace(authority, workflow_id=workflow_id_for(uid()))),
        (request, replace(authority, route=wrong_route)),
        (request, replace(authority, verified_first_execution_uuid=uid())),
        (InspectRequest(created.id, uid()), continued),
    )
    for invalid_request, invalid_authority in invalid:
        result = await service.inspect_run(invalid_request, authority=invalid_authority)
        assert result.status is InspectStatus.BLOCKED and result.observed_generation == 0
    settings.temporal_address = wrong_route.address
    assert (await service.inspect_run(
        request, authority=continued,
    )).status is InspectStatus.BLOCKED
    assert (await service.inspect_run(
        request, authority=replace(continued, route=wrong_route),
    )).status is InspectStatus.BLOCKED
    settings.temporal_address = authority.route.address

    for path in (None, ".", "/missing-synthetic-workspace"):
        async with factory.begin() as session:
            run = await session.get(RunRecord, created.id)
            run.workspace_root = path
        assert (await service.inspect_run(
            request, authority=continued,
        )).status is InspectStatus.BLOCKED
    async with factory.begin() as session:
        run = await session.get(RunRecord, created.id)
        run.workspace_root = settings.project_context_roots
    result = await service.inspect_run(request, authority=continued)
    assert result.status is InspectStatus.READY and result.observed_generation == 1

    settings.workflow_backend = "local"
    local = await service.create(RunCreate(objective="Legacy local activity denied"))
    local_authority = replace(continued, workflow_id=workflow_id_for(local.id))
    local_item = await only_item(factory, local.id)
    assert (await service.inspect_run(
        InspectRequest(local.id, chain), authority=local_authority,
    )).status is InspectStatus.BLOCKED
    assert await service._claim_durable_target(
        AdvanceRequest(local.id, chain, TargetKind.TASK, local_item.id, 1),
        authority=local_authority, admission_open=admission_open,
    ) is AdvanceStatus.BLOCKED
    assert await service._claim_next("local", local.id)


@pytest.mark.asyncio
async def test_exact_claim_rechecks_dependencies_priority_revision_and_shared_limits(
    admission_db, service,
):
    factory, settings = admission_db
    settings.max_concurrent_tasks = 2
    settings.max_concurrent_tasks_per_profile = 1
    temporal = await service.create(RunCreate(objective="Named targets"))
    authority, chain = await bind_run(factory, settings, temporal.id)
    item = await only_item(factory, temporal.id)
    async with factory.begin() as session:
        task = await session.get(TaskRecord, item.task_id)
        task.model_profile = "cheap"
        item_row = await session.get(QueueItemRecord, item.id)
        item_row.priority = 90
        lower, _ = await add_task(session, temporal.id, 80)
        blocked, _ = await add_task(session, temporal.id, 100, "strong", [item.task_id])
        strong, _ = await add_task(session, temporal.id, 85, "strong")
    inspect = InspectRequest(temporal.id, chain)
    result = await service.inspect_run(inspect, authority=authority)
    assert [target.target_uuid for target in result.targets] == [item.id, strong.id]

    async def claim(target, revision=1, predicate=admission_open, caller=authority):
        return await service._claim_durable_target(
            AdvanceRequest(temporal.id, chain, TargetKind.TASK, target, revision),
            authority=caller, admission_open=predicate,
        )

    for target, revision in ((uid(), 1), (item.id, 2), (lower.id, 1), (blocked.id, 1)):
        assert await claim(target, revision) is AdvanceStatus.STALE
    request = AdvanceRequest(temporal.id, chain, TargetKind.TASK, item.id, 1)
    assert (await service.advance_run(
        request, authority=authority, admission_open=lambda: False,
    )).status is AdvanceStatus.WAITING
    assert await claim(item.id, predicate=lambda: False) is AdvanceStatus.WAITING
    assert await only_item_status(factory, item.id) == ("queued", None)

    settings.workflow_backend = "local"
    local = await service.create(RunCreate(objective="Local strong profile"))
    local_item = await only_item(factory, local.id)
    async with factory.begin() as session:
        (await session.get(TaskRecord, local_item.task_id)).model_profile = "strong"
    local_owner = await service._claim_next("local", local.id)
    assert local_owner is not None
    result = await service.inspect_run(inspect, authority=authority)
    assert [target.target_uuid for target in result.targets] == [item.id]
    acquired = await claim(item.id)
    assert isinstance(acquired, TaskClaim) and acquired.owner == authority.delivery_uuid
    assert acquired.epoch == 1 and acquired.attempt_cap == 2
    other_delivery = replace(authority, delivery_uuid=uid())
    assert await claim(item.id, caller=other_delivery) is AdvanceStatus.WAITING
    assert await claim(strong.id, caller=other_delivery) is AdvanceStatus.STALE
    assert (await service.inspect_run(inspect, authority=other_delivery)).status is (
        InspectStatus.WAITING
    )
    assert await only_item_status(factory, item.id) == ("claimed", authority.delivery_uuid)

    await service._settle_claim(local_owner, "local")
    peer = await service.create(RunCreate(objective="Local cheap profile"))
    peer_item = await only_item(factory, peer.id)
    async with factory.begin() as session:
        (await session.get(TaskRecord, peer_item.task_id)).model_profile = "cheap"
    assert await service._claim_next("local", peer.id) is None


@pytest.mark.asyncio
async def test_live_then_published_and_exact_snapshot_have_no_local_effects(
    admission_db, service, monkeypatch,
):
    factory, settings = admission_db

    def unexpected_snapshot(**kwargs):
        pytest.fail("A snapshot ran without admission")

    monkeypatch.setattr(service.version_control, "snapshot", unexpected_snapshot)
    created = await service.create(RunCreate(
        objective="Committed delivery cycle", workflow="delivery_cycle",
    ))
    authority, chain = await bind_run(factory, settings, created.id)
    task_revision = 7
    async with factory.begin() as session:
        tasks = (await session.execute(
            select(TaskRecord, QueueItemRecord)
            .join(QueueItemRecord, QueueItemRecord.task_id == TaskRecord.id)
            .where(TaskRecord.run_id == created.id)
        )).all()
        ((evaluator, item),) = [
            (task, queued) for task, queued in tasks if task.agent_role == "evaluator"
        ]
        evaluator.workflow_revision = task_revision
        for task, queued in tasks:
            if task.id != evaluator.id:
                task.status = "succeeded"
                queued.status = "completed"
    inspect = InspectRequest(created.id, chain)
    advance = AdvanceRequest(created.id, chain, TargetKind.TASK, item.id, task_revision)
    claim = await service._claim_durable_target(
        advance, authority=authority, admission_open=admission_open,
    )
    assert isinstance(claim, TaskClaim)
    async with factory.begin() as session:
        task = await session.get(TaskRecord, item.task_id)
        task.status = "succeeded"
        task.output = "GOAL_ACHIEVED: yes"
    assert (await service.advance_run(
        advance, authority=authority, admission_open=admission_open,
    )).status is AdvanceStatus.WAITING
    assert (await service.inspect_run(inspect, authority=authority)).status is InspectStatus.WAITING
    assert await only_item_status(factory, item.id) == ("claimed", authority.delivery_uuid)

    async with factory.begin() as session:
        now = await sql_now(session)
        attempt = await session.get(TemporalTaskAttemptRecord, item.id)
        attempt.owner_expires_at = now - timedelta(seconds=1)
        (await session.get(QueueItemRecord, item.id)).lease_expires_at = attempt.owner_expires_at
    result = await service.inspect_run(inspect, authority=authority)
    assert result.status is InspectStatus.READY
    selected, = result.targets
    assert (selected.kind, selected.revision, selected.timeout) == (
        TargetKind.SNAPSHOT, 1, TimeoutClass.FINALIZER_5M,
    )
    assert await only_item_status(factory, item.id) == ("completed", None)
    assert (await service.advance_run(
        advance, authority=authority, admission_open=admission_open,
    )).status is AdvanceStatus.REUSED
    exact = AdvanceRequest(
        created.id, chain, selected.kind, selected.target_uuid, selected.revision,
    )
    for candidate in (replace(exact, target_uuid=uid()), replace(exact, revision=task_revision)):
        assert (await service.advance_run(
            candidate, authority=authority, admission_open=admission_open,
        )).status is AdvanceStatus.STALE
    assert (await service.advance_run(
        exact, authority=authority, admission_open=lambda: False,
    )).status is AdvanceStatus.WAITING
    async with factory() as session:
        row = await session.get(TemporalRunRecord, created.id)
        assert row.finalizer_target_uuid == selected.target_uuid
        assert row.finalizer_epoch == 0 and row.finalizer_owner is None
        assert await session.get(VersionRecord, selected.target_uuid) is None


@pytest.mark.asyncio
async def test_expired_pristine_claim_requeues_and_terminal_waits_for_live_owner(
    admission_db, service, monkeypatch,
):
    factory, settings = admission_db
    created = await service.create(RunCreate(objective="Pristine recovery"))
    authority, chain = await bind_run(factory, settings, created.id)
    item = await only_item(factory, created.id)
    inspect = InspectRequest(created.id, chain)
    advance = AdvanceRequest(created.id, chain, TargetKind.TASK, item.id, 1)
    first = await service._claim_durable_target(
        advance, authority=authority, admission_open=admission_open,
    )
    assert isinstance(first, TaskClaim)
    async with factory.begin() as session:
        task_attempt = await session.get(TemporalTaskAttemptRecord, item.id)
        task_attempt.owner_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        (await session.get(QueueItemRecord, item.id)).lease_expires_at = (
            task_attempt.owner_expires_at
        )
    result = await service.inspect_run(inspect, authority=authority)
    assert [target.target_uuid for target in result.targets] == [item.id]
    assert await only_item_status(factory, item.id) == ("queued", None)

    settings.max_task_attempts = 1
    successor = replace(authority, delivery_uuid=uid())
    second = await service._claim_durable_target(
        advance, authority=successor, admission_open=admission_open,
    )
    assert isinstance(second, TaskClaim)
    assert second.epoch == first.epoch + 1
    assert second.owner == successor.delivery_uuid
    assert second.attempt_cap == first.attempt_cap == 2
    assert not await DurableState(factory).renew_task(
        first, lease_seconds=settings.task_lease_seconds, admission_open=admission_open,
    )

    async def unexpected_rollback(*args):
        pytest.fail("Legacy rollback overlapped a live Temporal owner")

    monkeypatch.setattr(service, "_rollback_workspace_changes", unexpected_rollback)
    assert (await service.cancel(created.id)).status == "cancelled"
    assert (await service.inspect_run(
        inspect, authority=successor,
    )).status is InspectStatus.WAITING
    async with factory.begin() as session:
        durable_attempt = await session.get(TemporalTaskAttemptRecord, item.id)
        assert durable_attempt.owner == second.owner
        assert durable_attempt.outer_attempt == 0 and durable_attempt.inner_step == 0
        durable_attempt.owner_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    assert (await service.inspect_run(
        inspect, authority=successor,
    )).status is InspectStatus.TERMINAL


@pytest.mark.asyncio
async def test_temporal_approval_never_spawns_inline_when_admissions_flip(
    admission_db, service, monkeypatch,
):
    factory, settings = admission_db
    created = await service.create(RunCreate(
        objective="Protected action", workflow="human_approval",
    ))
    authority, chain = await bind_run(factory, settings, created.id)
    async with factory.begin() as session:
        run = await session.get(RunRecord, created.id)
        run.status = "waiting_approval"
    assert (await service.inspect_run(
        InspectRequest(created.id, chain), authority=authority,
    )).status is InspectStatus.APPROVAL
    settings.workflow_backend = "local"
    service.inline_worker_enabled = True

    async def unexpected_execution(*args):
        pytest.fail("Temporal approval spawned a local inline worker")

    monkeypatch.setattr(service, "execute", unexpected_execution)
    await service.decide_approval(created.id, ApprovalInput(decision="approve"))
    assert not service._jobs
    assert await service._claim_next("local", created.id) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("admission_db", ["postgresql"], indirect=True)
async def test_postgres_recovery_rechecks_after_waiting_for_run_lock(
    admission_db, service, monkeypatch,
):
    factory, settings = admission_db
    settings.workflow_backend = "local"
    created = await service.create(RunCreate(objective="Concurrent lease renewal"))
    claim = await service._claim_next("original", created.id)
    async with factory.begin() as session:
        item = await session.get(QueueItemRecord, claim.queue_item_id)
        item.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)

    waiting = asyncio.Event()
    original_gate = runtime.transaction_gate

    async def signal_before_run_lock(session, run_id=None):
        if run_id == created.id:
            waiting.set()
        await original_gate(session, run_id)

    monkeypatch.setattr(runtime, "transaction_gate", signal_before_run_lock)
    async with factory.begin() as holder:
        await original_gate(holder, created.id)
        worker = asyncio.create_task(service._claim_next("contender", None))
        await asyncio.wait_for(waiting.wait(), 3)
        item = await holder.get(QueueItemRecord, claim.queue_item_id)
        item.lease_expires_at = datetime.now(UTC) + timedelta(seconds=60)

    assert await asyncio.wait_for(worker, 3) is None
    assert await only_item_status(factory, claim.queue_item_id) == ("claimed", "original")
