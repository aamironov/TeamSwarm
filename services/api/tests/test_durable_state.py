import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from services.api.app.db import init_db
from services.api.app.durable_state import (
    DurableState,
    FinalizerTarget,
    RelayQueue,
    WorkState,
    authorize_activity,
    claim_finalizer,
    claim_task,
    classify_finalizer,
    classify_task,
    consume_finalizer,
    finalizer_receipt,
    live_owner_exists,
    lock_registration,
    lock_task,
    mark_finalizer_uncertain,
    mark_task_uncertain,
    observe_generation,
    prepare_finalizer,
    record_finalizer_receipt,
    record_known_failure,
    record_task_effect,
    register_run,
    request_wake,
    settle_task,
    sql_now,
    task_can_continue,
)
from services.api.app.models import (
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    TemporalTaskAttemptRecord,
    ToolCallRecord,
    TraceEventRecord,
    UsageRecord,
    VersionRecord,
)
from services.api.app.queue_scheduler import transaction_gate
from services.api.tests.test_durable_schema import _disposable_postgres_url, _engine
from services.worker.durable_contracts import (
    MAX_RELAY_RETRIES,
    ActivityAuthority,
    CleanupPhase,
    CoordinatorState,
    DiagnosticCode,
    EffectKind,
    EffectPhase,
    FinalizerPhase,
    StartPhase,
    TargetKind,
    TemporalRoute,
    workflow_id_for,
)

ROUTE = TemporalRoute("example.test:7233", "default", "teamswarm")
OTHER_QUEUE = TemporalRoute("example.test:7233", "default", "other")
RETENTION = 86_400


def uid():
    return str(uuid4())


def allow():
    return True


@dataclass
class Graph:
    run: str
    task: str
    item: str


class Database:
    def __init__(self, writer_engine, reader_engine):
        self.factory = async_sessionmaker(writer_engine, expire_on_commit=False)
        self.reader = async_sessionmaker(reader_engine, expire_on_commit=False)
        self.state = DurableState(self.factory)

    async def create_graph(self, *, route=ROUTE):
        graph = Graph(uid(), uid(), uid())
        async with self.factory() as session:
            await transaction_gate(session)
            session.add(RunRecord(
                id=graph.run, objective="synthetic graph", token_limit=100, cost_limit_usd=1,
            ))
            await session.flush()
            session.add(TaskRecord(
                id=graph.task, run_id=graph.run, objective="synthetic task", model_profile="fast",
            ))
            await session.flush()
            session.add(QueueItemRecord(id=graph.item, run_id=graph.run, task_id=graph.task))
            if route is not None:
                register_run(session, graph.run, route)
            await session.commit()
        return graph

    @asynccontextmanager
    async def locked(self, graph, *, scheduler=False):
        async with self.factory() as session:
            if scheduler:
                await transaction_gate(session)
            if not scheduler or session.bind.dialect.name == "postgresql":
                await transaction_gate(session, graph.run)
            run = await session.get(RunRecord, graph.run)
            row = await lock_registration(session, graph.run)
            yield session, run, row, await sql_now(session)
            await session.commit()

    async def read(self, model, key):
        async with self.reader() as reader:
            return await reader.get(model, key)

    async def reserve(self, queue=RelayQueue.DISPATCH, *, lease_seconds=30):
        reservations = await self.state.reserve_relay(
            ROUTE, queue, limit=1, lease_seconds=lease_seconds
        )
        assert len(reservations) == 1
        return reservations[0]

    async def start_proof(self):
        reservation = await self.reserve()
        namespace = uid()
        assert await self.state.begin_start(
            reservation, namespace_uuid=namespace, retention_seconds=RETENTION
        )
        return reservation, namespace

    async def claim(self, graph, *, cap=1, revision=1):
        async with self.locked(graph, scheduler=True) as (session, run, row, now):
            rows = await lock_task(session, run, row, graph.item)
            claim = await claim_task(
                session, rows, revision=revision, owner=uid(), attempt_cap=cap,
                now=now, lease_seconds=30, admission_open=allow,
            )
            if claim is not None:
                rows.item.status = "claimed"
                rows.item.worker_id = claim.owner
                rows.item.lease_expires_at = rows.attempt.owner_expires_at
                rows.task.status = run.status = "running"
            return claim

    async def expire_task(self, graph, *, requeue=False):
        async with self.locked(graph) as (session, run, row, now):
            rows = await lock_task(session, run, row, graph.item)
            rows.attempt.owner_expires_at = rows.item.lease_expires_at = now - timedelta(seconds=1)
            if requeue:
                rows.item.status = "queued"
                rows.task.status = "pending"

    async def cancel(self, graph):
        async with self.locked(graph) as (session, run, row, now):
            run.status = "cancelled"
            task = await session.get(TaskRecord, graph.task)
            item = await session.get(QueueItemRecord, graph.item)
            task.status = item.status = "cancelled"
            item.worker_id = item.lease_expires_at = None
            request_wake(row, now)


@pytest.fixture(params=["sqlite", "postgresql"])
async def database(request, tmp_path):
    admin = None
    schema = None
    if request.param == "sqlite":
        url = f"sqlite+aiosqlite:///{tmp_path / 'durable-state.sqlite'}"
    else:
        url = _disposable_postgres_url()
        schema = f"dur02_{uuid4().hex}"
        admin = create_async_engine(url)
        async with admin.begin() as connection:
            await connection.execute(text(f"CREATE SCHEMA {schema}"))
    engine = _engine(url, schema)
    reader = _engine(url, schema)
    try:
        await init_db(database_engine=engine)
        yield Database(engine, reader)
    finally:
        await reader.dispose()
        await engine.dispose()
        if admin is not None:
            try:
                async with admin.begin() as connection:
                    await connection.execute(text(f"DROP SCHEMA {schema} CASCADE"))
            finally:
                await admin.dispose()


async def test_reservation_is_committed_and_exclusive_and_route_ordered(database):
    first = await database.create_graph()
    second = await database.create_graph()
    other = await database.create_graph(route=OTHER_QUEUE)
    async with database.locked(first) as (_, _, row, now):
        row.dispatch_due_at = now - timedelta(seconds=5)
    async with database.locked(second) as (_, _, row, now):
        row.dispatch_due_at = now - timedelta(seconds=1)

    reserved = await asyncio.gather(*(
        database.state.reserve_relay(ROUTE, RelayQueue.DISPATCH, limit=2, lease_seconds=30)
        for _ in range(4)
    ))
    result = [entry for group in reserved for entry in group]
    assert {entry.run_id for entry in result} == {first.run, second.run}
    assert len(result) == 2
    for group in reserved:
        assert [entry.run_id for entry in group] == [
            run_id for run_id in (first.run, second.run) if run_id in {e.run_id for e in group}
        ]
    for entry in result:
        observed = await database.read(TemporalRunRecord, entry.run_id)
        assert observed.relay_token == entry.token
        assert observed.start_phase == StartPhase.PENDING
        assert observed.first_start_at is None
    assert (await database.read(TemporalRunRecord, other.run)).relay_token is None

    async with database.locked(first) as (_, _, row, now):
        row.relay_expires_at = now - timedelta(seconds=1)
    replacement = await database.reserve()
    old = next(entry for entry in result if entry.run_id == first.run)
    assert replacement.run_id == first.run and replacement.token != old.token
    assert not await database.state.finish_relay(old)
    assert (await database.read(TemporalRunRecord, first.run)).relay_token == replacement.token


@pytest.mark.parametrize("queue", list(RelayQueue))
async def test_relay_renewal_commits_only_expiry_and_keeps_captured_intent(database, queue):
    graph = await database.create_graph()
    first, namespace = await database.start_proof()
    assert await database.state.finish_relay(first)
    async with database.locked(graph) as (_, _, row, now):
        assert request_wake(row, now) == 1
        row.reconcile_due_at = now - timedelta(seconds=5)
    reservation = await database.reserve(queue, lease_seconds=5)
    assert reservation.queue == queue and reservation.generation == 1
    assert reservation.start_proof.namespace_uuid == namespace
    async with database.locked(graph) as (_, _, row, now):
        assert request_wake(row, now) == 2
    before = await database.read(TemporalRunRecord, graph.run)

    renewed = await database.state.renew_relay(reservation, lease_seconds=10)
    assert renewed.expires_at > reservation.expires_at
    assert renewed == replace(reservation, expires_at=renewed.expires_at)
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.relay_expires_at > before.relay_expires_at
    assert observed.relay_expires_at.replace(tzinfo=renewed.expires_at.tzinfo) == renewed.expires_at
    assert observed.relay_token == reservation.token
    assert observed.dispatch_due_at == before.dispatch_due_at
    assert observed.reconcile_due_at == before.reconcile_due_at
    assert observed.desired_generation == before.desired_generation == 2
    assert observed.delivered_generation == before.delivered_generation
    assert observed.start_phase == before.start_phase
    assert observed.first_start_at == before.first_start_at
    assert observed.start_proof_deadline == before.start_proof_deadline
    assert observed.namespace_uuid == before.namespace_uuid
    assert observed.namespace_retention_seconds == before.namespace_retention_seconds

    # An earlier handle with the same live token cannot shorten the SQL lease.
    assert await database.state.renew_relay(reservation, lease_seconds=1.1) == renewed
    assert await database.state.finish_relay(renewed)


async def test_relay_renewal_refuses_mismatched_expired_and_reclaimed_tokens(database):
    graph = await database.create_graph()
    reservation = await database.reserve()
    for wrong in (
        replace(reservation, token=uid()),
        replace(reservation, route_fingerprint=OTHER_QUEUE.fingerprint),
        replace(reservation, workflow_id=workflow_id_for(uid())),
    ):
        assert await database.state.renew_relay(wrong, lease_seconds=10) is None
    before = await database.read(TemporalRunRecord, graph.run)
    assert before.relay_token == reservation.token
    assert before.relay_expires_at.replace(tzinfo=reservation.expires_at.tzinfo) == (
        reservation.expires_at
    )

    async with database.locked(graph) as (_, _, row, now):
        row.relay_expires_at = now - timedelta(seconds=1)
    expired = await database.read(TemporalRunRecord, graph.run)
    assert await database.state.renew_relay(reservation, lease_seconds=10) is None
    assert (await database.read(TemporalRunRecord, graph.run)).relay_expires_at == (
        expired.relay_expires_at
    )

    replacement = await database.reserve()
    assert replacement.token != reservation.token
    before = await database.read(TemporalRunRecord, graph.run)
    assert await database.state.renew_relay(reservation, lease_seconds=10) is None
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.relay_token == replacement.token
    assert observed.relay_expires_at == before.relay_expires_at


async def test_positive_observation_adopted_after_expired_proof_and_lookup_loss(database):
    graph = await database.create_graph()
    reserved, namespace = await database.start_proof()
    first = await database.read(TemporalRunRecord, graph.run)
    assert first.start_phase == StartPhase.POSSIBLY_SENT
    assert first.namespace_uuid == namespace
    assert first.start_proof_deadline - first.first_start_at == timedelta(minutes=5)

    # Lose the Start reply and cross the horizon using consistent committed SQL timestamps.
    assert await database.state.finish_relay(reserved, error=DiagnosticCode.START_UNAVAILABLE)
    async with database.locked(graph) as (_, _, row, now):
        row.first_start_at = now - timedelta(minutes=6)
        row.start_proof_deadline = row.first_start_at + timedelta(minutes=5)
        row.dispatch_due_at = now
    original = await database.read(TemporalRunRecord, graph.run)

    lookup = await database.reserve()
    assert await database.state.finish_relay(lookup, error=DiagnosticCode.LOOKUP_UNAVAILABLE)
    waiting = await database.read(TemporalRunRecord, graph.run)
    assert waiting.diagnostic_code == DiagnosticCode.LOOKUP_UNAVAILABLE
    assert waiting.start_phase == StartPhase.POSSIBLY_SENT
    assert waiting.reconcile_due_at is not None

    async with database.locked(graph) as (_, _, row, now):
        row.reconcile_due_at = now
    absence = await database.reserve(RelayQueue.RECONCILE)
    assert not await database.state.begin_start(
        absence, namespace_uuid=namespace, retention_seconds=RETENTION
    )
    blocked = await database.read(TemporalRunRecord, graph.run)
    assert blocked.start_phase == StartPhase.BLOCKED
    assert blocked.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
    assert blocked.reconcile_due_at is not None
    assert blocked.first_start_at == original.first_start_at
    assert blocked.start_proof_deadline == original.start_proof_deadline
    block_event, = await _relay_block_events(database, graph.run)

    chain = uid()
    assert await database.state.observe_coordinator(
        absence, namespace_uuid=namespace, state=CoordinatorState.OPEN, first_chain_uuid=chain,
    )
    adopted = await database.read(TemporalRunRecord, graph.run)
    assert adopted.start_phase == StartPhase.ACKNOWLEDGED
    assert adopted.first_chain_uuid == chain
    assert adopted.start_proof_deadline == original.start_proof_deadline
    recovered, = await _relay_block_events(database, graph.run)
    assert recovered.id == block_event.id
    assert recovered.metadata_json == {**block_event.metadata_json, "recovered": True}
    assert not await database.state.begin_start(
        absence, namespace_uuid=namespace, retention_seconds=RETENTION
    )


async def _relay_block_events(database, run_id):
    async with database.reader() as session:
        return list(await session.scalars(select(TraceEventRecord).where(
            TraceEventRecord.run_id == run_id,
            TraceEventRecord.kind == "durable_execution_blocked",
            TraceEventRecord.metadata_json["source"].as_string() == "relay",
        )))


@pytest.mark.parametrize("producer", ["begin_start", "observe_coordinator"])
@pytest.mark.parametrize("lost_ack", [False, True])
async def test_atomic_relay_block_survives_first_sdk_attestation(
    database, monkeypatch, producer, lost_ack,
):
    # These fixtures use real SDK ActivityEnvironment and synthetic runtime/RPCs.
    from services.api.tests.test_durable_activities import Runtime, environment
    from services.api.tests.test_durable_dispatch import FakeTransport, due, tick
    from services.worker.activities import DurableActivities
    from services.worker.dispatch import TemporalRelay
    from services.worker.durable_contracts import InspectRequest, InspectStatus

    graph = await database.create_graph()
    transport = FakeTransport()
    namespace = transport.namespace
    relay = TemporalRelay(database.state, transport, concurrency=1, lease_seconds=30)

    async def lose_start_reply(run_id):
        raise TimeoutError("synthetic lost Start reply")

    transport.start_hook = lose_start_reply
    assert await tick(relay) == 1
    execution = transport.executions[graph.run]
    before = await database.read(TemporalRunRecord, graph.run)
    assert before.start_phase == StartPhase.POSSIBLY_SENT
    assert before.first_chain_uuid is None
    assert not await _relay_block_events(database, graph.run)

    async with database.locked(graph) as (session, _, _, now):
        workspace = TraceEventRecord(
            run_id=graph.run, kind="durable_execution_blocked", message="Workspace unavailable.",
            metadata_json={"code": "workspace_unavailable", "unavailable_since": 1},
            created_at=now,
        )
        session.add(workspace)
    workspace_metadata = workspace.metadata_json.copy()

    transport.namespace = uid()
    if producer == "begin_start":
        transport.executions.pop(graph.run)
    await due(database, graph)
    committed, resume = asyncio.Event(), asyncio.Event()
    commit = AsyncSession.commit
    statements = []
    engine = database.factory.kw["bind"].sync_engine

    def capture_sql(connection, cursor, statement, parameters, context, executemany):
        statements.append(" ".join(statement.lower().split()))

    async def hold_block_ack(session):
        blocking = any(
            isinstance(row, TemporalRunRecord) and row.start_phase == StartPhase.BLOCKED
            for row in session.dirty
        )
        await commit(session)
        if blocking and not committed.is_set():
            committed.set()
            await resume.wait()
            if lost_ack:
                raise TimeoutError("synthetic lost block commit acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(AsyncSession, "commit", hold_block_ack)
        sqlalchemy_event.listen(engine, "before_cursor_execute", capture_sql)
        try:
            assert await relay.poll_once() == 1
            await asyncio.wait_for(committed.wait(), timeout=5)
            blocked = await database.read(TemporalRunRecord, graph.run)
            assert blocked.start_phase == StartPhase.BLOCKED
            assert blocked.first_chain_uuid is None
            original, = await _relay_block_events(database, graph.run)
            assert original.created_at == blocked.diagnostic_at
            assert original.metadata_json == {
                "code": DiagnosticCode.START_OUTCOME_UNPROVEN, "source": "relay",
            }
            audit = next(i for i, sql in enumerate(statements)
                         if sql.startswith("insert into trace_events"))
            registration = max(i for i, sql in enumerate(statements[:audit])
                               if "from temporal_runs" in sql and sql.startswith("select"))
            if engine.dialect.name == "postgresql":
                gate = max(i for i, sql in enumerate(statements[:registration])
                           if sql.startswith("select id from runs") and "for update" in sql)
                assert "for update" in statements[registration]
            else:
                gate = max(i for i, sql in enumerate(statements[:registration])
                           if sql == "begin immediate")
            assert gate < registration < audit
            assert all("pg_advisory_xact_lock" not in sql for sql in statements)

            # The original relay is still awaiting its SQL helper. The SDK
            # performs pinned execution/namespace proof and commits the latch.
            transport.namespace = namespace
            transport.executions[graph.run] = execution
            runtime = Runtime()
            activities = DurableActivities(runtime, database.state, transport, accepting=allow)
            env = environment(graph.run, execution.execution_run_uuid)
            request = InspectRequest(graph.run, execution.first_execution_uuid)
            assert (await env.run(activities.inspect, request)).status is InspectStatus.APPROVAL
            assert transport.calls[-2:] == [
                ("describe", graph.run, execution.execution_run_uuid), ("namespace",),
            ]
            recovered, = await _relay_block_events(database, graph.run)
            assert recovered.id == original.id
            assert recovered.metadata_json == {**original.metadata_json, "recovered": True}
            latched = await database.read(TemporalRunRecord, graph.run)
            assert latched.start_phase == StartPhase.ACKNOWLEDGED
            assert latched.coordinator_state == CoordinatorState.OPEN
            assert latched.first_chain_uuid == execution.first_execution_uuid
        finally:
            resume.set()
            await relay.drain()
            sqlalchemy_event.remove(engine, "before_cursor_execute", capture_sql)

    released = await database.read(TemporalRunRecord, graph.run)
    assert (released.relay_token is not None) == lost_ack
    await due(database, graph, expire=True)
    replacement = TemporalRelay(database.state, transport, concurrency=1)
    assert await tick(replacement) == 1
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.relay_token is None
    assert observed.diagnostic_code is None
    assert observed.start_proof_deadline == before.start_proof_deadline
    assert {event.id for event in await _relay_block_events(database, graph.run)} == {original.id}

    transport.namespace = uid()
    await due(database, graph)
    assert await tick(replacement) == 1
    events = {event.id: event.metadata_json
              for event in await _relay_block_events(database, graph.run)}
    assert events.pop(original.id) == recovered.metadata_json
    second_id, = events
    for lookups_available in (False, True, True):
        transport.lookup_error = not lookups_available
        await due(database, graph)
        assert await tick(replacement) == 1
        assert {event.id: event.metadata_json
                for event in await _relay_block_events(database, graph.run)} == {
            original.id: recovered.metadata_json, second_id: original.metadata_json,
        }
    assert transport.calls.count(("start", graph.run)) == 1
    assert all(call[0] != "signal" for call in transport.calls)
    assert (await database.read(TraceEventRecord, workspace.id)).metadata_json == workspace_metadata


@pytest.mark.parametrize("change", ["namespace", "retention", "clock", None])
async def test_initial_absence_retry_uses_original_proof(database, change):
    graph = await database.create_graph()
    reserved, namespace = await database.start_proof()
    assert await database.state.finish_relay(reserved)
    if change == "clock":
        async with database.locked(graph) as (_, _, row, now):
            row.first_start_at = now + timedelta(seconds=60)
            row.start_proof_deadline = row.first_start_at + timedelta(minutes=5)
    original = await database.read(TemporalRunRecord, graph.run)
    retry = await database.reserve()
    assert await database.state.begin_start(
        retry,
        namespace_uuid=uid() if change == "namespace" else namespace,
        retention_seconds=RETENTION - 1 if change == "retention" else RETENTION,
    ) == (change is None)
    current = await database.read(TemporalRunRecord, graph.run)
    assert current.first_start_at == original.first_start_at
    assert current.start_proof_deadline == original.start_proof_deadline
    assert current.namespace_uuid == namespace
    assert current.start_phase == (StartPhase.BLOCKED if change else StartPhase.POSSIBLY_SENT)


async def test_chain_requires_server_proof_and_never_changes(database):
    local = await database.create_graph(route=None)
    graph = await database.create_graph()
    chain, continuation = uid(), uid()
    auth = ActivityAuthority(ROUTE, ROUTE.namespace, ROUTE.task_queue, workflow_id_for(graph.run),
                             chain, uid())
    async with database.locked(local) as (_, _, row, now):
        assert not authorize_activity(row, auth, chain, now=now)
    async with database.locked(graph) as (_, _, row, now):
        assert not authorize_activity(
            row, replace(auth, verified_first_execution_uuid=chain), chain, now=now
        )
    _, namespace = await database.start_proof()
    async with database.locked(graph) as (_, _, row, now):
        assert not authorize_activity(row, auth, chain, verified_namespace_uuid=namespace, now=now)
        wrong_route = replace(auth, route=OTHER_QUEUE, task_queue=OTHER_QUEUE.task_queue,
                              verified_first_execution_uuid=chain)
        assert not authorize_activity(row, wrong_route, chain, now=now)
        continued = replace(auth, execution_run_uuid=continuation,
                            verified_first_execution_uuid=chain)
        assert not authorize_activity(row, continued, chain, now=now)
    assert not await database.state.attest_activity_chain(continued, chain, uid())
    assert await database.state.attest_activity_chain(continued, chain, namespace)
    async with database.locked(graph) as (_, _, row, now):
        assert not authorize_activity(row, continued, continuation, now=now)
        contradiction = replace(continued, verified_first_execution_uuid=continuation)
        assert not authorize_activity(row, contradiction, chain, now=now)
        assert authorize_activity(row, auth, chain)
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.first_chain_uuid == chain
    assert observed.route_fingerprint == ROUTE.fingerprint


async def test_old_wake_ack_leaves_new_terminal_intent_and_drain_requires_close(database):
    graph = await database.create_graph()
    reserved, namespace = await database.start_proof()
    chain = uid()
    assert await database.state.observe_coordinator(
        reserved, namespace_uuid=namespace, state=CoordinatorState.OPEN, first_chain_uuid=chain
    )
    async with database.locked(graph) as (_, _, row, now):
        assert request_wake(row, now) == 1
        row.reconcile_due_at = now - timedelta(seconds=5)
    assert await database.state.finish_relay(reserved)
    original_reconcile_due = (await database.read(TemporalRunRecord, graph.run)).reconcile_due_at
    first_wake = await database.reserve()
    assert first_wake.generation == 1
    await database.cancel(graph)
    with pytest.raises(ValueError, match="Invalid durable integer"):
        await database.state.finish_relay(first_wake, delivered_generation=2)
    assert await database.state.finish_relay(first_wake, delivered_generation=1)
    assert (
        await database.read(TemporalRunRecord, graph.run)
    ).reconcile_due_at == original_reconcile_due
    assert not await database.state.finish_relay(first_wake, delivered_generation=1)
    next_wake = await database.reserve()
    assert next_wake.generation == 2 and next_wake.delivered_generation == 1
    assert not await database.state.drain(next_wake)
    async with database.locked(graph) as (_, _, row, _):
        assert observe_generation(row) == 2
    assert await database.state.finish_relay(next_wake, delivered_generation=2)
    sweep = await database.reserve(RelayQueue.RECONCILE)
    assert await database.state.observe_coordinator(
        sweep, namespace_uuid=namespace, state=CoordinatorState.CLOSED, first_chain_uuid=chain
    )
    assert await database.state.drain(sweep)
    settled = await database.read(TemporalRunRecord, graph.run)
    assert settled.start_phase == StartPhase.DRAINED
    assert settled.dispatch_due_at is settled.reconcile_due_at is None
    assert settled.delivered_generation == settled.observed_generation == 2


async def test_unsent_terminal_needs_untouched_no_cleanup_proof(database):
    graph = await database.create_graph()
    await database.cancel(graph)
    reserved = await database.reserve()
    async with database.locked(graph) as (_, _, row, _):
        row.cleanup_phase = CleanupPhase.PENDING
    assert not await database.state.drain(reserved)
    async with database.locked(graph) as (_, _, row, _):
        row.cleanup_phase = CleanupPhase.NONE
    assert await database.state.drain(reserved)
    assert (await database.read(TemporalRunRecord, graph.run)).first_start_at is None


@pytest.mark.parametrize("previous_start, cleanup", [(False, True), (True, True), (True, False)])
async def test_terminal_cleanup_start_requires_provably_initial_send(
    database, previous_start, cleanup
):
    graph = await database.create_graph()
    namespace = uid()
    reservation = await database.reserve()
    if previous_start:
        assert await database.state.begin_start(
            reservation, namespace_uuid=namespace, retention_seconds=RETENTION
        )
        assert await database.state.finish_relay(reservation)
        reservation = await database.reserve()
    await database.cancel(graph)
    if cleanup:
        async with database.locked(graph) as (_, _, row, _):
            row.cleanup_phase = CleanupPhase.PENDING
    assert await database.state.begin_start(
        reservation, namespace_uuid=namespace, retention_seconds=RETENTION
    ) == (not previous_start)
    observed = await database.read(TemporalRunRecord, graph.run)
    if previous_start:
        assert observed.start_phase == StartPhase.BLOCKED
        assert observed.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
        assert observed.reconcile_due_at is not None
    else:
        assert observed.start_phase == StartPhase.POSSIBLY_SENT


async def test_relay_retry_counter_saturates_without_trace_growth(database):
    graph = await database.create_graph()
    async with database.locked(graph) as (_, _, row, now):
        row.relay_retries = MAX_RELAY_RETRIES
        row.dispatch_due_at = now
    reservation = await database.reserve()
    assert await database.state.finish_relay(reservation, error=DiagnosticCode.LOOKUP_UNAVAILABLE)
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.relay_retries == MAX_RELAY_RETRIES
    assert observed.start_phase == StartPhase.PENDING
    assert observed.first_start_at is None
    assert observed.dispatch_due_at > observed.diagnostic_at
    async with database.reader() as session:
        assert await session.scalar(select(func.count()).select_from(TraceEventRecord)) == 0


async def test_blocked_wake_stays_in_read_only_backoff(database):
    graph = await database.create_graph()
    reservation, _ = await database.start_proof()
    assert not await database.state.begin_start(
        reservation, namespace_uuid=uid(), retention_seconds=RETENTION
    )
    assert await database.state.finish_relay(reservation)
    async with database.locked(graph) as (_, _, row, now):
        assert request_wake(row, now) == 1
    lookup = await database.reserve(RelayQueue.RECONCILE)
    assert await database.state.finish_relay(lookup, error=DiagnosticCode.LOOKUP_UNAVAILABLE)
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.desired_generation == 1 and observed.delivered_generation == 0
    assert observed.dispatch_due_at is None
    assert observed.reconcile_due_at > observed.diagnostic_at
    for queue in RelayQueue:
        assert not await database.state.reserve_relay(ROUTE, queue, limit=1, lease_seconds=30)


async def test_competing_claims_renewal_pinned_cap_and_stale_epoch(database):
    graph = await database.create_graph()
    competing = await asyncio.gather(*(database.claim(graph, cap=2) for _ in range(4)))
    claims = [claim for claim in competing if claim is not None]
    assert len(claims) == 1
    first = claims[0]
    assert not await database.state.renew_task(
        first, lease_seconds=45, admission_open=lambda: False
    )
    assert await database.state.renew_task(first, lease_seconds=45, admission_open=allow)
    observed = await database.read(TemporalTaskAttemptRecord, graph.item)
    assert observed.owner == first.owner and observed.claim_epoch == first.epoch
    assert observed.attempt_cap == 2 and observed.outer_attempt == 0
    assert await database.state.begin_outer(first, admission_open=allow) == 1

    await database.expire_task(graph, requeue=True)
    assert not await database.state.renew_task(first, lease_seconds=45, admission_open=allow)
    assert await database.claim(graph, revision=2) is None
    next_claim = await database.claim(graph, cap=1)
    assert next_claim.epoch == first.epoch + 1 and next_claim.attempt_cap == 2
    assert await database.state.begin_outer(first, admission_open=allow) is None
    assert await database.state.begin_outer(next_claim, admission_open=allow) == 1
    assert not await database.state.admit_task_effect(
        first, 1, 1, EffectKind.PROVIDER, admission_open=allow
    )


async def test_outer_cap_is_independent_of_conversation_markers(database):
    graph = await database.create_graph()
    claim = await database.claim(graph, cap=1)
    assert await database.state.begin_outer(claim, admission_open=allow) == 1
    kinds = (EffectKind.PROVIDER, EffectKind.TOOL, EffectKind.PROVIDER,
             EffectKind.COMMAND, EffectKind.PROVIDER)
    for inner, kind in enumerate(kinds, 1):
        effect = await database.state.admit_task_effect(
            claim, 1, inner, kind, admission_open=allow
        )
        assert effect is not None
        observed = await database.read(TemporalTaskAttemptRecord, graph.item)
        assert (observed.outer_attempt, observed.inner_step, observed.attempt_cap) == (1, inner, 1)
        assert observed.effect_kind == kind and observed.effect_phase == EffectPhase.ADMITTED
        assert not await database.state.admit_task_effect(
            claim, 1, inner, kind, admission_open=allow
        )
        async with database.locked(graph) as (session, run, row, _):
            rows = await lock_task(session, run, row, graph.item)
            assert record_task_effect(rows, effect)
            assert not record_task_effect(rows, effect)
        observed = await database.read(TemporalTaskAttemptRecord, graph.item)
        assert observed.effect_phase == EffectPhase.RECORDED and observed.uncheckpointed_work
    async with database.locked(graph) as (session, run, row, now):
        rows = await lock_task(session, run, row, graph.item)
        assert not record_known_failure(rows, claim, 1, now)
        assert settle_task(rows, claim, now)
        rows.task.status = "succeeded"
        rows.item.status = "completed"
    observed = await database.read(TemporalTaskAttemptRecord, graph.item)
    assert observed.effect_phase == EffectPhase.SETTLED and not observed.uncheckpointed_work
    async with database.locked(graph) as (session, run, row, now):
        rows = await lock_task(session, run, row, graph.item)
        assert classify_task(rows, now) == WorkState.PUBLISHED


async def test_known_failure_persists_next_unspent_ordinal(database):
    graph = await database.create_graph()
    claim = await database.claim(graph, cap=2)
    assert await database.state.begin_outer(claim, admission_open=allow) == 1
    marker = await database.state.admit_task_effect(
        claim, 1, 1, EffectKind.PROVIDER, admission_open=allow
    )
    async with database.locked(graph) as (session, run, row, now):
        rows = await lock_task(session, run, row, graph.item)
        assert not record_known_failure(rows, claim, 1, now)
        assert record_task_effect(rows, marker)
        assert record_known_failure(rows, claim, 1, now)
    await database.expire_task(graph, requeue=True)
    next_claim = await database.claim(graph)
    assert await database.state.begin_outer(next_claim, admission_open=allow) == 2
    async with database.locked(graph) as (session, run, row, now):
        rows = await lock_task(session, run, row, graph.item)
        assert record_known_failure(rows, next_claim, 2, now)
    assert await database.state.begin_outer(next_claim, admission_open=allow) is None
    await database.expire_task(graph, requeue=True)
    assert await database.claim(graph, cap=2) is None
    async with database.locked(graph) as (session, run, row, now):
        assert classify_task(
            await lock_task(session, run, row, graph.item), now
        ) == WorkState.EXHAUSTED


def faulty_state(database, fault):
    opened_sessions = []

    class CommitFaultSession(AsyncSession):
        async def commit(self):
            if self is opened_sessions[0]:
                if fault == "after":
                    await super().commit()
                else:
                    await self.flush()
                raise RuntimeError("synthetic acknowledgement failure")
            await super().commit()

    factory = async_sessionmaker(
        database.factory.kw["bind"], class_=CommitFaultSession, expire_on_commit=False,
    )

    def make_session():
        session = factory()
        opened_sessions.append(session)
        return session

    return DurableState(make_session), opened_sessions


@pytest.mark.parametrize("fault", ["before", "after"])
async def test_start_marker_commit_ack_failure_never_authorizes_start(database, fault):
    graph = await database.create_graph()
    reservation = await database.reserve()
    state, opened = faulty_state(database, fault)
    sent = []
    with pytest.raises(RuntimeError, match="synthetic acknowledgement failure"):
        if await state.begin_start(
            reservation, namespace_uuid=uid(), retention_seconds=RETENTION
        ):
            sent.append(reservation.workflow_id)
    observed = await database.read(TemporalRunRecord, graph.run)
    assert not sent and len(opened) == 1
    if fault == "after":
        assert observed.start_phase == StartPhase.POSSIBLY_SENT
        assert observed.start_proof_deadline - observed.first_start_at == timedelta(minutes=5)
    else:
        assert observed.start_phase == StartPhase.PENDING
        assert observed.first_start_at is observed.start_proof_deadline is None


@pytest.mark.parametrize("producer", ["begin_start", "observe_coordinator"])
async def test_rolled_back_relay_block_leaves_no_trace(database, producer):
    graph = await database.create_graph()
    reservation, namespace = await database.start_proof()
    state, opened = faulty_state(database, "before")
    other_namespace = uid()
    with pytest.raises(RuntimeError, match="synthetic acknowledgement failure"):
        if producer == "begin_start":
            await state.begin_start(
                reservation, namespace_uuid=other_namespace, retention_seconds=RETENTION
            )
        else:
            await state.observe_coordinator(
                reservation, namespace_uuid=other_namespace, state=CoordinatorState.MISSING
            )
    observed = await database.read(TemporalRunRecord, graph.run)
    assert len(opened) == 1
    assert observed.start_phase == StartPhase.POSSIBLY_SENT
    assert observed.namespace_uuid == namespace
    assert observed.relay_token == reservation.token
    assert observed.diagnostic_code is None
    assert await _relay_block_events(database, graph.run) == []


@pytest.mark.parametrize("fault", ["before", "after"])
async def test_task_marker_commit_ambiguity_uses_independent_proof(database, fault):
    graph = await database.create_graph()
    claim = await database.claim(graph)
    assert await database.state.begin_outer(claim, admission_open=allow) == 1
    state, opened = faulty_state(database, fault)
    effect = await state.admit_task_effect(claim, 1, 1, EffectKind.PROVIDER, admission_open=allow)
    assert len(opened) == 2 and opened[0] is not opened[1]
    observed = await database.read(TemporalTaskAttemptRecord, graph.item)
    if fault == "after":
        assert effect is not None
        assert observed.effect_phase == EffectPhase.ADMITTED and observed.inner_step == 1
    else:
        assert effect is None
        assert observed.effect_phase == EffectPhase.PRISTINE and observed.inner_step == 0


async def test_authorization_denial_keeps_pristine_marker(database):
    graph = await database.create_graph()
    claim = await database.claim(graph)
    assert await database.state.begin_outer(claim, admission_open=allow) == 1

    async def denied(session, rows):
        assert await session.get(RunRecord, graph.run) is rows.run
        return False

    assert not await database.state.admit_task_effect(
        claim, 1, 1, EffectKind.PROVIDER, admission_open=allow, authorize=denied
    )
    observed = await database.read(TemporalTaskAttemptRecord, graph.item)
    assert observed.effect_phase == EffectPhase.PRISTINE
    assert observed.inner_step == 0


async def test_cancel_retains_owner_and_late_receipt_cannot_resume(database):
    graph = await database.create_graph()
    claim = await database.claim(graph, cap=2)
    assert await database.state.begin_outer(claim, admission_open=allow) == 1
    effect = await database.state.admit_task_effect(
        claim, 1, 1, EffectKind.COMMAND, admission_open=allow
    )
    await database.cancel(graph)

    async with database.locked(graph) as (session, run, row, now):
        rows = await lock_task(session, run, row, graph.item)
        assert classify_task(rows, now) == WorkState.LIVE
        assert await live_owner_exists(session, row, now)
        assert not mark_task_uncertain(session, rows, now)
        assert not task_can_continue(rows, claim, now)
        assert not settle_task(rows, claim, now)
    assert not await database.state.renew_task(claim, lease_seconds=90, admission_open=allow)

    await database.expire_task(graph)
    async with database.locked(graph) as (session, run, row, now):
        rows = await lock_task(session, run, row, graph.item)
        assert classify_task(rows, now) == WorkState.UNCERTAIN
        assert not await live_owner_exists(session, row, now)
        assert mark_task_uncertain(session, rows, now)
        assert not mark_task_uncertain(session, rows, now)
        assert not record_task_effect(rows, replace(effect, inner=2))
        assert record_task_effect(rows, effect)
        assert not record_task_effect(rows, effect)
        assert not settle_task(rows, claim, now)
    run = await database.read(RunRecord, graph.run)
    row = await database.read(TemporalRunRecord, graph.run)
    attempt = await database.read(TemporalTaskAttemptRecord, graph.item)
    assert run.status == "cancelled" and run.error is None
    assert row.uncertainty_code == DiagnosticCode.COMMAND_OUTCOME_UNKNOWN
    assert attempt.owner == claim.owner and attempt.claim_epoch == claim.epoch
    assert attempt.effect_phase == EffectPhase.RECORDED and attempt.uncheckpointed_work
    async with database.reader() as session:
        assert await session.scalar(select(func.count()).select_from(TraceEventRecord)) == 1


async def test_expired_intermediate_receipt_fails_without_new_claim(database):
    graph = await database.create_graph()
    claim = await database.claim(graph)
    await database.state.begin_outer(claim, admission_open=allow)
    effect = await database.state.admit_task_effect(
        claim, 1, 1, EffectKind.TOOL, admission_open=allow
    )
    async with database.locked(graph) as (session, run, row, _):
        assert record_task_effect(await lock_task(session, run, row, graph.item), effect)
    await database.expire_task(graph, requeue=True)
    assert await database.claim(graph) is None
    async with database.locked(graph) as (session, run, row, now):
        rows = await lock_task(session, run, row, graph.item)
        assert classify_task(rows, now) == WorkState.UNCERTAIN
        assert mark_task_uncertain(session, rows, now)
    observed = await database.read(RunRecord, graph.run)
    assert observed.status == "failed"
    assert observed.error == DiagnosticCode.CONVERSATION_OUTCOME_UNKNOWN
    attempt = await database.read(TemporalTaskAttemptRecord, graph.item)
    assert attempt.effect_phase == EffectPhase.RECORDED and attempt.uncheckpointed_work


async def test_reinspecting_abandoned_conversation_does_not_reopen_receipt(database):
    graph = await database.create_graph()
    claim = await database.claim(graph)
    assert await database.state.begin_outer(claim, admission_open=allow) == 1
    effect = await database.state.admit_task_effect(
        claim, 1, 1, EffectKind.PROVIDER, admission_open=allow
    )
    await database.expire_task(graph)
    async with database.locked(graph) as (session, run, row, now):
        rows = await lock_task(session, run, row, graph.item)
        assert mark_task_uncertain(session, rows, now)
        assert rows.attempt.effect_phase == EffectPhase.UNCERTAIN

    accepted = []
    for reconcile_first in (False, True):
        async with database.locked(graph) as (session, run, row, now):
            rows = await lock_task(session, run, row, graph.item)
            if reconcile_first:
                assert classify_task(rows, now) == WorkState.UNCERTAIN
                mark_task_uncertain(session, rows, now)
            new_receipt = record_task_effect(rows, effect)
            accepted.append(new_receipt)
            if new_receipt:
                session.add(UsageRecord(
                    run_id=run.id, task_id=graph.task, model="synthetic", profile="fast",
                    total_tokens=1, source="synthetic",
                ))

    async with database.reader() as session:
        assert await session.scalar(select(func.count()).select_from(UsageRecord)) == 1
        assert await session.scalar(select(func.count()).select_from(TraceEventRecord)) == 1
    assert accepted == [True, False]
    attempt = await database.read(TemporalTaskAttemptRecord, graph.item)
    assert attempt.effect_phase == EffectPhase.RECORDED and attempt.uncheckpointed_work
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.uncertainty_code == DiagnosticCode.PROVIDER_OUTCOME_UNKNOWN


@pytest.mark.parametrize("fault", ["before", "after"])
async def test_snapshot_marker_and_exact_late_receipt(database, fault):
    graph = await database.create_graph()
    target = FinalizerTarget(TargetKind.SNAPSHOT, uid(), 1)
    async with database.locked(graph) as (session, run, row, now):
        assert prepare_finalizer(row, target)
        assert prepare_finalizer(row, target)
        assert not prepare_finalizer(row, replace(target, target_uuid=uid()))
        claim = await claim_finalizer(
            session, run, row, target, owner=uid(), now=now, lease_seconds=30, admission_open=allow,
        )
    state, opened = faulty_state(database, fault)
    assert await state.admit_finalizer(claim, admission_open=allow) == (fault == "after")
    assert len(opened) == 2 and opened[0] is not opened[1]
    observed = await database.read(TemporalRunRecord, graph.run)
    if fault == "before":
        assert observed.finalizer_phase == FinalizerPhase.PREPARED
        return
    assert observed.finalizer_phase == FinalizerPhase.ADMITTED
    await database.cancel(graph)
    assert not await database.state.renew_finalizer(claim, lease_seconds=60, admission_open=allow)
    async with database.locked(graph) as (session, run, row, now):
        assert classify_finalizer(row, target, now) == WorkState.LIVE
        assert not mark_finalizer_uncertain(session, run, row, target, now)
        assert await live_owner_exists(session, row, now)
        assert not await record_finalizer_receipt(session, run, row, claim, uid(), now)
        assert not await record_finalizer_receipt(session, run, row, claim, target.target_uuid, now)
        receipt = VersionRecord(
            id=target.target_uuid, run_id=run.id, cycle=2, status="saved", message="synthetic",
        )
        session.add(receipt)
        assert not await record_finalizer_receipt(
            session, run, row, claim, target.target_uuid, now
        )
        receipt.cycle = 1
        assert not await record_finalizer_receipt(
            session, run, row, claim, target.target_uuid, now
        )
        receipt.status = "created"
        assert not await record_finalizer_receipt(
            session, run, row, replace(claim, epoch=claim.epoch + 1), target.target_uuid, now
        )
        assert await record_finalizer_receipt(session, run, row, claim, target.target_uuid, now)
        assert not await record_finalizer_receipt(session, run, row, claim, target.target_uuid, now)
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.finalizer_phase == FinalizerPhase.SETTLED
    assert observed.cleanup_phase == CleanupPhase.BLOCKED
    assert (await database.read(RunRecord, graph.run)).status == "cancelled"
    async with database.locked(graph) as (session, _, row, now):
        assert classify_finalizer(row, target, now) == WorkState.PUBLISHED
        assert (await finalizer_receipt(session, row, target)).id == target.target_uuid
        assert not consume_finalizer(row, replace(target, revision=2), target.target_uuid)
        assert consume_finalizer(row, target, target.target_uuid)
        assert prepare_finalizer(row, replace(target, target_uuid=uid()))
    assert not await database.state.admit_finalizer(claim, admission_open=allow)
    assert (await database.read(TemporalRunRecord, graph.run)).finalizer_epoch == claim.epoch


async def test_rollback_requires_exact_receipt_and_blocks_after_uncertainty(database):
    graph = await database.create_graph()
    await database.cancel(graph)
    target = FinalizerTarget(TargetKind.ROLLBACK, uid(), 1)
    wrong = replace(target, target_uuid=uid())
    async with database.locked(graph) as (session, run, row, now):
        for candidate in (target, wrong):
            session.add(ToolCallRecord(
                id=candidate.target_uuid, run_id=run.id, task_id=graph.task, tool_name="synthetic",
                status="succeeded", result_excerpt="", result_hash="0" * 64, side_effect=True,
                rollback_status="pending",
            ))
        row.cleanup_phase = CleanupPhase.PENDING
        assert prepare_finalizer(row, target)
        claim = await claim_finalizer(
            session, run, row, target, owner=uid(), now=now, lease_seconds=30, admission_open=allow,
        )
    assert await database.state.admit_finalizer(claim, admission_open=allow)
    async with database.locked(graph) as (session, run, row, now):
        assert not await record_finalizer_receipt(
            session, run, row, claim, wrong.target_uuid, now
        )
        assert not await record_finalizer_receipt(
            session, run, row, claim, target.target_uuid, now
        )
        receipt = await session.get(ToolCallRecord, target.target_uuid)
        receipt.rollback_status = "not_a_known_outcome"
        assert not await record_finalizer_receipt(
            session, run, row, claim, target.target_uuid, now
        )
        receipt.rollback_status = "pending"
        row.finalizer_expires_at = now - timedelta(seconds=1)
        assert mark_finalizer_uncertain(session, run, row, target, now)
        assert not mark_finalizer_uncertain(session, run, row, target, now, claim=claim)
        assert not prepare_finalizer(row, wrong)
        receipt.rollback_status = "succeeded"
        assert await record_finalizer_receipt(session, run, row, claim, target.target_uuid, now)
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.finalizer_phase == FinalizerPhase.SETTLED
    assert observed.uncertainty_code == DiagnosticCode.ROLLBACK_OUTCOME_UNKNOWN
    assert observed.cleanup_phase == CleanupPhase.UNCERTAIN
    assert (await database.read(ToolCallRecord, wrong.target_uuid)).rollback_status == "pending"
    assert (await database.read(RunRecord, graph.run)).status == "cancelled"


@pytest.mark.parametrize("invalid", ["missing", "foreign", "settled", "read_only", "failed"])
async def test_rollback_admission_requires_pending_successful_write_receipt(database, invalid):
    graph = await database.create_graph()
    other = await database.create_graph()
    await database.cancel(graph)
    target = FinalizerTarget(TargetKind.ROLLBACK, uid(), 1)
    async with database.locked(graph) as (session, run, row, now):
        if invalid != "missing":
            source = other if invalid == "foreign" else graph
            session.add(ToolCallRecord(
                id=target.target_uuid, run_id=source.run, task_id=source.task,
                tool_name="synthetic", status="failed" if invalid == "failed" else "succeeded",
                result_excerpt="", result_hash="0" * 64, side_effect=invalid != "read_only",
                rollback_status="succeeded" if invalid == "settled" else "pending",
            ))
        row.cleanup_phase = CleanupPhase.PENDING
        assert prepare_finalizer(row, target)
        claim = await claim_finalizer(
            session, run, row, target, owner=uid(), now=now, lease_seconds=30, admission_open=allow,
        )
    assert not await database.state.admit_finalizer(claim, admission_open=allow)
    observed = await database.read(TemporalRunRecord, graph.run)
    assert observed.finalizer_phase == FinalizerPhase.PREPARED
