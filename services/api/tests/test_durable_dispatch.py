import asyncio
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from temporalio.service import RPCError, RPCStatusCode

from services.api.app import runtime
from services.api.app.durable_state import RelayQueue, observe_generation, request_wake, sql_now
from services.api.app.models import (
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    TemporalTaskAttemptRecord,
    TraceEventRecord,
)
from services.api.app.providers import MockProvider
from services.api.tests.test_durable_state import OTHER_QUEUE, ROUTE, uid
from services.api.tests.test_durable_state import database as database
from services.worker.dispatch import TemporalRelay
from services.worker.durable_contracts import (
    CleanupPhase,
    CoordinatorState,
    DiagnosticCode,
    EffectKind,
    EffectPhase,
    FinalizerPhase,
    StartPhase,
    TargetKind,
)
from services.worker.temporal_transport import NamespaceDescription, WorkflowDescription


class FakeTransport:
    route = ROUTE

    def __init__(self):
        self.namespace = uid()
        self.retention = 86_400
        self.executions = {}
        self.calls = []
        self.delay = 0
        self.active = 0
        self.peak = 0
        self.lookup_error = False
        self.namespace_error = False
        self.start_hook = None
        self.wake_hook = None

    async def _call(self, *call):
        self.calls.append(call)
        self.active += 1
        self.peak = max(self.peak, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
        finally:
            self.active -= 1

    async def describe_workflow(self, run_uuid, *, execution_run_uuid=None):
        await self._call("describe", run_uuid, execution_run_uuid)
        if self.lookup_error:
            raise TimeoutError("synthetic private lookup error")
        description = self.executions.get(run_uuid)
        if execution_run_uuid is not None and description is not None:
            assert description.execution_run_uuid == execution_run_uuid
        return description

    async def describe_namespace(self):
        await self._call("namespace",)
        if self.namespace_error:
            raise TimeoutError("synthetic private namespace error")
        return NamespaceDescription(self.namespace, self.retention)

    async def start(self, run_uuid):
        await self._call("start", run_uuid)
        assert run_uuid not in self.executions
        first = str(uuid4())
        self.executions[run_uuid] = WorkflowDescription(first, first, CoordinatorState.OPEN)
        if self.start_hook is not None:
            await self.start_hook(run_uuid)

    async def signal(self, run_uuid, generation):
        await self._call("signal", run_uuid, generation)
        assert self.executions[run_uuid].state is CoordinatorState.OPEN
        if self.wake_hook is not None:
            await self.wake_hook(run_uuid, generation)

    def close_workflow(self, run_uuid):
        description = self.executions[run_uuid]
        self.executions[run_uuid] = WorkflowDescription(
            description.execution_run_uuid, description.first_execution_uuid,
            CoordinatorState.CLOSED,
        )


async def tick(relay):
    count = await relay.poll_once()
    await relay.drain()
    return count


async def due(database, graph, *, dispatch=True, reconcile=True, expire=False):
    async with database.locked(graph) as (_, _, row, now):
        if dispatch and row.dispatch_due_at is not None:
            row.dispatch_due_at = now - timedelta(seconds=1)
        if reconcile and row.reconcile_due_at is not None:
            row.reconcile_due_at = now - timedelta(seconds=1)
        if expire and row.relay_expires_at is not None:
            row.relay_expires_at = now - timedelta(seconds=1)


async def expire_proof(database, graph):
    async with database.locked(graph) as (_, _, row, now):
        row.first_start_at = now - timedelta(seconds=301)
        row.start_proof_deadline = row.first_start_at + timedelta(seconds=300)


async def relay_block_events(database, run_id):
    async with database.reader() as session:
        return list(await session.scalars(select(TraceEventRecord).where(
            TraceEventRecord.run_id == run_id,
            TraceEventRecord.kind == "durable_execution_blocked",
            TraceEventRecord.metadata_json["source"].as_string() == "relay",
        )))


async def test_expired_unlatched_proof_records_one_full_and_summary_event(database, monkeypatch):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)

    async def lose_start_reply(run_id):
        transport.executions.pop(run_id)
        raise TimeoutError("synthetic private startup error")

    transport.start_hook = lose_start_reply
    assert await tick(relay) == 1
    assert await relay_block_events(database, graph.run) == []
    await expire_proof(database, graph)
    await due(database, graph)
    assert await tick(relay) == 1
    blocked = await database.read(TemporalRunRecord, graph.run)
    assert blocked.start_phase == StartPhase.BLOCKED and blocked.first_chain_uuid is None
    assert blocked.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
    event, = await relay_block_events(database, graph.run)
    assert event.created_at == blocked.diagnostic_at

    replacement = TemporalRelay(database.state, transport, concurrency=1)
    trace_writes = []

    def observe_trace_writes(connection, cursor, statement, parameters, context, executemany):
        if statement.upper().startswith(("INSERT", "UPDATE", "DELETE")):
            if "trace_events" in statement:
                trace_writes.append(statement)

    engine = database.factory.kw["bind"].sync_engine
    sqlalchemy_event.listen(engine, "before_cursor_execute", observe_trace_writes)
    try:
        for instance in (relay, replacement, replacement):
            await due(database, graph)
            assert await tick(instance) == 1
    finally:
        sqlalchemy_event.remove(engine, "before_cursor_execute", observe_trace_writes)
    assert trace_writes == []
    assert transport.calls.count(("start", graph.run)) == 1
    assert all(call[0] != "signal" for call in transport.calls)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.BLOCKED and row.relay_token is None
    assert row.desired_generation == row.delivered_generation == row.observed_generation == 0
    assert row.first_start_at == blocked.first_start_at
    assert row.start_proof_deadline == blocked.start_proof_deadline

    monkeypatch.setattr(runtime, "SessionLocal", database.reader)
    service = runtime.RunService(MockProvider(), False)
    try:
        full = await service.trace(graph.run)
        summary = await service.trace_summary(graph.run)
    finally:
        await service.aclose()
    full_event, = [event for event in full.events if event.kind == "durable_execution_blocked"]
    summary_event, = [
        event for event in summary.events if event.kind == "durable_execution_blocked"
    ]
    assert summary_event.id == event.id
    assert full_event.timestamp == summary_event.timestamp == event.created_at
    assert full_event.message == summary_event.message == "Durable workflow dispatch is blocked."
    assert full_event.task_id is None and summary_event.task_id is None
    assert full_event.metadata == {"code": "start_outcome_unproven", "source": "relay"}


async def test_block_audit_recovers_after_commit_ack_loss(database, monkeypatch):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)

    async def lose_start_reply(run_id):
        transport.executions.pop(run_id)
        raise TimeoutError

    transport.start_hook = lose_start_reply
    assert await tick(relay) == 1
    assert await relay_block_events(database, graph.run) == []
    await expire_proof(database, graph)
    await due(database, graph)
    async with database.factory.begin() as session:
        unrelated = TraceEventRecord(
            run_id=graph.run,
            kind="durable_execution_blocked",
            message="Restore the recorded workspace under the configured worker roots.",
            metadata_json={"code": "workspace_unavailable", "unavailable_since": 1},
        )
        session.add(unrelated)
    original_commit = AsyncSession.commit
    ack_lost = False

    async def lose_commit_ack(session):
        nonlocal ack_lost
        block = any(
            isinstance(row, TemporalRunRecord) and row.start_phase == StartPhase.BLOCKED
            for row in session.dirty
        )
        audit = [row for row in session.new if isinstance(row, TraceEventRecord)]
        await original_commit(session)
        if block and not ack_lost:
            event, = audit
            assert event.metadata_json == {"code": "start_outcome_unproven", "source": "relay"}
            ack_lost = True
            raise TimeoutError("synthetic commit acknowledgement loss")

    monkeypatch.setattr(AsyncSession, "commit", lose_commit_ack)
    assert await tick(relay) == 1
    assert ack_lost
    blocked = await database.read(TemporalRunRecord, graph.run)
    assert blocked.start_phase == StartPhase.BLOCKED
    assert blocked.relay_token is not None
    existing, = await relay_block_events(database, graph.run)

    await due(database, graph, expire=True)
    stale = await database.reserve(RelayQueue.RECONCILE)
    assert stale.start_phase is StartPhase.BLOCKED
    await due(database, graph, expire=True)
    active = await database.reserve(RelayQueue.RECONCILE)
    assert active.token != stale.token
    transport.calls.clear()
    await relay._deliver(stale)
    assert transport.calls == []
    assert (await database.read(TemporalRunRecord, graph.run)).relay_token == active.token
    assert [event.id for event in await relay_block_events(database, graph.run)] == [existing.id]

    replacement = TemporalRelay(database.state, transport, concurrency=1)
    await asyncio.gather(relay._deliver(stale), replacement._deliver(active))
    assert transport.calls == [("describe", graph.run, None), ("namespace",)]
    event, = await relay_block_events(database, graph.run)
    assert event.created_at == blocked.diagnostic_at
    assert event.metadata_json == {"code": "start_outcome_unproven", "source": "relay"}
    assert event.id == existing.id
    workspace = await database.read(TraceEventRecord, unrelated.id)
    assert workspace.message == unrelated.message
    assert workspace.metadata_json == unrelated.metadata_json
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.relay_token is None and row.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
    assert row.start_proof_deadline == blocked.start_proof_deadline


async def test_reblock_after_proven_recovery_records_new_episode(database, monkeypatch):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    assert await tick(relay) == 1
    matching = transport.executions[graph.run]
    namespace = transport.namespace
    transport.namespace = uid()
    await due(database, graph, dispatch=False)
    assert await tick(relay) == 1
    first, = await relay_block_events(database, graph.run)
    assert first.metadata_json == {"code": "start_outcome_unproven", "source": "relay"}

    original_observe = database.state.observe_coordinator

    async def committed_recovery_without_ack(*args, **kwargs):
        assert await original_observe(*args, **kwargs)
        raise TimeoutError("synthetic recovery acknowledgement loss")

    transport.namespace = namespace
    await due(database, graph, dispatch=False)
    with monkeypatch.context() as patch:
        patch.setattr(database.state, "observe_coordinator", committed_recovery_without_ack)
        assert await tick(relay) == 1
    recovered = await database.read(TemporalRunRecord, graph.run)
    assert recovered.start_phase == StartPhase.ACKNOWLEDGED
    assert recovered.coordinator_state == CoordinatorState.OPEN
    assert recovered.first_chain_uuid == matching.first_execution_uuid
    existing, = await relay_block_events(database, graph.run)
    assert existing.id == first.id
    assert existing.metadata_json == {**first.metadata_json, "recovered": True}

    other = uid()
    transport.executions[graph.run] = WorkflowDescription(other, other, CoordinatorState.OPEN)
    await due(database, graph, dispatch=False, expire=True)
    replacement = TemporalRelay(database.state, transport, concurrency=1)
    assert await tick(replacement) == 1
    assert transport.calls.count(("start", graph.run)) == 1
    events = {event.id: event for event in await relay_block_events(database, graph.run)}
    original, = (event for event in events.values() if event.id == first.id)
    latest, = (event for event in events.values() if event.id != first.id)
    assert original.metadata_json == {**first.metadata_json, "recovered": True}
    assert latest.metadata_json == {"code": "chain_mismatch", "source": "relay"}
    blocked = await database.read(TemporalRunRecord, graph.run)
    assert blocked.start_phase == StartPhase.BLOCKED
    assert blocked.first_chain_uuid == matching.first_execution_uuid
    assert blocked.namespace_uuid == namespace
    await due(database, graph, dispatch=False)
    assert await tick(replacement) == 1
    repeated = await relay_block_events(database, graph.run)
    assert {event.id: event.metadata_json for event in repeated} == {
        key: event.metadata_json for key, event in events.items()
    }


async def test_lost_block_ack_preserves_full_and_summary_after_first_sdk_inspect(
    database, monkeypatch,
):
    from services.api.tests.test_durable_activities import Runtime, environment
    from services.worker.activities import DurableActivities
    from services.worker.durable_contracts import InspectRequest, InspectStatus

    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1, lease_seconds=30)

    async def lose_start_reply(run_id):
        raise TimeoutError("synthetic lost Start reply")

    transport.start_hook = lose_start_reply
    assert await tick(relay) == 1
    execution = transport.executions.pop(graph.run)
    await expire_proof(database, graph)
    await due(database, graph)

    committed, resume = asyncio.Event(), asyncio.Event()
    begin_start = database.state.begin_start

    async def hold_block_ack(*args, **kwargs):
        assert not await begin_start(*args, **kwargs)
        committed.set()
        await resume.wait()
        raise TimeoutError("synthetic lost block acknowledgement")

    monkeypatch.setattr(runtime, "SessionLocal", database.reader)
    service = runtime.RunService(MockProvider(), False)

    async def visible_events():
        full = await service.trace(graph.run)
        summary = await service.trace_summary(graph.run, limit=10)
        full_events = [event for event in full.events if event.kind == "durable_execution_blocked"]
        summary_events = {
            event.id: event for event in summary.events if event.kind == "durable_execution_blocked"
        }
        assert sorted((event.timestamp, event.message) for event in full_events) == sorted(
            (event.timestamp, event.message) for event in summary_events.values()
        )
        return full_events, summary_events

    try:
        assert await visible_events() == ([], {})
        with monkeypatch.context() as patch:
            patch.setattr(database.state, "begin_start", hold_block_ack)
            try:
                assert await relay.poll_once() == 1
                await asyncio.wait_for(committed.wait(), timeout=5)
                blocked = await database.read(TemporalRunRecord, graph.run)
                assert blocked.start_phase == StartPhase.BLOCKED
                assert blocked.first_chain_uuid is None and blocked.relay_token is not None
                (original,), summary = await visible_events()
                original_id, = summary
                assert original.timestamp == blocked.diagnostic_at
                assert original.metadata == {"code": "start_outcome_unproven", "source": "relay"}

                transport.executions[graph.run] = execution
                activities = DurableActivities(
                    Runtime(), database.state, transport, accepting=lambda: True,
                )
                env = environment(graph.run, execution.execution_run_uuid)
                request = InspectRequest(graph.run, execution.first_execution_uuid)
                assert (await env.run(activities.inspect, request)).status is InspectStatus.APPROVAL
                assert transport.calls[-2:] == [
                    ("describe", graph.run, execution.execution_run_uuid), ("namespace",),
                ]
                recovered = await database.read(TemporalRunRecord, graph.run)
                assert recovered.start_phase == StartPhase.ACKNOWLEDGED
                assert recovered.first_chain_uuid == execution.first_execution_uuid
                assert recovered.relay_token == blocked.relay_token
                (history,), recovered_summary = await visible_events()
                assert recovered_summary == summary
                assert history.timestamp == original.timestamp
                assert history.metadata == {**original.metadata, "recovered": True}
            finally:
                resume.set()
                await relay.drain()

        after_lost_ack = await database.read(TemporalRunRecord, graph.run)
        assert after_lost_ack.relay_token == blocked.relay_token
        await due(database, graph, expire=True)
        replacement = TemporalRelay(database.state, transport, concurrency=1)
        assert await tick(replacement) == 1
        assert await visible_events() == ([history], summary)

        wrong_chain = uid()
        transport.executions[graph.run] = WorkflowDescription(
            wrong_chain, wrong_chain, CoordinatorState.OPEN,
        )
        await due(database, graph)
        assert await tick(replacement) == 1
        final, final_summary = await visible_events()
        assert final_summary[original_id] == summary[original_id]
        later_id, = final_summary.keys() - summary.keys()
        assert history in final
        later, = (event for event in final if event != history)
        assert final_summary[later_id].timestamp == later.timestamp
        assert later.metadata == {"code": "chain_mismatch", "source": "relay"}
        await due(database, graph)
        assert await tick(replacement) == 1
        assert await visible_events() == (final, final_summary)
        assert transport.calls.count(("start", graph.run)) == 1
        assert all(call[0] != "signal" for call in transport.calls)
    finally:
        await service.aclose()


async def test_relay_reconciles_legacy_block_trace_before_positive_observation(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    assert await tick(relay) == 1
    async with database.locked(graph) as (_, _, row, now):
        row.start_phase = StartPhase.BLOCKED
        row.reconcile_due_at = now
        row.diagnostic_code = DiagnosticCode.START_OUTCOME_UNPROVEN
        row.diagnostic_at = now
    legacy = await database.read(TemporalRunRecord, graph.run)
    assert await relay_block_events(database, graph.run) == []

    assert await tick(relay) == 1
    event, = await relay_block_events(database, graph.run)
    assert event.created_at == legacy.diagnostic_at
    assert event.metadata_json == {
        "code": "start_outcome_unproven", "source": "relay", "recovered": True,
    }
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.ACKNOWLEDGED
    assert row.coordinator_state == CoordinatorState.OPEN
    assert transport.calls.count(("start", graph.run)) == 1


async def test_lost_start_and_wake_ack_adopt_committed_chain(database, monkeypatch):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)

    async def lost_start(run_uuid):
        row = await database.read(TemporalRunRecord, run_uuid)
        assert row.start_phase == StartPhase.POSSIBLY_SENT
        assert row.namespace_uuid == transport.namespace
        assert row.start_proof_deadline - row.first_start_at == timedelta(seconds=300)
        raise TimeoutError("lost physical Start reply")

    transport.start_hook = lost_start
    async with database.locked(graph) as (_, _, row, now):
        request_wake(row, now)
    assert await tick(relay) == 1
    before = await database.read(TemporalRunRecord, graph.run)
    assert before.diagnostic_code == DiagnosticCode.START_UNAVAILABLE
    assert before.first_chain_uuid is None
    assert before.delivered_generation == 0

    actual_finish = database.state.finish_relay

    async def lost_ack(reservation, **kwargs):
        if kwargs["delivered_generation"] == 1:
            raise OSError("lost SQL ACK before write")
        return await actual_finish(reservation, **kwargs)

    async def observe_wake(run_uuid, generation):
        assert (run_uuid, generation) == (graph.run, 1)
        async with database.locked(graph) as (_, _, row, _):
            assert observe_generation(row) == 1

    monkeypatch.setattr(database.state, "finish_relay", lost_ack)
    transport.wake_hook = observe_wake
    await due(database, graph)
    assert await tick(relay) == 1
    latched = await database.read(TemporalRunRecord, graph.run)
    assert latched.first_chain_uuid == transport.executions[graph.run].first_execution_uuid
    assert latched.start_proof_deadline == before.start_proof_deadline
    assert transport.calls.count(("start", graph.run)) == 1
    assert (
        latched.desired_generation, latched.delivered_generation, latched.observed_generation
    ) == (1, 0, 1)
    monkeypatch.setattr(database.state, "finish_relay", actual_finish)
    await due(database, graph, reconcile=False, expire=True)
    assert await tick(relay) == 1
    row = await database.read(TemporalRunRecord, graph.run)
    assert (row.desired_generation, row.delivered_generation, row.observed_generation) == (1, 1, 1)
    assert row.reconcile_due_at == latched.reconcile_due_at
    assert transport.calls.count(("signal", graph.run, 1)) == 2


async def test_terminal_pending_wakes_open_workflow_and_does_not_ack_newer_intent(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    await tick(relay)
    await database.cancel(graph)
    async with database.locked(graph) as (_, _, row, _):
        row.cleanup_phase = CleanupPhase.PENDING

    async def racing_wake(run_uuid, generation):
        assert (run_uuid, generation) == (graph.run, 1)
        async with database.locked(graph) as (_, _, row, now):
            request_wake(row, now)

    transport.wake_hook = racing_wake
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert (row.desired_generation, row.delivered_generation, row.observed_generation) == (2, 1, 0)
    assert row.start_phase == StartPhase.ACKNOWLEDGED
    assert row.dispatch_due_at is not None
    transport.wake_hook = None
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.delivered_generation == 2

    transport.close_workflow(graph.run)
    await due(database, graph)
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.ACKNOWLEDGED
    assert row.cleanup_phase == CleanupPhase.BLOCKED
    assert row.diagnostic_code == DiagnosticCode.COORDINATOR_CLOSED
    assert row.relay_retries == 0 and row.dispatch_due_at is None
    assert (await database.read(RunRecord, graph.run)).status == "cancelled"


async def test_recreated_namespace_blocks_wake_before_further_lookup(database, monkeypatch):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    await tick(relay)
    claim = await database.claim(graph)
    attempt_before = await database.read(TemporalTaskAttemptRecord, graph.item)
    namespace = transport.namespace
    original_describe = transport.describe_workflow
    async with database.locked(graph) as (_, _, row, now):
        request_wake(row, now)
        first_chain = row.first_chain_uuid
    transport.namespace = uid()

    async def check_block_then_timeout(run_uuid, *, execution_run_uuid=None):
        row = await database.read(TemporalRunRecord, run_uuid)
        assert row.start_phase == StartPhase.BLOCKED
        assert row.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
        assert row.dispatch_due_at is None and row.reconcile_due_at is not None
        event, = await relay_block_events(database, run_uuid)
        assert event.metadata_json == {"code": "start_outcome_unproven", "source": "relay"}
        transport.lookup_error = True
        return await original_describe(run_uuid, execution_run_uuid=execution_run_uuid)

    monkeypatch.setattr(transport, "describe_workflow", check_block_then_timeout)
    transport.calls.clear()
    assert await tick(relay) == 1
    assert transport.calls == [("namespace",), ("describe", graph.run, None)]
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.BLOCKED
    assert row.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
    assert row.first_chain_uuid == first_chain and row.namespace_uuid == namespace
    assert row.relay_token is None and row.relay_retries == 1
    assert row.dispatch_due_at is None and row.reconcile_due_at is not None
    assert (row.desired_generation, row.delivered_generation) == (1, 0)
    attempt = await database.read(TemporalTaskAttemptRecord, graph.item)
    assert (attempt.owner, attempt.claim_epoch) == (claim.owner, claim.epoch)
    assert attempt.owner_expires_at == attempt_before.owner_expires_at
    assert (await database.read(RunRecord, graph.run)).status == "running"

    monkeypatch.setattr(transport, "describe_workflow", original_describe)
    transport.namespace = namespace
    transport.lookup_error = False
    transport.calls.clear()
    await due(database, graph, dispatch=False)
    assert await tick(relay) == 1
    assert transport.calls == [("describe", graph.run, None), ("namespace",)]
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.ACKNOWLEDGED and row.first_chain_uuid == first_chain
    assert (row.desired_generation, row.delivered_generation) == (1, 0)
    event, = await relay_block_events(database, graph.run)
    assert event.metadata_json == {
        "code": "start_outcome_unproven", "source": "relay", "recovered": True,
    }


async def test_new_first_chain_blocks_before_namespace_timeout(database, monkeypatch):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    await tick(relay)
    async with database.locked(graph) as (_, _, row, now):
        request_wake(row, now)
        first_chain = row.first_chain_uuid
        row.reconcile_due_at = now
    unexpected = uid()
    transport.executions[graph.run] = WorkflowDescription(
        unexpected, unexpected, CoordinatorState.OPEN
    )
    original_namespace = transport.describe_namespace

    async def check_block_then_timeout():
        row = await database.read(TemporalRunRecord, graph.run)
        assert row.start_phase == StartPhase.BLOCKED
        assert row.diagnostic_code == DiagnosticCode.CHAIN_MISMATCH
        assert row.first_chain_uuid == first_chain
        assert row.dispatch_due_at is None and row.reconcile_due_at is not None
        event, = await relay_block_events(database, graph.run)
        assert event.metadata_json == {"code": "chain_mismatch", "source": "relay"}
        transport.namespace_error = True
        return await original_namespace()

    monkeypatch.setattr(transport, "describe_namespace", check_block_then_timeout)
    transport.calls.clear()
    assert await tick(relay) == 1
    assert transport.calls == [("describe", graph.run, None), ("namespace",)]
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.BLOCKED
    assert row.diagnostic_code == DiagnosticCode.CHAIN_MISMATCH
    assert row.first_chain_uuid == first_chain
    assert row.relay_token is None and row.relay_retries == 1
    assert row.dispatch_due_at is None and row.reconcile_due_at is not None
    assert (row.desired_generation, row.delivered_generation) == (1, 0)


async def test_terminal_untouched_drains_and_unsent_cleanup_can_start(database):
    plain = await database.create_graph()
    cleanup = await database.create_graph()
    outsider = await database.create_graph(route=OTHER_QUEUE)
    for graph in (plain, cleanup, outsider):
        await database.cancel(graph)
    async with database.locked(cleanup) as (_, _, row, _):
        row.cleanup_phase = CleanupPhase.PENDING
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=2)
    assert await tick(relay) == 2
    assert (await database.read(TemporalRunRecord, plain.run)).start_phase == StartPhase.DRAINED
    cleanup_row = await database.read(TemporalRunRecord, cleanup.run)
    assert cleanup_row.start_phase == StartPhase.ACKNOWLEDGED
    assert (await database.read(TemporalRunRecord, outsider.run)).start_phase == StartPhase.PENDING
    assert ("signal", cleanup.run, 1) in transport.calls
    assert ("start", plain.run) not in transport.calls
    assert ("start", outsider.run) not in transport.calls


async def test_expired_ambiguity_remains_observable_and_adopts_late_positive(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)

    async def start_closed_with_lost_reply(run_uuid):
        transport.close_workflow(run_uuid)
        raise TimeoutError

    transport.start_hook = start_closed_with_lost_reply
    await tick(relay)
    closed = transport.executions.pop(graph.run)
    await expire_proof(database, graph)
    transport.lookup_error = True
    await due(database, graph)
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.POSSIBLY_SENT
    assert row.reconcile_due_at is not None
    assert row.diagnostic_code == DiagnosticCode.LOOKUP_UNAVAILABLE
    transport.lookup_error = False
    await due(database, graph)
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.BLOCKED
    assert row.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
    assert row.dispatch_due_at is None and row.reconcile_due_at is not None

    transport.executions[graph.run] = closed
    await due(database, graph)
    await tick(relay)
    adopted = await database.read(TemporalRunRecord, graph.run)
    assert adopted.first_chain_uuid == closed.first_execution_uuid
    assert adopted.start_proof_deadline == row.start_proof_deadline
    assert transport.calls.count(("start", graph.run)) == 1
    assert (await database.read(RunRecord, graph.run)).status == "failed"


async def test_fresh_negative_can_retry_before_deadline_but_terminal_ambiguity_cannot(database):
    retry = await database.create_graph()
    terminal = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=2)

    async def lost_without_acceptance(run_uuid):
        transport.executions.pop(run_uuid)
        raise TimeoutError

    transport.start_hook = lost_without_acceptance
    await tick(relay)
    before = await database.read(TemporalRunRecord, retry.run)
    await database.cancel(terminal)
    async with database.locked(terminal) as (_, _, row, _):
        row.cleanup_phase = CleanupPhase.PENDING
    transport.start_hook = None
    await due(database, retry)
    await due(database, terminal)
    await tick(relay)
    resumed = await database.read(TemporalRunRecord, retry.run)
    blocked = await database.read(TemporalRunRecord, terminal.run)
    assert resumed.start_phase == StartPhase.ACKNOWLEDGED
    assert resumed.start_proof_deadline == before.start_proof_deadline
    assert blocked.start_phase == StartPhase.BLOCKED
    assert blocked.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
    assert transport.calls.count(("start", retry.run)) == 2
    assert transport.calls.count(("start", terminal.run)) == 1


async def test_recreated_namespace_between_preflight_and_start_cannot_latch(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    original = transport.namespace

    async def namespace_recreated(_):
        transport.namespace = uid()

    transport.start_hook = namespace_recreated
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.namespace_uuid == original
    assert row.start_phase == StartPhase.BLOCKED
    assert row.first_chain_uuid is None
    event, = await relay_block_events(database, graph.run)
    assert event.metadata_json == {"code": "start_outcome_unproven", "source": "relay"}
    await due(database, graph)
    await tick(relay)
    assert transport.calls.count(("start", graph.run)) == 1
    assert transport.calls[-1] == ("namespace",)
    assert transport.calls[-2][0] == "describe" and transport.calls[-2][2] is not None


async def test_already_exists_is_reobserved_and_short_lease_renews_for_every_rpc(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    transport.delay = 0.8
    relay = TemporalRelay(database.state, transport, concurrency=1, lease_seconds=1.1)

    async def start_exists(run_uuid):
        row = await database.read(TemporalRunRecord, run_uuid)
        assert row.start_phase == StartPhase.POSSIBLY_SENT and row.first_chain_uuid is None
        async with database.factory() as session:
            now = await sql_now(session)
        assert row.relay_expires_at.replace(tzinfo=now.tzinfo) > now
        raise RPCError("synthetic duplicate", RPCStatusCode.ALREADY_EXISTS, b"")

    transport.start_hook = start_exists
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.ACKNOWLEDGED
    assert row.relay_token is None and row.first_chain_uuid is not None
    assert transport.peak == 1
    assert [call[0] for call in transport.calls] == [
        "describe", "namespace", "start", "describe", "describe", "namespace",
    ]


async def test_reconcile_is_independent_and_live_owner_defers_failure(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    await tick(relay)
    claim = await database.claim(graph)
    attempt = await database.read(TemporalTaskAttemptRecord, graph.item)
    transport.executions.pop(graph.run)
    await due(database, graph, dispatch=False)
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.coordinator_state == CoordinatorState.MISSING
    assert row.diagnostic_code == DiagnosticCode.COORDINATOR_MISSING
    assert row.dispatch_due_at is None and row.reconcile_due_at is not None
    assert row.relay_retries == 0
    assert (await database.read(RunRecord, graph.run)).status == "running"
    assert attempt.owner == claim.owner

    await database.expire_task(graph)
    await due(database, graph)
    await tick(relay)
    await due(database, graph)
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    attempt = await database.read(TemporalTaskAttemptRecord, graph.item)
    assert row.start_phase == StartPhase.ACKNOWLEDGED
    assert row.uncertainty_code == DiagnosticCode.COORDINATOR_MISSING
    assert attempt.owner == claim.owner and attempt.claim_epoch == claim.epoch
    assert (await database.read(RunRecord, graph.run)).status == "failed"
    assert (await database.read(TaskRecord, graph.task)).status == "cancelled"
    assert transport.calls.count(("start", graph.run)) == 1
    async with database.factory() as session:
        assert await session.scalar(select(func.count()).select_from(TraceEventRecord)) == 1


async def test_closed_uses_task_publication_before_pending_effect_marker(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    await tick(relay)
    claim = await database.claim(graph)
    await database.expire_task(graph)
    async with database.locked(graph) as (session, run, _, _):
        attempt = await session.get(TemporalTaskAttemptRecord, graph.item)
        attempt.outer_attempt = attempt.inner_step = 1
        attempt.effect_kind = EffectKind.PROVIDER
        attempt.effect_phase = EffectPhase.ADMITTED
        attempt.uncheckpointed_work = True
        task = await session.get(TaskRecord, graph.task)
        task.status = run.status = "succeeded"
        task.output = "authoritative publication"
    transport.close_workflow(graph.run)
    await due(database, graph)
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    task = await database.read(TaskRecord, graph.task)
    attempt = await database.read(TemporalTaskAttemptRecord, graph.item)
    item = await database.read(QueueItemRecord, graph.item)
    assert row.start_phase == StartPhase.DRAINED
    assert row.uncertainty_code is None
    assert task.output == "authoritative publication" and item.status == "completed"
    assert attempt.owner == claim.owner and attempt.claim_epoch == claim.epoch
    assert attempt.effect_phase == EffectPhase.SETTLED and not attempt.uncheckpointed_work


async def test_fair_bounded_slots_with_continuous_dispatch_and_due_reconcile(database):
    parked = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    await tick(relay)
    for _ in range(4):
        await database.create_graph()
    await due(database, parked)
    transport.executions.pop(parked.run)
    transport.calls.clear()
    transport.delay = 0.01
    assert await tick(relay) == 1
    assert transport.calls[0] == ("describe", parked.run, None)
    assert await tick(relay) == 1
    assert any(call[0] == "start" for call in transport.calls)
    assert transport.peak == 1

    relay = TemporalRelay(database.state, transport, concurrency=3)
    await due(database, parked)
    transport.calls.clear()
    assert await tick(relay) == 3
    assert ("describe", parked.run, None) in transport.calls
    assert 1 < transport.peak <= 3


@pytest.mark.parametrize(
    ("delay", "delay_after_commit", "start_allowed"),
    [(0.65, False, False), (0.05, True, True), (0.65, True, False)],
)
async def test_retry_renewal_cannot_cross_original_start_deadline(
    database, monkeypatch, delay, delay_after_commit, start_allowed
):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)

    async def unaccepted(run_uuid):
        transport.executions.pop(run_uuid)
        raise TimeoutError

    transport.start_hook = unaccepted
    await tick(relay)
    await due(database, graph)
    async with database.locked(graph) as (_, _, row, now):
        row.start_proof_deadline = now + timedelta(seconds=0.4)
        row.first_start_at = row.start_proof_deadline - timedelta(seconds=300)
    before = await database.read(TemporalRunRecord, graph.run)
    original_begin = database.state.begin_start
    original_renew = database.state.renew_relay
    marker_committed = False

    async def begin(reservation, **kwargs):
        nonlocal marker_committed
        marker_committed = await original_begin(reservation, **kwargs)
        return marker_committed

    async def renew(reservation, **kwargs):
        if marker_committed and not delay_after_commit:
            await asyncio.sleep(delay)
        renewed = await original_renew(reservation, **kwargs)
        if marker_committed and delay_after_commit:
            assert renewed is not None
            await asyncio.sleep(delay)
        return renewed

    monkeypatch.setattr(database.state, "begin_start", begin)
    monkeypatch.setattr(database.state, "renew_relay", renew)
    await tick(relay)
    assert marker_committed
    assert transport.calls.count(("start", graph.run)) == 1 + start_allowed
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.first_start_at == before.first_start_at
    assert row.start_proof_deadline == before.start_proof_deadline
    assert row.diagnostic_code == (
        DiagnosticCode.START_UNAVAILABLE if start_allowed else DiagnosticCode.START_OUTCOME_UNPROVEN
    )


@pytest.mark.parametrize("after_marker", [False, True])
async def test_delayed_renewal_reply_cannot_send_after_competitor_reclaims(
    database, monkeypatch, after_marker
):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1, lease_seconds=0.5)
    original_renew = database.state.renew_relay
    original_begin = database.state.begin_start
    marker_committed = False
    competitor = None

    async def begin(reservation, **kwargs):
        nonlocal marker_committed
        marker_committed = await original_begin(reservation, **kwargs)
        return marker_committed

    async def renew(reservation, **kwargs):
        nonlocal competitor
        renewed = await original_renew(reservation, **kwargs)
        if marker_committed == after_marker and competitor is None:
            assert renewed is not None
            await asyncio.sleep(0.55)
            competitor = await database.reserve(RelayQueue.DISPATCH, lease_seconds=3)
            assert competitor.token != renewed.token
        return renewed

    monkeypatch.setattr(database.state, "begin_start", begin)
    monkeypatch.setattr(database.state, "renew_relay", renew)
    assert await tick(relay) == 1
    assert competitor is not None and marker_committed == after_marker
    expected_calls = [("describe", graph.run, None), ("namespace",)] if after_marker else []
    assert transport.calls == expected_calls
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.relay_token == competitor.token
    assert row.start_phase == (StartPhase.POSSIBLY_SENT if after_marker else StartPhase.PENDING)


async def test_no_start_when_post_marker_renewal_loses_authority(database, monkeypatch):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    original_renew = database.state.renew_relay
    original_start = database.state.begin_start
    marker_committed = False

    async def begin(reservation, **kwargs):
        nonlocal marker_committed
        marker_committed = await original_start(reservation, **kwargs)
        return marker_committed

    async def renew(reservation, **kwargs):
        if marker_committed:
            return None
        return await original_renew(reservation, **kwargs)

    monkeypatch.setattr(database.state, "begin_start", begin)
    monkeypatch.setattr(database.state, "renew_relay", renew)
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert marker_committed and row.start_phase == StartPhase.POSSIBLY_SENT
    assert row.first_chain_uuid is None
    assert ("start", graph.run) not in transport.calls


async def test_retention_drop_cannot_buy_a_new_initial_start_attempt(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    transport.retention = 172_800
    relay = TemporalRelay(database.state, transport, concurrency=1)

    async def unaccepted(run_uuid):
        transport.executions.pop(run_uuid)
        raise TimeoutError

    transport.start_hook = unaccepted
    await tick(relay)
    transport.retention = 86_400
    await due(database, graph)
    await tick(relay)
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.start_phase == StartPhase.BLOCKED
    assert row.diagnostic_code == DiagnosticCode.START_OUTCOME_UNPROVEN
    assert row.namespace_retention_seconds == 172_800
    assert row.dispatch_due_at is None and row.reconcile_due_at is not None
    assert transport.calls.count(("start", graph.run)) == 1


async def test_lookup_backoff_uses_bounded_row_diagnostics_without_trace_events(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    transport.namespace_error = True
    for retries, minimum in ((1, 0.8), (2, 1.8), (3, 2.8), (4, 2.8)):
        await due(database, graph)
        assert await tick(relay) == 1
        state = await database.read(TemporalRunRecord, graph.run)
        assert state.relay_retries == retries
        assert state.start_phase == StartPhase.PENDING and state.first_start_at is None
        assert state.diagnostic_code == DiagnosticCode.LOOKUP_UNAVAILABLE
        next_attempt = max(state.reconcile_due_at, state.dispatch_due_at)
        assert next_attempt - state.diagnostic_at >= timedelta(seconds=minimum)
    async with database.factory() as session:
        assert await session.scalar(select(func.count()).select_from(TraceEventRecord)) == 0
    assert ("start", graph.run) not in transport.calls


async def test_closed_finalizer_keeps_live_owner_then_marks_exact_expired_effect_unknown(database):
    graph = await database.create_graph()
    transport = FakeTransport()
    relay = TemporalRelay(database.state, transport, concurrency=1)
    await tick(relay)
    await database.cancel(graph)
    owner, target = uid(), uid()
    async with database.locked(graph) as (_, _, row, now):
        row.finalizer_kind = TargetKind.SNAPSHOT
        row.finalizer_target_uuid = target
        row.finalizer_revision = row.finalizer_epoch = 1
        row.finalizer_phase = FinalizerPhase.ADMITTED
        row.finalizer_owner = owner
        row.finalizer_expires_at = now + timedelta(seconds=30)
    transport.close_workflow(graph.run)
    await due(database, graph)
    await tick(relay)
    live = await database.read(TemporalRunRecord, graph.run)
    assert live.finalizer_phase == FinalizerPhase.ADMITTED
    assert live.uncertainty_code is None and live.finalizer_owner == owner

    async with database.locked(graph) as (_, _, row, now):
        row.finalizer_expires_at = now - timedelta(seconds=1)
    await due(database, graph)
    await tick(relay)
    expired = await database.read(TemporalRunRecord, graph.run)
    assert expired.finalizer_phase == FinalizerPhase.UNCERTAIN
    assert expired.cleanup_phase == CleanupPhase.UNCERTAIN
    assert expired.uncertainty_code == DiagnosticCode.SNAPSHOT_OUTCOME_UNKNOWN
    assert expired.diagnostic_code == DiagnosticCode.COORDINATOR_CLOSED
    assert expired.finalizer_owner == owner and expired.finalizer_epoch == 1
    assert expired.finalizer_target_uuid == target and expired.finalizer_expires_at is not None
    assert expired.start_phase == StartPhase.ACKNOWLEDGED
    assert (await database.read(RunRecord, graph.run)).status == "cancelled"
