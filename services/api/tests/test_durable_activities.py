import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Event

import pytest
from temporalio.api.failure.v1 import Failure
from temporalio.exceptions import ApplicationError, CancelledError
from temporalio.testing import ActivityEnvironment

from services.api.app.models import TemporalRunRecord
from services.api.tests.test_durable_dispatch import FakeTransport
from services.api.tests.test_durable_state import ROUTE, uid
from services.api.tests.test_durable_state import database as database
from services.worker import activities as activity_module
from services.worker.activities import DurableActivities
from services.worker.durable_contracts import (
    ADVANCE_ACTIVITY_NAME,
    INSPECT_ACTIVITY_NAME,
    AdvanceRequest,
    AdvanceResult,
    AdvanceStatus,
    CoordinatorState,
    InspectRequest,
    InspectResult,
    InspectStatus,
    StartPhase,
    TargetKind,
    workflow_id_for,
)
from services.worker.temporal_transport import TEMPORAL_DATA_CONVERTER, WorkflowDescription
from services.worker.workflow import RunWorkflow


class Runtime:
    def __init__(self):
        self.inspections = []
        self.advances = []
        self.inspect_error = None
        self.advance_hook = None

    async def inspect_run(self, request, *, authority):
        self.inspections.append((request, authority))
        if self.inspect_error is not None:
            raise self.inspect_error
        return InspectResult(InspectStatus.APPROVAL, 3)

    async def advance_run(self, request, *, authority, admission_open):
        self.advances.append((request, authority))
        assert admission_open()
        if self.advance_hook is not None:
            await self.advance_hook(admission_open)
        return AdvanceResult(AdvanceStatus.PROGRESSED)


def environment(run_id, execution, **changes):
    env = ActivityEnvironment()
    fields = {
        "namespace": ROUTE.namespace,
        "task_queue": ROUTE.task_queue,
        "workflow_id": workflow_id_for(run_id),
        "workflow_run_id": execution,
        "workflow_type": RunWorkflow.__name__,
        "activity_type": INSPECT_ACTIVITY_NAME,
        "start_to_close_timeout": timedelta(seconds=10),
        "started_time": datetime.now(UTC),
    }
    env.info = replace(env.info, **(fields | changes))
    env.payload_converter = TEMPORAL_DATA_CONVERTER.payload_converter
    return env


async def attach_proof(database, graph, transport, *, first=None):
    reservation = await database.reserve()
    assert await database.state.begin_start(
        reservation, namespace_uuid=transport.namespace, retention_seconds=transport.retention
    )
    if first is not None:
        assert await database.state.observe_coordinator(
            reservation, namespace_uuid=transport.namespace,
            state=CoordinatorState.OPEN, first_chain_uuid=first,
        )
    await database.state.finish_relay(reservation)
    return graph


async def test_inspect_uses_pinned_current_execution_then_fresh_namespace(database):
    graph = await database.create_graph()
    runtime = Runtime()
    transport = FakeTransport()
    await attach_proof(database, graph, transport)
    first, current = uid(), uid()
    transport.executions[graph.run] = WorkflowDescription(current, first, CoordinatorState.OPEN)
    activities = DurableActivities(runtime, database.state, transport, accepting=lambda: True)
    env = environment(graph.run, current)
    heartbeats = []
    env.on_heartbeat = lambda *values: heartbeats.append(values)
    request = InspectRequest(graph.run, first)
    assert await env.run(activities.inspect, request) == InspectResult(InspectStatus.APPROVAL, 3)
    assert heartbeats == []
    assert transport.calls == [("describe", graph.run, current), ("namespace",)]
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.first_chain_uuid == first
    _, authority = runtime.inspections[0]
    assert authority.execution_run_uuid == current
    assert authority.proves_first_chain(first)
    assert authority.workflow_namespace == env.info.namespace
    assert authority.task_queue == env.info.task_queue

    next_execution = uid()
    next_env = environment(graph.run, next_execution)
    assert (await next_env.run(activities.inspect, request)).status is InspectStatus.APPROVAL
    _, next_authority = runtime.inspections[1]
    assert next_authority.execution_run_uuid == next_execution
    assert next_authority.delivery_uuid != authority.delivery_uuid
    assert next_authority.verified_first_execution_uuid is None
    assert len(transport.calls) == 2


async def test_wrong_route_workflow_chain_and_recreated_namespace_block_without_runtime(database):
    graph = await database.create_graph()
    runtime = Runtime()
    transport = FakeTransport()
    await attach_proof(database, graph, transport)
    first, current = uid(), uid()
    transport.executions[graph.run] = WorkflowDescription(current, first, CoordinatorState.OPEN)
    activities = DurableActivities(runtime, database.state, transport, accepting=lambda: True)
    request = InspectRequest(graph.run, first)
    for changes in (
        {"namespace": "wrong"}, {"task_queue": "wrong"}, {"workflow_type": "Wrong"},
        {"workflow_id": workflow_id_for(uid())}, {"workflow_run_id": "malformed"},
    ):
        env = environment(graph.run, current, **changes)
        assert await env.run(activities.inspect, request) == InspectResult(InspectStatus.BLOCKED, 0)
    assert not transport.calls

    env = environment(graph.run, current)
    bad_chain = InspectRequest(graph.run, uid())
    assert (await env.run(activities.inspect, bad_chain)).status is InspectStatus.BLOCKED
    assert transport.calls == [("describe", graph.run, current)]
    transport.namespace = uid()
    assert (await env.run(activities.inspect, request)).status is InspectStatus.BLOCKED
    assert transport.calls[-2:] == [("describe", graph.run, current), ("namespace",)]
    assert not runtime.inspections
    assert (await database.read(TemporalRunRecord, graph.run)).first_chain_uuid is None


async def test_delayed_activity_from_terminated_execution_cannot_latch_or_enter_runtime(database):
    graph = await database.create_graph()
    runtime = Runtime()
    transport = FakeTransport()
    await attach_proof(database, graph, transport)
    first = uid()
    transport.executions[graph.run] = WorkflowDescription(first, first, CoordinatorState.CLOSED)
    activities = DurableActivities(runtime, database.state, transport, accepting=lambda: True)
    inspect_env = environment(graph.run, first)
    advance_env = environment(graph.run, first, activity_type=ADVANCE_ACTIVITY_NAME)

    assert await inspect_env.run(activities.inspect, InspectRequest(graph.run, first)) == (
        InspectResult(InspectStatus.BLOCKED, 0)
    )
    advance = AdvanceRequest(graph.run, first, TargetKind.TASK, graph.item, 1)
    assert await advance_env.run(activities.advance, advance) == (
        AdvanceResult(AdvanceStatus.BLOCKED)
    )
    assert not runtime.inspections and not runtime.advances
    assert transport.calls == [("describe", graph.run, first)] * 2
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.first_chain_uuid is None and row.start_phase == StartPhase.POSSIBLY_SENT
    assert row.coordinator_state == CoordinatorState.MISSING


@pytest.mark.parametrize("stop_kind", ["worker", "process", "cancel"])
async def test_inspect_during_attestation_stop_keeps_chain_unlatched(
    database, monkeypatch, stop_kind
):
    graph = await database.create_graph()
    runtime = Runtime()
    transport = FakeTransport()
    await attach_proof(database, graph, transport)
    first = uid()
    transport.executions[graph.run] = WorkflowDescription(first, first, CoordinatorState.OPEN)
    namespace_entered = asyncio.Event()
    namespace_release = asyncio.Event()
    accepting = True
    actual_namespace = transport.describe_namespace

    async def namespace():
        observed = await actual_namespace()
        namespace_entered.set()
        await namespace_release.wait()
        return observed

    monkeypatch.setattr(transport, "describe_namespace", namespace)
    activities = DurableActivities(runtime, database.state, transport, accepting=lambda: accepting)
    env = environment(graph.run, first)
    inspection = asyncio.create_task(env.run(activities.inspect, InspectRequest(graph.run, first)))
    async with asyncio.timeout(3):
        await namespace_entered.wait()
        if stop_kind == "process":
            accepting = False
        elif stop_kind == "worker":
            env.worker_shutdown()
        else:
            env.cancel()
        namespace_release.set()
        if stop_kind == "cancel":
            with pytest.raises(CancelledError, match="^activity_cancelled$"):
                await inspection
        else:
            assert await inspection == InspectResult(InspectStatus.WAITING, 0)
    assert not runtime.inspections
    row = await database.read(TemporalRunRecord, graph.run)
    assert row.first_chain_uuid is None and row.start_phase == StartPhase.POSSIBLY_SENT


async def test_advance_heartbeat_uses_separate_deadline_and_drains(database, monkeypatch):
    graph = await database.create_graph()
    first = uid()
    runtime = Runtime()
    transport = FakeTransport()
    await attach_proof(database, graph, transport, first=first)
    activities = DurableActivities(runtime, database.state, transport, accepting=lambda: True)
    request = AdvanceRequest(graph.run, first, TargetKind.TASK, graph.item, 1)
    env = environment(
        graph.run, uid(), activity_type=ADVANCE_ACTIVITY_NAME,
        start_to_close_timeout=timedelta(seconds=0.14),
    )
    heartbeats = []
    monkeypatch.setattr(activity_module, "HEARTBEAT_INTERVAL_SECONDS", 0.02)
    env.on_heartbeat = lambda *values: heartbeats.append(values)

    async def runtime_work(admission_open):
        assert heartbeats == [()]
        await asyncio.sleep(0.05)
        assert admission_open() and len(heartbeats) >= 2
        await asyncio.sleep(0.14)
        assert not admission_open()
        count = len(heartbeats)
        await asyncio.sleep(0.03)
        assert len(heartbeats) == count

    runtime.advance_hook = runtime_work
    result = await env.run(activities.advance, request)
    assert result == AdvanceResult(AdvanceStatus.PROGRESSED)
    assert all(not values for values in heartbeats)
    assert await TEMPORAL_DATA_CONVERTER.encode(list(heartbeats[-1])) == []
    assert runtime.advances[0][0] == request
    assert transport.calls == []


async def test_activity_cancellation_closes_admission_then_drains_before_typed_failure(database):
    graph = await database.create_graph()
    first = uid()
    runtime = Runtime()
    transport = FakeTransport()
    await attach_proof(database, graph, transport, first=first)
    activities = DurableActivities(runtime, database.state, transport, accepting=lambda: True)
    request = AdvanceRequest(graph.run, first, TargetKind.TASK, graph.item, 1)
    env = environment(graph.run, uid(), activity_type=ADVANCE_ACTIVITY_NAME)
    entering, release = asyncio.Event(), Event()
    loop = asyncio.get_running_loop()

    def physical_effect():
        loop.call_soon_threadsafe(entering.set)
        assert release.wait(2)

    async def runtime_work(admission_open):
        await asyncio.to_thread(physical_effect)
        assert not admission_open()
        raise RuntimeError("/private/synthetic-receipt")

    runtime.advance_hook = runtime_work
    task = asyncio.create_task(env.run(activities.advance, request))
    try:
        await entering.wait()
        env.cancel()
        await asyncio.sleep(0)
        assert not task.done()
    finally:
        release.set()
    with pytest.raises(CancelledError) as caught:
        await task
    assert caught.value.__cause__ is caught.value.__context__ is None
    failure = Failure()
    await TEMPORAL_DATA_CONVERTER.encode_failure(caught.value, failure)
    assert failure.HasField("canceled_failure_info")
    assert not failure.canceled_failure_info.details.payloads
    assert not failure.stack_trace and not failure.HasField("cause")
    assert b"synthetic-receipt" not in failure.SerializeToString()


async def test_activity_errors_and_lookup_failure_use_bounded_failure_proto(database):
    graph = await database.create_graph()
    first, current = uid(), uid()
    runtime = Runtime()
    transport = FakeTransport()
    await attach_proof(database, graph, transport)
    env = environment(graph.run, current)
    transport.executions[graph.run] = WorkflowDescription(current, first, CoordinatorState.OPEN)
    transport.lookup_error = True
    activities = DurableActivities(runtime, database.state, transport, accepting=lambda: True)
    request = InspectRequest(graph.run, first)
    with pytest.raises(ApplicationError) as lookup:
        await env.run(activities.inspect, request)
    assert not lookup.value.non_retryable and not runtime.inspections
    assert (await database.read(TemporalRunRecord, graph.run)).first_chain_uuid is None
    transport.lookup_error = False

    sentinel = "private-workspace-objective-and-provider-output"
    runtime.inspect_error = ApplicationError(sentinel, sentinel, type=sentinel, non_retryable=True)
    with pytest.raises(ApplicationError) as caught:
        await env.run(activities.inspect, request)
    error = caught.value
    assert error.__cause__ is error.__context__ is None and sentinel not in str(error)
    failure = Failure()
    await TEMPORAL_DATA_CONVERTER.encode_failure(error, failure)
    app_failure = failure.application_failure_info
    assert failure.HasField("application_failure_info") and app_failure.non_retryable
    assert not failure.HasField("cause") and not failure.HasField("encoded_attributes")
    assert not failure.stack_trace and not app_failure.details.payloads
    assert sentinel.encode() not in failure.SerializeToString()
