import asyncio
import json
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid5

import pytest
from temporalio import activity
from temporalio.api.common.v1 import Payload, WorkflowExecution, WorkflowType
from temporalio.api.failure.v1 import Failure
from temporalio.api.namespace.v1 import NamespaceConfig, NamespaceInfo
from temporalio.api.taskqueue.v1 import TaskQueue
from temporalio.api.workflow.v1 import WorkflowExecutionInfo
from temporalio.api.workflowservice.v1 import (
    DescribeNamespaceResponse,
    DescribeWorkflowExecutionResponse,
    SignalWorkflowExecutionRequest,
    StartWorkflowExecutionRequest,
    StartWorkflowExecutionResponse,
)
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.common import RawValue, WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.exceptions import (
    ActivityError,
    ApplicationError,
    CancelledError,
    RetryState,
    TimeoutType,
)
from temporalio.exceptions import TimeoutError as TemporalTimeoutError
from temporalio.service import RPCError, RPCStatusCode
from temporalio.testing import ActivityEnvironment

from services.worker.durable_contracts import (
    MAX_GENERATION,
    AdvanceRequest,
    AdvanceResult,
    AdvanceStatus,
    AdvanceTarget,
    CoordinatorState,
    InspectRequest,
    InspectResult,
    InspectStatus,
    TargetKind,
    TemporalRoute,
    TimeoutClass,
    WorkflowInput,
    signal_request_id,
    workflow_id_for,
)
from services.worker.temporal_transport import (
    TEMPORAL_DATA_CONVERTER,
    NamespaceDescription,
    TemporalTransport,
    WorkflowDescription,
    sanitized_activity_error,
)

RUN = "10000000-0000-4000-8000-000000000001"
FIRST = "10000000-0000-4000-8000-000000000002"
CURRENT = "10000000-0000-4000-8000-000000000003"
NAMESPACE = "10000000-0000-4000-8000-000000000004"
IDENTITY = "10000000-0000-4000-8000-000000000005"
ROUTE = TemporalRoute("TEMPORAL.EXAMPLE:7233", "test", "test-worker")
TARGET = AdvanceTarget(TargetKind.TASK, CURRENT, 1, TimeoutClass.TASK_1H)
PRIVATE = "synthetic private prompt/source/secret"
WIRE = TEMPORAL_DATA_CONVERTER


def _client():
    return SimpleNamespace(
        namespace=ROUTE.namespace,
        identity=IDENTITY,
        data_converter=WIRE,
        service_client=SimpleNamespace(config=SimpleNamespace(target_host=ROUTE.address)),
        start_workflow=AsyncMock(side_effect=AssertionError("High-level Start retries RPCs.")),
        workflow_service=SimpleNamespace(
            describe_namespace=AsyncMock(),
            describe_workflow_execution=AsyncMock(),
            signal_workflow_execution=AsyncMock(),
            start_workflow_execution=AsyncMock(),
        ),
    )


async def test_route_client_uses_canonical_address_and_opaque_identity(monkeypatch):
    client = _client()
    connect = AsyncMock(return_value=client)
    monkeypatch.setattr(Client, "connect", connect)
    transport = await TemporalTransport.connect(ROUTE, rpc_timeout_seconds=1.5)
    assert transport.client is client
    assert transport.route is ROUTE
    args, kwargs = connect.await_args
    assert args == ("temporal.example:7233",)
    assert kwargs == {
        "namespace": "test",
        "identity": kwargs["identity"],
        "data_converter": WIRE,
    }
    assert UUID(kwargs["identity"]).version == 4
    assert str(UUID(kwargs["identity"])) == kwargs["identity"]


async def test_public_start_proto_has_single_attempt_policy_and_bounded_fields():
    client = _client()
    rpc = client.workflow_service.start_workflow_execution
    rpc.return_value = StartWorkflowExecutionResponse(run_id=FIRST)
    transport = TemporalTransport(ROUTE, client, rpc_timeout_seconds=1.5)

    assert await transport.start(RUN) is None
    rpc.assert_awaited_once()
    args, kwargs = rpc.await_args
    request = StartWorkflowExecutionRequest.FromString(args[0].SerializeToString())
    assert request.namespace == ROUTE.namespace
    assert request.workflow_id == workflow_id_for(RUN)
    assert request.workflow_type == WorkflowType(name="RunWorkflow")
    assert request.task_queue == TaskQueue(name=ROUTE.task_queue)
    assert request.workflow_id_conflict_policy == WorkflowIDConflictPolicy.USE_EXISTING
    assert request.workflow_id_reuse_policy == WorkflowIDReusePolicy.REJECT_DUPLICATE
    assert request.identity == IDENTITY
    assert str(UUID(request.identity)) == request.identity
    assert request.request_id == str(uuid5(UUID(RUN), "teamswarm.start"))
    assert UUID(request.request_id).version == 5
    assert request.request_id not in {RUN, request.identity, signal_request_id(RUN, 1)}
    assert await WIRE.decode_wrapper(request.input, [WorkflowInput]) == [WorkflowInput(RUN)]
    assert {field.name for field, _ in request.ListFields()} == {
        "namespace",
        "workflow_id",
        "workflow_type",
        "task_queue",
        "input",
        "identity",
        "request_id",
        "workflow_id_conflict_policy",
        "workflow_id_reuse_policy",
    }
    assert kwargs == {"retry": False, "timeout": timedelta(seconds=1.5)}
    client.start_workflow.assert_not_called()

    other_client = _client()
    other_client.identity = CURRENT
    await TemporalTransport(ROUTE, other_client).start(RUN)
    await TemporalTransport(ROUTE, other_client).start(FIRST)
    same_run, other_run = other_client.workflow_service.start_workflow_execution.await_args_list
    assert same_run.args[0].request_id == request.request_id
    assert other_run.args[0].request_id != request.request_id


@pytest.mark.parametrize("status", [RPCStatusCode.DEADLINE_EXCEEDED, RPCStatusCode.ALREADY_EXISTS])
async def test_start_propagates_typed_rpc_error_without_another_attempt(status):
    client = _client()
    transport = TemporalTransport(ROUTE, client)
    rpc = client.workflow_service.start_workflow_execution
    error = RPCError(PRIVATE, status, b"")
    rpc.side_effect = [error, StartWorkflowExecutionResponse(run_id=FIRST)]

    with pytest.raises(RPCError) as raised:
        await transport.start(RUN)
    assert raised.value is error
    rpc.assert_awaited_once()
    assert rpc.await_args.kwargs == {"retry": False, "timeout": timedelta(seconds=1)}
    client.start_workflow.assert_not_called()


@pytest.mark.parametrize("status", list(WorkflowExecutionStatus))
async def test_namespace_and_latest_and_pinned_workflow_descriptions(status):
    client = _client()
    transport = TemporalTransport(ROUTE, client)
    service = client.workflow_service
    namespace_config = NamespaceConfig()
    namespace_config.workflow_execution_retention_ttl.seconds = 86_400
    service.describe_namespace.return_value = DescribeNamespaceResponse(
        namespace_info=NamespaceInfo(name=ROUTE.namespace, id=NAMESPACE), config=namespace_config
    )
    assert await transport.describe_namespace() == NamespaceDescription(NAMESPACE, 86_400)
    args, kwargs = service.describe_namespace.await_args
    assert args[0].namespace == ROUTE.namespace
    assert kwargs == {"timeout": timedelta(seconds=1)}

    info = WorkflowExecutionInfo(
        execution=WorkflowExecution(workflow_id=workflow_id_for(RUN), run_id=CURRENT),
        type=WorkflowType(name="RunWorkflow"),
        task_queue=ROUTE.task_queue,
        status=status.value,
        first_run_id=FIRST,
    )
    service.describe_workflow_execution.return_value = DescribeWorkflowExecutionResponse(
        workflow_execution_info=info
    )
    state = (
        CoordinatorState.OPEN
        if status is WorkflowExecutionStatus.RUNNING
        else CoordinatorState.CLOSED
    )
    expected = WorkflowDescription(CURRENT, FIRST, state)
    assert await transport.describe_workflow(RUN) == expected
    args, kwargs = service.describe_workflow_execution.await_args
    assert args[0].namespace == ROUTE.namespace
    assert args[0].execution.workflow_id == workflow_id_for(RUN)
    assert args[0].execution.run_id == ""
    assert kwargs == {"timeout": timedelta(seconds=1)}
    assert await transport.describe_workflow(RUN, execution_run_uuid=CURRENT) == expected
    args, _ = service.describe_workflow_execution.await_args
    assert args[0].execution.run_id == CURRENT
    with pytest.raises(ValueError, match="Invalid Temporal workflow description"):
        await transport.describe_workflow(RUN, execution_run_uuid=FIRST)


async def test_only_positive_workflow_not_found_is_absence():
    client = _client()
    transport = TemporalTransport(ROUTE, client)
    rpc = client.workflow_service.describe_workflow_execution
    rpc.side_effect = RPCError(PRIVATE, RPCStatusCode.NOT_FOUND, b"")
    assert await transport.describe_workflow(RUN) is None
    rpc.side_effect = RPCError(PRIVATE, RPCStatusCode.DEADLINE_EXCEEDED, b"")
    with pytest.raises(RPCError) as unavailable:
        await transport.describe_workflow(RUN)
    assert unavailable.value.status is RPCStatusCode.DEADLINE_EXCEEDED
    rpc.side_effect = None
    rpc.return_value = DescribeWorkflowExecutionResponse()
    with pytest.raises(ValueError, match="Invalid Temporal workflow description"):
        await transport.describe_workflow(RUN)


@pytest.mark.parametrize(
    "fields",
    [
        {"namespace": "other"},
        {"identity": "pid@host"},
        {"data_converter": object()},
        {"service_client": SimpleNamespace(config=SimpleNamespace(target_host="other:7233"))},
    ],
)
def test_transport_rejects_unscoped_or_unbounded_client(fields):
    client = _client()
    vars(client).update(fields)
    with pytest.raises(ValueError):
        TemporalTransport(ROUTE, client)


@pytest.mark.parametrize("deadline", [True, 0, 2.1, float("nan"), float("inf"), 0.00000001])
def test_rpc_deadline_rejects_invalid_values(deadline):
    with pytest.raises(ValueError, match="Invalid Temporal RPC deadline"):
        TemporalTransport(ROUTE, _client(), rpc_timeout_seconds=deadline)


async def test_public_signal_proto_is_payload_bounded_and_has_stable_request_id():
    client = _client()
    transport = TemporalTransport(ROUTE, client)
    for generation in (9, 9, 10):
        await transport.signal(RUN, generation)
    rpc = client.workflow_service.signal_workflow_execution
    calls = rpc.await_args_list
    for (args, kwargs), generation in zip(calls, (9, 9, 10), strict=True):
        request = SignalWorkflowExecutionRequest.FromString(args[0].SerializeToString())
        assert request.namespace == ROUTE.namespace
        assert request.workflow_execution == WorkflowExecution(workflow_id=workflow_id_for(RUN))
        assert request.signal_name == "wake"
        assert request.identity == IDENTITY
        assert request.request_id == signal_request_id(RUN, generation)
        assert UUID(request.request_id).version == 5
        assert await WIRE.decode_wrapper(request.input, [int]) == [generation]
        assert {field.name for field, _ in request.ListFields()} == {
            "namespace",
            "workflow_execution",
            "signal_name",
            "input",
            "identity",
            "request_id",
        }
        assert kwargs == {"retry": False, "timeout": timedelta(seconds=1)}

    assert calls[0] == calls[1]
    assert calls[0].args[0].request_id != calls[2].args[0].request_id
    with pytest.raises(ValueError):
        await transport.signal(RUN, True)
    assert rpc.await_count == 3


@pytest.mark.parametrize(
    "value",
    [
        WorkflowInput(RUN),
        InspectRequest(RUN, FIRST),
        InspectResult(InspectStatus.READY, MAX_GENERATION, (TARGET,)),
        InspectResult(InspectStatus.APPROVAL, 0),
        AdvanceRequest(RUN, FIRST, TargetKind.TASK, CURRENT, 1),
        AdvanceResult(AdvanceStatus.BLOCKED),
        MAX_GENERATION,
        None,
    ],
)
async def test_sdk_round_trip_has_only_exact_typed_wire_values(value):
    payloads = await WIRE.encode([value])
    payload = Payload.FromString(payloads[0].SerializeToString())
    assert dict(payload.metadata) == {"encoding": b"json/plain"}
    assert not payload.external_payloads
    assert len(payload.data) < 1024
    assert await WIRE.decode([payload], [type(value)]) == [value]
    assert await WIRE.decode([payload]) == [value]


@pytest.mark.parametrize(
    ("hint", "raw"),
    [
        (int, "true"),
        (int, "1.0"),
        (int, "0"),
        (int, str(MAX_GENERATION + 1)),
        (int, '"1"'),
        (WorkflowInput, f'{{"run_uuid":"{RUN}","version":true}}'),
        (WorkflowInput, f'{{"run_uuid":"{RUN}","version":1.0}}'),
        (WorkflowInput, f'{{"run_uuid":"{RUN}","version":1,"prompt":"{PRIVATE}"}}'),
        (WorkflowInput, f'{{"run_uuid":"{RUN}","version":1,"version":1}}'),
        (WorkflowInput, f'{{"run_uuid":"{RUN}"}}'),
        (WorkflowInput, f'{{"run_uuid":"{RUN.upper()}X","version":1}}'),
        (AdvanceResult, f'{{"status":"{PRIVATE}","version":1}}'),
        (
            AdvanceRequest,
            f'{{"run_uuid":"{RUN}","first_chain_uuid":"{FIRST}",'
            f'"kind":"task","target_uuid":"{CURRENT}","revision":1.0,"version":1}}',
        ),
        (
            InspectResult,
            '{"status":"approval","observed_generation":false,"targets":[],"version":1}',
        ),
        (InspectResult, '{"status":"waiting","observed_generation":0,"targets":{},"version":1}'),
    ],
)
async def test_strict_raw_proto_decode_rejects_coercions_extra_fields_and_duplicate_keys(hint, raw):
    with pytest.raises(ValueError, match=r"^Invalid durable payload\.$") as invalid:
        await WIRE.decode(
            [Payload(metadata={"encoding": b"json/plain"}, data=raw.encode())], [hint]
        )
    assert invalid.value.__context__ is None


@pytest.mark.parametrize("field", ["private", "timeout", "revision", "target_uuid"])
async def test_strict_raw_decode_checks_each_nested_target(field):
    payload = (await WIRE.encode([InspectResult(InspectStatus.READY, 2, (TARGET,))]))[0]
    raw = json.loads(payload.data)
    raw["targets"][0][field] = {
        "private": PRIVATE,
        "timeout": 3600.0,
        "revision": True,
        "target_uuid": PRIVATE,
    }[field]
    payload.data = json.dumps(raw).encode()
    with pytest.raises(ValueError, match="Invalid durable payload"):
        await WIRE.decode([payload], [InspectResult])


async def test_rejects_arbitrary_values_extra_payloads_and_metadata_on_sdk_boundaries():
    invalid_wire = Payload(
        metadata={"encoding": b"json/plain", "private": PRIVATE.encode()}, data=b"1"
    )
    raw_wire = Payload(metadata={"encoding": b"binary/plain"}, data=PRIVATE.encode())
    for values in ([PRIVATE], [1, 2], [True], [{"private": PRIVATE}], [RawValue(raw_wire)]):
        with pytest.raises(ValueError, match="Invalid durable payload"):
            await WIRE.encode(values)
    for payloads in (
        [invalid_wire],
        [raw_wire],
        [Payload(metadata={"encoding": b"json/plain"}, data=b" " * 1024 + b"1")],
    ):
        with pytest.raises(ValueError, match="Invalid durable payload"):
            await WIRE.decode(payloads)
    assert await WIRE.encode([]) == []


def _dirty_failure() -> Failure:
    failure = Failure(message=PRIVATE, stack_trace=PRIVATE, source=PRIVATE)
    failure.encoded_attributes.CopyFrom(Payload(data=PRIVATE.encode()))
    failure.cause.message = PRIVATE
    failure.application_failure_info.type = PRIVATE
    failure.application_failure_info.non_retryable = True
    failure.application_failure_info.next_retry_delay.seconds = 33
    failure.application_failure_info.details.payloads.add(data=PRIVATE.encode())
    return failure


def _assert_clean_proto(failure: Failure, expected_info: str):
    round_trip = Failure.FromString(failure.SerializeToString())
    assert {field.name for field, _ in round_trip.ListFields()} == {"message", expected_info}
    assert PRIVATE.encode() not in round_trip.SerializeToString()
    assert set(round_trip.message.split("_")).issubset(
        {"activity", "failed", "cancelled", "timed", "out"}
    )


async def test_failure_proto_is_fresh_even_when_input_and_destination_already_contain_failures():
    raw = _dirty_failure()
    error = ApplicationError(PRIVATE, PRIVATE, type=PRIVATE, non_retryable=False)
    error._failure = raw
    error.__cause__ = RuntimeError(PRIVATE)
    dest = _dirty_failure()
    await WIRE.encode_failure(error, dest)
    _assert_clean_proto(dest, "application_failure_info")
    assert {field.name for field, _ in dest.application_failure_info.ListFields()} == {
        "type",
        "non_retryable",
    }
    assert dest.application_failure_info.non_retryable is True
    assert dest.application_failure_info.type == "activity_failed"
    assert raw == _dirty_failure()
    decoded = await WIRE.decode_failure(raw)
    assert isinstance(decoded, ApplicationError)
    assert decoded.non_retryable is True and decoded.type == "activity_failed"
    assert decoded.details == () or decoded.details == []
    assert decoded.__cause__ is None
    _assert_clean_proto(decoded.failure, "application_failure_info")


async def test_failure_proto_discards_raw_context_even_for_raised_application_error():
    try:
        try:
            raise RuntimeError(PRIVATE)
        except RuntimeError:
            raise ApplicationError(
                PRIVATE, PRIVATE, type=PRIVATE, next_retry_delay=timedelta(hours=1)
            )
    except ApplicationError as error:
        assert error.__context__ is not None
        assert error.__traceback__ is not None
        dest = Failure()
        await WIRE.encode_failure(error, dest)
        safe = sanitized_activity_error(error)
    _assert_clean_proto(dest, "application_failure_info")
    assert not dest.application_failure_info.non_retryable
    assert not dest.application_failure_info.HasField("next_retry_delay")
    assert safe.__cause__ is None and safe.__context__ is None and safe.__traceback__ is None
    assert str(safe) == "activity_failed: activity_failed"


async def test_timeout_and_activity_retry_state_are_preserved_without_sensitive_details():
    timeout = TemporalTimeoutError(
        PRIVATE, type=TimeoutType.HEARTBEAT, last_heartbeat_details=[PRIVATE]
    )
    dest = Failure()
    await WIRE.encode_failure(timeout, dest)
    _assert_clean_proto(dest, "timeout_failure_info")
    assert not dest.timeout_failure_info.HasField("last_heartbeat_details")
    assert (await WIRE.decode_failure(dest)).type is TimeoutType.HEARTBEAT
    raw = _dirty_failure()
    raw.activity_failure_info.identity = PRIVATE
    raw.activity_failure_info.activity_id = PRIVATE
    raw.activity_failure_info.retry_state = RetryState.MAXIMUM_ATTEMPTS_REACHED.value
    error = await WIRE.decode_failure(raw)
    assert isinstance(error, ActivityError)
    assert error.retry_state is RetryState.MAXIMUM_ATTEMPTS_REACHED
    assert error.__cause__ is None and not error.identity and not error.activity_id
    _assert_clean_proto(error.failure, "activity_failure_info")


async def test_wrapped_cancellation_flattens_to_safe_cancel_without_copying_cause():
    raw = _dirty_failure()
    raw.activity_failure_info.activity_id = PRIVATE
    raw.cause.canceled_failure_info.details.payloads.add(data=PRIVATE.encode())
    decoded = await WIRE.decode_failure(raw)
    assert isinstance(decoded, CancelledError)
    assert decoded.__cause__ is None
    _assert_clean_proto(decoded.failure, "canceled_failure_info")
    failure = Failure()
    await WIRE.encode_failure(CancelledError(PRIVATE, PRIVATE), failure)
    _assert_clean_proto(failure, "canceled_failure_info")
    assert not failure.canceled_failure_info.HasField("details")


async def test_sdk_activity_environment_heartbeat_and_cancellation_proto():
    environment = ActivityEnvironment()
    heartbeat_payloads = []
    started = asyncio.Event()

    def heartbeat(*details):
        heartbeat_payloads.append(WIRE.payload_converter.to_payloads(details))

    @activity.defn
    async def bounded_activity():
        activity.heartbeat()
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise asyncio.CancelledError(PRIVATE) from None

    environment.on_heartbeat = heartbeat
    task = asyncio.create_task(environment.run(bounded_activity))
    await started.wait()
    environment.cancel()
    with pytest.raises(asyncio.CancelledError) as cancelled:
        await task
    assert heartbeat_payloads == [[]]
    failure = Failure()
    await WIRE.encode_failure(cancelled.value, failure)
    _assert_clean_proto(failure, "canceled_failure_info")
