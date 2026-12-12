"""Bounded TeamSwarm payloads and route-scoped Temporal SDK calls."""

import asyncio
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import timedelta
from typing import Any
from uuid import UUID, uuid4, uuid5

from temporalio.api.common.v1 import Payload, WorkflowExecution, WorkflowType
from temporalio.api.failure.v1 import Failure
from temporalio.api.taskqueue.v1 import TaskQueue
from temporalio.api.workflowservice.v1 import (
    DescribeNamespaceRequest,
    DescribeWorkflowExecutionRequest,
    SignalWorkflowExecutionRequest,
    StartWorkflowExecutionRequest,
)
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy
from temporalio.converter import DataConverter, DefaultFailureConverter, PayloadConverter
from temporalio.exceptions import (
    ActivityError,
    ApplicationError,
    ApplicationErrorCategory,
    CancelledError,
    ChildWorkflowError,
    FailureError,
    RetryState,
    ServerError,
    TerminatedError,
    TimeoutType,
    is_cancelled_exception,
)
from temporalio.exceptions import (
    TimeoutError as TemporalTimeoutError,
)
from temporalio.service import RPCError, RPCStatusCode

from services.worker.durable_contracts import (
    MAX_GENERATION,
    MAX_TARGETS,
    WAKE_SIGNAL_NAME,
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
    bounded_int,
    canonical_uuid,
    signal_request_id,
    workflow_id_for,
)
from services.worker.workflow import RunWorkflow

_WIRE_FIELDS = {
    WorkflowInput: frozenset(("run_uuid", "version")),
    InspectRequest: frozenset(("run_uuid", "first_chain_uuid", "version")),
    InspectResult: frozenset(("status", "observed_generation", "targets", "version")),
    AdvanceRequest: frozenset(
        ("run_uuid", "first_chain_uuid", "kind", "target_uuid", "revision", "version")
    ),
    AdvanceResult: frozenset(("status", "version")),
}
_TARGET_FIELDS = frozenset(("kind", "target_uuid", "revision", "timeout"))
_JSON_METADATA = {"encoding": b"json/plain"}
_MAX_PAYLOAD_BYTES = 1024
_ACTIVITY_FAILED = "activity_failed"
_ACTIVITY_CANCELLED = "activity_cancelled"
_ACTIVITY_TIMED_OUT = "activity_timed_out"


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _target(value: Any) -> AdvanceTarget:
    if type(value) is not dict or value.keys() != _TARGET_FIELDS:
        raise ValueError
    if type(value["kind"]) is not str or type(value["timeout"]) is not int:
        raise ValueError
    return AdvanceTarget(
        TargetKind(value["kind"]),
        value["target_uuid"],
        value["revision"],
        TimeoutClass(value["timeout"]),
    )


def _wire_value(value: Any, hint: type | None) -> Any:
    if hint is int or (hint is None and type(value) is int):
        return bounded_int(value, 1, MAX_GENERATION)
    if value is None and hint in (None, type(None)):
        # The SDK serializes the result of a completed no-result workflow.
        return None
    if type(value) is not dict:
        raise ValueError
    if hint is None:
        hint = next((dto for dto, fields in _WIRE_FIELDS.items() if value.keys() == fields), None)
    if hint not in _WIRE_FIELDS or value.keys() != _WIRE_FIELDS[hint]:
        raise ValueError
    if hint is InspectResult:
        if (
            type(value["status"]) is not str
            or type(value["targets"]) is not list
            or len(value["targets"]) > MAX_TARGETS
        ):
            raise ValueError
        value = {
            **value,
            "status": InspectStatus(value["status"]),
            "targets": tuple(_target(target) for target in value["targets"]),
        }
    elif hint is AdvanceRequest:
        if type(value["kind"]) is not str:
            raise ValueError
        value = {**value, "kind": TargetKind(value["kind"])}
    elif hint is AdvanceResult:
        if type(value["status"]) is not str:
            raise ValueError
        value = {**value, "status": AdvanceStatus(value["status"])}
    return hint(**value)


class DurablePayloadConverter(PayloadConverter):
    """Decode exact JSON shapes without the SDK's field dropping or numeric coercion."""

    def to_payloads(self, values: Sequence[Any]) -> list[Payload]:
        if not values:
            return []
        if len(values) == 1:
            value = values[0]
            kind = type(value)
            if kind in _WIRE_FIELDS or kind in (int, type(None)):
                try:
                    raw = value
                    if kind in _WIRE_FIELDS:
                        value.__post_init__()
                        if kind is InspectResult:
                            for target in value.targets:
                                target.__post_init__()
                        raw = asdict(value)
                    data = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
                    # Validate again at the boundary, including manufactured or modified DTOs.
                    if len(data) <= _MAX_PAYLOAD_BYTES:
                        _wire_value(json.loads(data), kind)
                        return [Payload(metadata=_JSON_METADATA, data=data)]
                except (TypeError, ValueError, RecursionError):
                    pass
        raise ValueError("Invalid durable payload.")

    def from_payloads(
        self, payloads: Sequence[Payload], type_hints: list[type] | None = None
    ) -> list[Any]:
        if not payloads and not type_hints:
            return []
        if len(payloads) == 1 and (type_hints is None or len(type_hints) == 1):
            payload = payloads[0]
            if (
                payload.metadata == _JSON_METADATA
                and not payload.external_payloads
                and len(payload.data) <= _MAX_PAYLOAD_BYTES
            ):
                try:
                    raw = json.loads(payload.data.decode("utf-8"), object_pairs_hook=_unique_object)
                    return [_wire_value(raw, type_hints[0] if type_hints else None)]
                except (TypeError, ValueError, RecursionError):
                    pass
        raise ValueError("Invalid durable payload.")


def sanitized_activity_error(error: BaseException) -> BaseException:
    """Return a fresh bounded error to raise after leaving the original handler."""
    if is_cancelled_exception(error):
        return CancelledError(_ACTIVITY_CANCELLED)
    return ApplicationError(
        _ACTIVITY_FAILED,
        type=_ACTIVITY_FAILED,
        non_retryable=isinstance(error, ApplicationError) and error.non_retryable,
        category=ApplicationErrorCategory.BENIGN,
    )


def _application_failure(non_retryable: bool) -> Failure:
    failure = Failure(message=_ACTIVITY_FAILED)
    failure.application_failure_info.type = _ACTIVITY_FAILED
    failure.application_failure_info.non_retryable = non_retryable
    return failure


def _cancelled_failure() -> Failure:
    failure = Failure(message=_ACTIVITY_CANCELLED)
    failure.canceled_failure_info.SetInParent()
    return failure


def _timeout_failure(timeout_type: int) -> Failure:
    failure = Failure(message=_ACTIVITY_TIMED_OUT)
    failure.timeout_failure_info.SetInParent()
    if timeout_type in TimeoutType:
        failure.timeout_failure_info.timeout_type = timeout_type
    return failure


def _activity_failure(retry_state: int) -> Failure:
    failure = Failure(message=_ACTIVITY_FAILED)
    failure.activity_failure_info.SetInParent()
    if retry_state in RetryState:
        failure.activity_failure_info.retry_state = retry_state
    return failure


def _server_failure(non_retryable: bool) -> Failure:
    failure = Failure(message=_ACTIVITY_FAILED)
    failure.server_failure_info.non_retryable = non_retryable
    return failure


def _terminated_failure() -> Failure:
    failure = Failure(message=_ACTIVITY_CANCELLED)
    failure.terminated_failure_info.SetInParent()
    return failure


def _sanitize_failure(failure: Failure) -> Failure:
    match failure.WhichOneof("failure_info"):
        case "application_failure_info":
            return _application_failure(failure.application_failure_info.non_retryable)
        case "timeout_failure_info":
            return _timeout_failure(failure.timeout_failure_info.timeout_type)
        case "canceled_failure_info":
            return _cancelled_failure()
        case "activity_failure_info" | "child_workflow_execution_failure_info" as kind:
            if failure.cause.HasField("canceled_failure_info"):
                return _cancelled_failure()
            return _activity_failure(getattr(failure, kind).retry_state)
        case "server_failure_info":
            return _server_failure(failure.server_failure_info.non_retryable)
        case "terminated_failure_info":
            return _terminated_failure()
        case _:
            return _application_failure(False)


class DurableFailureConverter(DefaultFailureConverter):
    """Discard every raw message, traceback, cause, attribute and payload."""

    def to_failure(
        self, exception: BaseException, payload_converter: PayloadConverter, failure: Failure
    ) -> None:
        if is_cancelled_exception(exception):
            safe = _cancelled_failure()
        elif isinstance(exception, FailureError) and exception.failure is not None:
            safe = _sanitize_failure(exception.failure)
        elif isinstance(exception, (ActivityError, ChildWorkflowError)):
            safe = _activity_failure(exception.retry_state or 0)
        elif isinstance(exception, TemporalTimeoutError):
            safe = _timeout_failure(exception.type or 0)
        elif isinstance(exception, ServerError):
            safe = _server_failure(exception.non_retryable)
        elif isinstance(exception, TerminatedError):
            safe = _terminated_failure()
        else:
            safe = _application_failure(
                isinstance(exception, ApplicationError) and exception.non_retryable
            )
        failure.CopyFrom(safe)

    def from_failure(self, failure: Failure, payload_converter: PayloadConverter) -> BaseException:
        return super().from_failure(_sanitize_failure(failure), payload_converter)


TEMPORAL_DATA_CONVERTER = DataConverter(
    payload_converter_class=DurablePayloadConverter,
    failure_converter_class=DurableFailureConverter,
)


@dataclass(frozen=True, slots=True)
class NamespaceDescription:
    namespace_uuid: str
    retention_seconds: int

    def __post_init__(self) -> None:
        canonical_uuid(self.namespace_uuid)
        bounded_int(self.retention_seconds, 1, MAX_GENERATION)


@dataclass(frozen=True, slots=True)
class WorkflowDescription:
    execution_run_uuid: str
    first_execution_uuid: str
    state: CoordinatorState

    def __post_init__(self) -> None:
        canonical_uuid(self.execution_run_uuid)
        canonical_uuid(self.first_execution_uuid)
        if type(self.state) is not CoordinatorState or self.state not in (
            CoordinatorState.OPEN,
            CoordinatorState.CLOSED,
        ):
            raise ValueError("Invalid durable workflow description.")


def _rpc_deadline(seconds: float) -> timedelta:
    if type(seconds) not in (int, float) or not 0 < seconds <= 2:
        raise ValueError("Invalid Temporal RPC deadline.")
    deadline = timedelta(seconds=seconds)
    if not deadline:
        raise ValueError("Invalid Temporal RPC deadline.")
    return deadline


class TemporalTransport:
    """Use one configured route for bounded SDK operations on the owning loop."""

    def __init__(
        self, route: TemporalRoute, client: Client, *, rpc_timeout_seconds: float = 1
    ) -> None:
        if (
            client.namespace != route.namespace
            or client.service_client.config.target_host != route.address
            or client.data_converter is not TEMPORAL_DATA_CONVERTER
        ):
            raise ValueError("Invalid Temporal transport client.")
        canonical_uuid(client.identity)
        self.route = route
        self.client = client
        self._rpc_timeout = _rpc_deadline(rpc_timeout_seconds)

    @classmethod
    async def connect(
        cls, route: TemporalRoute, *, rpc_timeout_seconds: float = 1
    ) -> "TemporalTransport":
        deadline = _rpc_deadline(rpc_timeout_seconds)
        async with asyncio.timeout(deadline.total_seconds()):
            client = await Client.connect(
                route.address,
                namespace=route.namespace,
                identity=str(uuid4()),
                data_converter=TEMPORAL_DATA_CONVERTER,
            )
        return cls(route, client, rpc_timeout_seconds=rpc_timeout_seconds)

    async def describe_namespace(self) -> NamespaceDescription:
        response = await self.client.workflow_service.describe_namespace(
            DescribeNamespaceRequest(namespace=self.route.namespace), timeout=self._rpc_timeout
        )
        if response.namespace_info.name != self.route.namespace:
            raise ValueError("Invalid Temporal namespace description.")
        return NamespaceDescription(
            response.namespace_info.id, response.config.workflow_execution_retention_ttl.seconds
        )

    async def describe_workflow(
        self, run_uuid: str, *, execution_run_uuid: str | None = None
    ) -> WorkflowDescription | None:
        workflow_id = workflow_id_for(run_uuid)
        run_id = "" if execution_run_uuid is None else canonical_uuid(execution_run_uuid)
        try:
            response = await self.client.workflow_service.describe_workflow_execution(
                DescribeWorkflowExecutionRequest(
                    namespace=self.route.namespace,
                    execution=WorkflowExecution(workflow_id=workflow_id, run_id=run_id),
                ),
                timeout=self._rpc_timeout,
            )
        except RPCError as error:
            if error.status is RPCStatusCode.NOT_FOUND:
                return None
            raise
        info = response.workflow_execution_info
        if (
            info.execution.workflow_id != workflow_id
            or (run_id and info.execution.run_id != run_id)
            or info.type.name != RunWorkflow.__name__
            or info.task_queue != self.route.task_queue
            or info.status not in WorkflowExecutionStatus
        ):
            raise ValueError("Invalid Temporal workflow description.")
        state = (
            CoordinatorState.OPEN
            if info.status == WorkflowExecutionStatus.RUNNING
            else CoordinatorState.CLOSED
        )
        return WorkflowDescription(info.execution.run_id, info.first_run_id, state)

    async def start(self, run_uuid: str) -> None:
        async with asyncio.timeout(self._rpc_timeout.total_seconds()):
            request = StartWorkflowExecutionRequest(
                namespace=self.route.namespace,
                workflow_id=workflow_id_for(run_uuid),
                workflow_type=WorkflowType(name=RunWorkflow.__name__),
                task_queue=TaskQueue(name=self.route.task_queue),
                input=await self.client.data_converter.encode_wrapper([WorkflowInput(run_uuid)]),
                identity=self.client.identity,
                request_id=str(uuid5(UUID(run_uuid), "teamswarm.start")),
                workflow_id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
                workflow_id_reuse_policy=WorkflowIDReusePolicy.REJECT_DUPLICATE,
            )
            # Every resend needs a fresh relay check of the committed SQL start proof.
            await self.client.workflow_service.start_workflow_execution(
                request, retry=False, timeout=self._rpc_timeout
            )

    async def signal(self, run_uuid: str, generation: int) -> None:
        request_id = signal_request_id(run_uuid, generation)
        await self.client.workflow_service.signal_workflow_execution(
            SignalWorkflowExecutionRequest(
                namespace=self.route.namespace,
                workflow_execution=WorkflowExecution(workflow_id=workflow_id_for(run_uuid)),
                signal_name=WAKE_SIGNAL_NAME,
                input=await self.client.data_converter.encode_wrapper([generation]),
                identity=self.client.identity,
                request_id=request_id,
            ),
            retry=False,
            timeout=self._rpc_timeout,
        )
