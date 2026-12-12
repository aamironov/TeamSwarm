"""Versioned durable execution values shared by the workflow, worker and SQL runtime.

Only the wire dataclasses below belong in Temporal payloads. Route, start proof
and activity authority are local inputs and never cross the history boundary.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import IntEnum, StrEnum
from hashlib import sha256
from ipaddress import IPv6Address
from re import fullmatch
from typing import Protocol
from uuid import UUID, uuid5

WIRE_VERSION = 1
MAX_TARGETS = 3
MAX_GENERATION = 2**63 - 1
MAX_REVISION = 2**31 - 1
MAX_RELAY_RETRIES = 255
START_PROOF_SECONDS = 300
MIN_NAMESPACE_RETENTION_SECONDS = 86_400
MAX_CLOCK_SKEW_SECONDS = 30
INSPECT_TIMEOUT_SECONDS = 10
INSPECT_MAX_DELIVERIES = 3
ADVANCE_MAX_DELIVERIES = 2
HEARTBEAT_INTERVAL_SECONDS = 5
HEARTBEAT_TIMEOUT_SECONDS = 30
SHUTDOWN_GRACE_SECONDS = 30
HISTORY_TURN_LIMIT = 128
HISTORY_EVENT_LIMIT = 1024
WAIT_BACKOFF_SECONDS = (1, 2, 4, 8, 16, 30)
RELAY_RETRY_BACKOFF_SECONDS = (1, 2, 3)
INSPECT_ACTIVITY_NAME = "teamswarm.inspect_run"
ADVANCE_ACTIVITY_NAME = "teamswarm.advance_run"
WAKE_SIGNAL_NAME = "wake"


def bounded_int(value: int, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError("Invalid durable integer.")
    return value


def canonical_uuid(value: str) -> str:
    if type(value) is not str or len(value) != 36:
        raise ValueError("Invalid durable UUID.")
    try:
        parsed = UUID(value)
        valid = str(parsed) == value and parsed.int != 0
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("Invalid durable UUID.")
    return value


def workflow_id_for(run_uuid: str) -> str:
    return f"teamswarm-run-{canonical_uuid(run_uuid)}"


def signal_request_id(run_uuid: str, generation: int) -> str:
    bounded_int(generation, 1, MAX_GENERATION)
    return str(uuid5(UUID(canonical_uuid(run_uuid)), f"teamswarm.wake:{generation}"))


def normalize_temporal_address(value: str) -> str:
    if type(value) is not str or not 1 <= len(value) <= 261:
        raise ValueError("Temporal address must be host:port.")
    host, separator, port = value.rpartition(":")
    if not separator or not fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
        raise ValueError("Temporal address must be host:port.")
    if host.startswith("[") and host.endswith("]") and "%" not in host:
        try:
            host = f"[{IPv6Address(host[1:-1]).compressed}]"
        except ValueError:
            raise ValueError("Temporal address must be host:port.") from None
    else:
        host = host.removesuffix(".").lower()
        if not host or len(host) > 253 or any(
            not fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in host.split(".")
        ):
            raise ValueError("Temporal address must be host:port.")
    return f"{host}:{int(port)}"


def validate_route_label(value: str) -> str:
    if type(value) is not str or not fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", value):
        raise ValueError("Invalid Temporal namespace or task queue.")
    return value


@dataclass(frozen=True, slots=True)
class TemporalRoute:
    address: str
    namespace: str
    task_queue: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "address", normalize_temporal_address(self.address))
        validate_route_label(self.namespace)
        validate_route_label(self.task_queue)

    @property
    def fingerprint(self) -> str:
        data = "\0".join(("teamswarm.temporal.v1", self.address, self.namespace, self.task_queue))
        return sha256(data.encode("ascii")).hexdigest()


@dataclass(frozen=True, slots=True)
class StartProof:
    """One namespace observation and the SQL clock read before the first Start."""

    namespace_uuid: str
    retention_seconds: int
    first_start_at: datetime

    def __post_init__(self) -> None:
        canonical_uuid(self.namespace_uuid)
        bounded_int(self.retention_seconds, MIN_NAMESPACE_RETENTION_SECONDS, MAX_GENERATION)
        if self.first_start_at.utcoffset() != timedelta(0):
            raise ValueError("Start proof requires a UTC SQL timestamp.")

    @property
    def deadline(self) -> datetime:
        return self.first_start_at + timedelta(seconds=START_PROOF_SECONDS)

    def permits_absence_retry(
        self, *, now: datetime, namespace_uuid: str, retention_seconds: int
    ) -> bool:
        """Evaluate a positive NOT_FOUND preflight against the original horizon."""
        if now.utcoffset() != timedelta(0):
            raise ValueError("Start proof requires a UTC SQL timestamp.")
        return (
            namespace_uuid == self.namespace_uuid
            and type(retention_seconds) is int
            and self.retention_seconds <= retention_seconds <= MAX_GENERATION
            and self.first_start_at - timedelta(seconds=MAX_CLOCK_SKEW_SECONDS)
            <= now < self.deadline
        )


class StartPhase(StrEnum):
    PENDING = "pending"
    POSSIBLY_SENT = "possibly_sent"
    ACKNOWLEDGED = "acknowledged"
    DRAINED = "drained"
    BLOCKED = "blocked"


class CoordinatorState(StrEnum):
    UNKNOWN = "unknown"
    OPEN = "open"
    CLOSED = "closed"
    MISSING = "missing"


class CleanupPhase(StrEnum):
    NONE = "none"
    PENDING = "pending"
    SETTLED = "settled"
    UNCERTAIN = "uncertain"
    BLOCKED = "blocked"


class TargetKind(StrEnum):
    TASK = "task"
    SNAPSHOT = "snapshot"
    ROLLBACK = "rollback"


class FinalizerPhase(StrEnum):
    PREPARED = "prepared"
    ADMITTED = "admitted"
    SETTLED = "settled"
    UNCERTAIN = "uncertain"


class EffectKind(StrEnum):
    PROVIDER = "provider"
    TOOL = "tool"
    COMMAND = "command"


class EffectPhase(StrEnum):
    PRISTINE = "pristine"
    ADMITTED = "admitted"
    RECORDED = "recorded"
    KNOWN_FAILURE = "known_failure"
    SETTLED = "settled"
    UNCERTAIN = "uncertain"


class DiagnosticCode(StrEnum):
    LOOKUP_UNAVAILABLE = "lookup_unavailable"
    START_UNAVAILABLE = "start_unavailable"
    WAKE_UNAVAILABLE = "wake_unavailable"
    START_OUTCOME_UNPROVEN = "start_outcome_unproven"
    ROUTE_MISMATCH = "route_mismatch"
    CHAIN_MISMATCH = "chain_mismatch"
    COORDINATOR_CLOSED = "coordinator_closed"
    COORDINATOR_MISSING = "coordinator_missing"
    WORKSPACE_UNAVAILABLE = "workspace_unavailable"
    PROVIDER_OUTCOME_UNKNOWN = "provider_outcome_unknown"
    TOOL_OUTCOME_UNKNOWN = "tool_outcome_unknown"
    COMMAND_OUTCOME_UNKNOWN = "command_outcome_unknown"
    CONVERSATION_OUTCOME_UNKNOWN = "conversation_outcome_unknown"
    TASK_COMMIT_UNKNOWN = "task_commit_unknown"
    SNAPSHOT_OUTCOME_UNKNOWN = "snapshot_outcome_unknown"
    ROLLBACK_OUTCOME_UNKNOWN = "rollback_outcome_unknown"
    CLEANUP_REQUIRED = "cleanup_required"
    CLEANUP_FAILED = "cleanup_failed"


class TimeoutClass(IntEnum):
    FINALIZER_5M = 300
    TASK_1H = 3_600
    TASK_2H = 7_200
    TASK_4H = 14_400
    TASK_8H = 28_800
    TASK_24H = 86_400


def task_timeout_class(
    outer_attempt_cap: int, max_tool_calls: int, provider_seconds: int, tool_seconds: int
) -> TimeoutClass:
    largest = TimeoutClass.TASK_24H.value
    bounded_int(outer_attempt_cap, 1, 2)
    bounded_int(max_tool_calls, 0, largest)
    bounded_int(provider_seconds, 1, largest)
    bounded_int(tool_seconds, 1, largest)
    seconds = outer_attempt_cap * (
        (max_tool_calls + 1) * provider_seconds + max_tool_calls * tool_seconds
    ) + TimeoutClass.FINALIZER_5M.value
    for timeout in TimeoutClass:
        if timeout is not TimeoutClass.FINALIZER_5M and seconds <= timeout:
            return timeout
    raise ValueError("Temporal task envelope exceeds 24 hours.")


class InspectStatus(StrEnum):
    READY = "ready"
    WAITING = "waiting"
    APPROVAL = "approval"
    TERMINAL = "terminal"
    BLOCKED = "blocked"


class AdvanceStatus(StrEnum):
    PROGRESSED = "progressed"
    REUSED = "reused"
    STALE = "stale"
    WAITING = "waiting"
    TERMINAL = "terminal"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class WorkflowInput:
    run_uuid: str
    version: int = WIRE_VERSION

    def __post_init__(self) -> None:
        bounded_int(self.version, WIRE_VERSION, WIRE_VERSION)
        canonical_uuid(self.run_uuid)


@dataclass(frozen=True, slots=True)
class InspectRequest:
    run_uuid: str
    first_chain_uuid: str
    version: int = WIRE_VERSION

    def __post_init__(self) -> None:
        bounded_int(self.version, WIRE_VERSION, WIRE_VERSION)
        canonical_uuid(self.run_uuid)
        canonical_uuid(self.first_chain_uuid)


@dataclass(frozen=True, slots=True)
class AdvanceTarget:
    kind: TargetKind
    target_uuid: str
    revision: int
    timeout: TimeoutClass

    def __post_init__(self) -> None:
        canonical_uuid(self.target_uuid)
        bounded_int(self.revision, 1, MAX_REVISION)
        if type(self.kind) is not TargetKind or type(self.timeout) is not TimeoutClass:
            raise ValueError("Invalid durable target.")
        if (self.kind is TargetKind.TASK) == (self.timeout is TimeoutClass.FINALIZER_5M):
            raise ValueError("Invalid durable target timeout.")


@dataclass(frozen=True, slots=True)
class InspectResult:
    status: InspectStatus
    observed_generation: int
    targets: tuple[AdvanceTarget, ...] = ()
    version: int = WIRE_VERSION

    def __post_init__(self) -> None:
        bounded_int(self.version, WIRE_VERSION, WIRE_VERSION)
        bounded_int(self.observed_generation, 0, MAX_GENERATION)
        if type(self.status) is not InspectStatus or type(self.targets) is not tuple:
            raise ValueError("Invalid durable inspection.")
        if len(self.targets) > MAX_TARGETS or (self.status is InspectStatus.READY) != bool(
            self.targets
        ):
            raise ValueError("Invalid durable inspection targets.")
        if any(type(target) is not AdvanceTarget for target in self.targets):
            raise ValueError("Invalid durable inspection targets.")
        if len(self.targets) > 1 and any(
            target.kind is not TargetKind.TASK for target in self.targets
        ):
            raise ValueError("A finalizer target requires an exclusive turn.")
        if len({target.target_uuid for target in self.targets}) != len(self.targets):
            raise ValueError("Duplicate durable targets.")


@dataclass(frozen=True, slots=True)
class AdvanceRequest:
    run_uuid: str
    first_chain_uuid: str
    kind: TargetKind
    target_uuid: str
    revision: int
    version: int = WIRE_VERSION

    def __post_init__(self) -> None:
        bounded_int(self.version, WIRE_VERSION, WIRE_VERSION)
        canonical_uuid(self.run_uuid)
        canonical_uuid(self.first_chain_uuid)
        canonical_uuid(self.target_uuid)
        bounded_int(self.revision, 1, MAX_REVISION)
        if type(self.kind) is not TargetKind:
            raise ValueError("Invalid durable target.")


@dataclass(frozen=True, slots=True)
class AdvanceResult:
    status: AdvanceStatus
    version: int = WIRE_VERSION

    def __post_init__(self) -> None:
        bounded_int(self.version, WIRE_VERSION, WIRE_VERSION)
        if type(self.status) is not AdvanceStatus:
            raise ValueError("Invalid durable advancement.")


@dataclass(frozen=True, slots=True)
class ActivityAuthority:
    """Trusted worker-local SDK facts. Validate SQL route/chain again under lock."""

    route: TemporalRoute
    workflow_namespace: str
    task_queue: str
    workflow_id: str
    execution_run_uuid: str
    delivery_uuid: str
    verified_first_execution_uuid: str | None = None

    def __post_init__(self) -> None:
        canonical_uuid(self.execution_run_uuid)
        canonical_uuid(self.delivery_uuid)
        if self.verified_first_execution_uuid is not None:
            canonical_uuid(self.verified_first_execution_uuid)
        expected_route = (self.route.namespace, self.route.task_queue)
        if (self.workflow_namespace, self.task_queue) != expected_route:
            raise ValueError("Invalid durable activity route.")
        run_uuid = self.workflow_id.removeprefix("teamswarm-run-")
        if self.workflow_id != workflow_id_for(run_uuid):
            raise ValueError("Invalid durable activity workflow.")

    def matches_run(self, run_uuid: str) -> bool:
        return self.workflow_id == workflow_id_for(run_uuid)

    def proves_first_chain(self, first_chain_uuid: str) -> bool:
        """Require a server-verified first execution before latching the chain."""
        return self.verified_first_execution_uuid == canonical_uuid(first_chain_uuid)


class DurableRuntimePort(Protocol):
    async def inspect_run(
        self, request: InspectRequest, *, authority: ActivityAuthority
    ) -> InspectResult: ...

    async def advance_run(
        self,
        request: AdvanceRequest,
        *,
        authority: ActivityAuthority,
        admission_open: Callable[[], bool],
    ) -> AdvanceResult: ...
