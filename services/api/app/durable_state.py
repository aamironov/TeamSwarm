"""Short SQL transitions for the durable runtime and relay.

Session-owned mutations take the existing run lock first. The scheduler may
take its gate before that lock. Registration-only relay operations never take
either lock after locking a registration. All external work happens elsewhere.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from uuid import uuid4

from sqlalchemy import exists, func, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from services.worker.durable_contracts import (
    MAX_GENERATION,
    MAX_RELAY_RETRIES,
    MAX_REVISION,
    RELAY_RETRY_BACKOFF_SECONDS,
    ActivityAuthority,
    CleanupPhase,
    CoordinatorState,
    DiagnosticCode,
    EffectKind,
    EffectPhase,
    FinalizerPhase,
    StartPhase,
    StartProof,
    TargetKind,
    TemporalRoute,
    bounded_int,
    canonical_uuid,
    workflow_id_for,
)

from .models import (
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    TemporalTaskAttemptRecord,
    ToolCallRecord,
    TraceEventRecord,
    VersionRecord,
)
from .queue_scheduler import transaction_gate

SessionFactory = Callable[[], AsyncSession]
TERMINAL_RUN_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
ACTIVE_RUN_STATUSES = frozenset({"pending", "running"})
_ACTIVE_CLEANUP = frozenset({CleanupPhase.PENDING, CleanupPhase.UNCERTAIN, CleanupPhase.BLOCKED})
_RELAY_BLOCK_EVENT = "durable_execution_blocked"
_RELAY_BLOCK_CODES = (DiagnosticCode.START_OUTCOME_UNPROVEN, DiagnosticCode.CHAIN_MISMATCH)


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


async def sql_now(session: AsyncSession) -> datetime:
    """Read wall time after acquiring locks. PostgreSQL now() is transaction time."""
    if session.bind.dialect.name == "sqlite":
        value = await session.scalar(select(func.strftime("%Y-%m-%d %H:%M:%f", "now")))
        return datetime.fromisoformat(value).replace(tzinfo=UTC)
    return _utc(await session.scalar(select(func.clock_timestamp())))


def _expires(now: datetime, seconds: float) -> datetime:
    expiration = now + timedelta(seconds=seconds)
    if expiration <= now:
        raise ValueError("Expected a positive durable lease interval.")
    return expiration


def _alive(expiry: datetime | None, now: datetime) -> bool:
    return expiry is not None and _utc(expiry) > now


def register_run(
    session: AsyncSession, run_id: str, route: TemporalRoute
) -> TemporalRunRecord:
    """Insert only with new graph admission, inside the scheduler transaction."""
    row = TemporalRunRecord(
        run_id=run_id, route_fingerprint=route.fingerprint, workflow_id=workflow_id_for(run_id)
    )
    session.add(row)
    return row


async def lock_registration(
    session: AsyncSession, run_id: str
) -> TemporalRunRecord | None:
    """Lock/reload after the run lock. A missing row means immutable local ownership."""
    return await session.get(
        TemporalRunRecord, run_id, populate_existing=True, with_for_update=True
    )


def authorize_activity(
    row: TemporalRunRecord | None,
    authority: ActivityAuthority,
    first_chain_uuid: str,
    *,
    verified_namespace_uuid: str | None = None,
    reconcile_seconds: float = 30,
    now: datetime | None = None,
) -> bool:
    """Match route and immutable first execution under the registration lock.

    Latching requires committed start proof and trusted server observations of
    the execution and namespace UUID. A positive proof resolves blocked ambiguity.
    Supply SQL time when this call can latch to schedule the periodic sweep.
    """
    canonical_uuid(first_chain_uuid)
    if (
        row is None
        or row.start_phase == StartPhase.DRAINED
        or row.route_fingerprint != authority.route.fingerprint
        or row.workflow_id != authority.workflow_id
        or not authority.matches_run(row.run_id)
    ):
        return False
    if (
        verified_namespace_uuid is not None
        and row.namespace_uuid != canonical_uuid(verified_namespace_uuid)
    ):
        return False
    if (
        authority.verified_first_execution_uuid is not None
        and not authority.proves_first_chain(first_chain_uuid)
    ):
        return False
    if row.first_chain_uuid is not None:
        return row.first_chain_uuid == first_chain_uuid
    if verified_namespace_uuid is None or not authority.proves_first_chain(first_chain_uuid):
        return False
    if now is None:
        raise ValueError("Latching an execution chain requires SQL time.")
    row.first_chain_uuid = first_chain_uuid
    row.start_phase = StartPhase.ACKNOWLEDGED
    row.coordinator_state = CoordinatorState.OPEN
    row.reconcile_due_at = _expires(now, reconcile_seconds)
    if row.desired_generation == row.delivered_generation:
        row.dispatch_due_at = None
    return True


def request_wake(row: TemporalRunRecord, now: datetime) -> int:
    """Co-commit one actual application decision with its next wake generation."""
    if row.start_phase == StartPhase.DRAINED:
        raise ValueError("A drained temporal run cannot accept a wake decision.")
    row.desired_generation = bounded_int(row.desired_generation + 1, 1, MAX_GENERATION)
    if row.start_phase == StartPhase.BLOCKED:
        row.dispatch_due_at = None
        if row.reconcile_due_at is None or _utc(row.reconcile_due_at) > now:
            row.reconcile_due_at = now
    else:
        _due_now(row, now)
    return row.desired_generation


def observe_generation(row: TemporalRunRecord) -> int:
    """Record the generation seen by inspection while holding its run/registration locks."""
    row.observed_generation = row.desired_generation
    return row.observed_generation


def _due_now(row: TemporalRunRecord, now: datetime) -> None:
    if row.dispatch_due_at is None or _utc(row.dispatch_due_at) > now:
        row.dispatch_due_at = now


class RelayQueue(StrEnum):
    DISPATCH = "dispatch"
    RECONCILE = "reconcile"


_DUE_COLUMNS = {
    RelayQueue.DISPATCH: TemporalRunRecord.dispatch_due_at,
    RelayQueue.RECONCILE: TemporalRunRecord.reconcile_due_at,
}


@dataclass(frozen=True, slots=True)
class RelayReservation:
    run_id: str
    route_fingerprint: str
    workflow_id: str
    token: str
    expires_at: datetime
    queue: RelayQueue
    generation: int
    delivered_generation: int
    start_phase: StartPhase
    coordinator_state: CoordinatorState
    namespace_uuid: str | None
    first_chain_uuid: str | None
    start_proof: StartProof | None


def _proof(row: TemporalRunRecord) -> StartProof | None:
    if row.first_start_at is None:
        return None
    return StartProof(row.namespace_uuid, row.namespace_retention_seconds, _utc(row.first_start_at))


def _diag(row: TemporalRunRecord, code: DiagnosticCode, now: datetime) -> None:
    if type(code) is not DiagnosticCode:
        raise ValueError("Expected a bounded durable diagnostic code.")
    row.diagnostic_code = code
    row.diagnostic_at = now


def _clear_relay(row: TemporalRunRecord) -> None:
    row.relay_token = None
    row.relay_expires_at = None


async def _active_relay_block(session: AsyncSession, run_id: str) -> TraceEventRecord | None:
    return await session.scalar(select(TraceEventRecord).where(
        TraceEventRecord.run_id == run_id,
        TraceEventRecord.kind == _RELAY_BLOCK_EVENT,
        TraceEventRecord.metadata_json["source"].as_string() == "relay",
        TraceEventRecord.metadata_json["recovered"].as_boolean().is_not(True),
    ))


def _add_relay_block(session: AsyncSession, row: TemporalRunRecord) -> None:
    session.add(TraceEventRecord(
        run_id=row.run_id,
        kind=_RELAY_BLOCK_EVENT,
        message="Durable workflow dispatch is blocked.",
        metadata_json={"code": row.diagnostic_code, "source": "relay"},
        created_at=row.diagnostic_at,
    ))


async def sync_relay_block_trace(session: AsyncSession, row: TemporalRunRecord) -> bool:
    """Stage a relay block or its proven recovery under run then registration locks.

    The caller owns the commit. Only a matching ACKNOWLEDGED/OPEN observation
    ends the episode. Workspace and cleanup events may share the same kind.
    """
    if row.start_phase == StartPhase.BLOCKED and row.diagnostic_code in _RELAY_BLOCK_CODES:
        if await _active_relay_block(session, row.run_id) is not None:
            return False
        _add_relay_block(session, row)
        return True
    if (
        row.start_phase == StartPhase.ACKNOWLEDGED
        and row.coordinator_state == CoordinatorState.OPEN
        and (event := await _active_relay_block(session, row.run_id)) is not None
    ):
        event.metadata_json = {**event.metadata_json, "recovered": True}
        return True
    return False


async def stage_relay_block(
    session: AsyncSession,
    row: TemporalRunRecord,
    code: DiagnosticCode,
    now: datetime,
    *,
    reconcile_seconds: float,
) -> None:
    """Stage a proven contradiction and its audit under run then registration locks."""
    if code not in _RELAY_BLOCK_CODES:
        raise ValueError("Expected a relay block diagnostic code.")
    active = await _active_relay_block(session, row.run_id)
    _diag(row, code, now)
    row.start_phase = StartPhase.BLOCKED
    row.dispatch_due_at = None
    row.reconcile_due_at = _expires(now, reconcile_seconds)
    if active is None:
        _add_relay_block(session, row)


class WorkState(StrEnum):
    LIVE = "live"
    PUBLISHED = "published"
    ELIGIBLE = "eligible"
    EXHAUSTED = "exhausted"
    STALE = "stale"
    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class TaskClaim:
    run_id: str
    queue_item_id: str
    revision: int
    owner: str
    epoch: int
    attempt_cap: int


@dataclass(frozen=True, slots=True)
class TaskEffect:
    claim: TaskClaim
    outer: int
    inner: int
    kind: EffectKind


@dataclass(slots=True)
class TaskRows:
    run: RunRecord
    registration: TemporalRunRecord
    item: QueueItemRecord
    task: TaskRecord
    attempt: TemporalTaskAttemptRecord | None


async def lock_task(
    session: AsyncSession,
    run: RunRecord,
    registration: TemporalRunRecord,
    queue_item_id: str,
) -> TaskRows | None:
    """Reload the exact named task under an already held run/registration lock."""
    if registration.run_id != run.id:
        return None
    item = await session.get(QueueItemRecord, canonical_uuid(queue_item_id), populate_existing=True)
    if item is None or item.run_id != run.id:
        return None
    task = await session.get(TaskRecord, item.task_id, populate_existing=True)
    if task is None or task.run_id != run.id:
        return None
    attempt = await session.get(TemporalTaskAttemptRecord, item.id, populate_existing=True)
    return TaskRows(run, registration, item, task, attempt)


def classify_task(rows: TaskRows, now: datetime) -> WorkState:
    """Live SQL owner first, then publications, then provable absence of effects."""
    attempt = rows.attempt
    if attempt is not None and _alive(attempt.owner_expires_at, now):
        return WorkState.LIVE
    if rows.task.status in {"succeeded", "failed"} or (
        attempt is not None and attempt.effect_phase == EffectPhase.SETTLED
    ):
        return WorkState.PUBLISHED
    if attempt is not None and (
        attempt.uncheckpointed_work
        or attempt.effect_phase in {EffectPhase.ADMITTED, EffectPhase.UNCERTAIN}
    ):
        return WorkState.UNCERTAIN
    if rows.run.status not in ACTIVE_RUN_STATUSES or rows.registration.uncertainty_code is not None:
        return WorkState.STALE
    if attempt is None or attempt.effect_phase == EffectPhase.PRISTINE:
        return WorkState.ELIGIBLE
    if attempt.effect_phase == EffectPhase.KNOWN_FAILURE:
        if attempt.outer_attempt < attempt.attempt_cap:
            return WorkState.ELIGIBLE
        return WorkState.EXHAUSTED
    return WorkState.UNCERTAIN


async def claim_task(
    session: AsyncSession,
    rows: TaskRows,
    *,
    revision: int,
    owner: str,
    attempt_cap: int,
    now: datetime,
    lease_seconds: float,
    admission_open: Callable[[], bool],
) -> TaskClaim | None:
    """Install the attempt owner after the caller qualifies this task via the scheduler.

    The caller updates the queue and public task in this same transaction. This
    helper does not override dependency, workspace, grant or shared-capacity policy.
    """
    canonical_uuid(owner)
    bounded_int(revision, 1, MAX_REVISION)
    bounded_int(attempt_cap, 1, 2)
    if not admission_open() or rows.task.workflow_revision != revision:
        return None
    if rows.task.status != "pending" or rows.item.status != "queued":
        return None
    if rows.registration.finalizer_phase in {FinalizerPhase.PREPARED, FinalizerPhase.ADMITTED}:
        return None
    if classify_task(rows, now) != WorkState.ELIGIBLE:
        return None
    attempt = rows.attempt
    if attempt is None:
        attempt = TemporalTaskAttemptRecord(queue_item_id=rows.item.id, attempt_cap=attempt_cap)
        session.add(attempt)
        rows.attempt = attempt
        attempt.claim_epoch = 0
    attempt.claim_epoch = bounded_int(attempt.claim_epoch + 1, 1, MAX_GENERATION)
    attempt.owner = owner
    attempt.owner_expires_at = _expires(now, lease_seconds)
    await session.flush()
    return TaskClaim(
        rows.run.id, rows.item.id, revision, owner, attempt.claim_epoch, attempt.attempt_cap
    )


def _matches_task(rows: TaskRows, claim: TaskClaim) -> bool:
    attempt = rows.attempt
    return (
        attempt is not None
        and rows.run.id == claim.run_id
        and rows.item.id == claim.queue_item_id
        and rows.task.workflow_revision == claim.revision
        and attempt.owner == claim.owner
        and attempt.claim_epoch == claim.epoch
        and attempt.attempt_cap == claim.attempt_cap
    )


def task_can_continue(rows: TaskRows, claim: TaskClaim, now: datetime) -> bool:
    return (
        _matches_task(rows, claim)
        and rows.run.status in ACTIVE_RUN_STATUSES
        and rows.registration.uncertainty_code is None
        and rows.task.status == "running"
        and rows.item.status == "claimed"
        and rows.item.worker_id == claim.owner
        and _alive(rows.item.lease_expires_at, now)
        and _alive(rows.attempt.owner_expires_at, now)
    )


def _matches_effect(rows: TaskRows, effect: TaskEffect) -> bool:
    return (
        _matches_task(rows, effect.claim)
        and rows.attempt.outer_attempt == effect.outer
        and rows.attempt.inner_step == effect.inner
        and rows.attempt.effect_kind == effect.kind
    )


def record_task_effect(rows: TaskRows, effect: TaskEffect) -> bool:
    """Co-commit an exact marker's known outcome with its application evidence.

    Late receipts only record evidence. A terminal/expired owner still cannot
    publish or admit more work. Retain the intermediate conversation guard.
    """
    if not _matches_effect(rows, effect) or rows.attempt.effect_phase not in {
        EffectPhase.ADMITTED, EffectPhase.UNCERTAIN,
    }:
        return False
    rows.attempt.effect_phase = EffectPhase.RECORDED
    return True


def record_known_failure(rows: TaskRows, claim: TaskClaim, outer: int, now: datetime) -> bool:
    """Record explicitly proven clean failure before fallback, using one outer ordinal."""
    if not task_can_continue(rows, claim, now) or outer < 1 or rows.attempt.outer_attempt != outer:
        return False
    attempt = rows.attempt
    pristine = attempt.inner_step == 0 and attempt.effect_phase == EffectPhase.PRISTINE
    known_response = (
        attempt.inner_step == 1
        and attempt.effect_kind == EffectKind.PROVIDER
        and attempt.effect_phase == EffectPhase.RECORDED
    )
    if not (pristine or known_response):
        return False
    attempt.effect_phase = EffectPhase.KNOWN_FAILURE
    attempt.uncheckpointed_work = False
    return True


def settle_task(rows: TaskRows, claim: TaskClaim, now: datetime) -> bool:
    """Fence before staging authoritative task publication in this same transaction."""
    if not task_can_continue(rows, claim, now):
        return False
    attempt = rows.attempt
    if attempt.effect_phase in {EffectPhase.ADMITTED, EffectPhase.UNCERTAIN, EffectPhase.SETTLED}:
        return False
    attempt.effect_phase = EffectPhase.SETTLED
    attempt.uncheckpointed_work = False
    attempt.owner = None
    attempt.owner_expires_at = None
    return True


def release_task(rows: TaskRows, claim: TaskClaim, now: datetime) -> bool:
    """Release only a live clean claim when the caller requeues it atomically."""
    if not task_can_continue(rows, claim, now) or rows.attempt.uncheckpointed_work:
        return False
    if rows.attempt.effect_phase not in {EffectPhase.PRISTINE, EffectPhase.KNOWN_FAILURE}:
        return False
    rows.attempt.owner = None
    rows.attempt.owner_expires_at = None
    return True


def settle_exhausted_task(rows: TaskRows, now: datetime) -> bool:
    """Fence an expired known failure before publishing exhausted policy in SQL."""
    if classify_task(rows, now) != WorkState.EXHAUSTED:
        return False
    rows.attempt.effect_phase = EffectPhase.SETTLED
    rows.attempt.owner = None
    rows.attempt.owner_expires_at = None
    return True


def mark_uncertain(
    session: AsyncSession,
    run: RunRecord,
    row: TemporalRunRecord,
    code: DiagnosticCode,
    now: datetime,
) -> bool:
    """Record one fixed uncertainty and fence new work under the run lock."""
    if row.run_id != run.id or row.uncertainty_code is not None:
        return False
    _diag(row, code, now)
    row.uncertainty_code = code
    row.uncertainty_at = now
    if row.cleanup_phase == CleanupPhase.PENDING:
        row.cleanup_phase = CleanupPhase.UNCERTAIN
    if run.status not in TERMINAL_RUN_STATUSES:
        run.status = "failed"
        run.error = code.value
    if row.start_phase != StartPhase.DRAINED:
        request_wake(row, now)
    session.add(TraceEventRecord(
        run_id=run.id,
        kind="durable_execution_uncertain",
        message="An external operation requires operator follow-up.",
        metadata_json={"code": code.value},
    ))
    return True


_UNKNOWN_EFFECT = {
    EffectKind.PROVIDER: DiagnosticCode.PROVIDER_OUTCOME_UNKNOWN,
    EffectKind.TOOL: DiagnosticCode.TOOL_OUTCOME_UNKNOWN,
    EffectKind.COMMAND: DiagnosticCode.COMMAND_OUTCOME_UNKNOWN,
}


def mark_task_uncertain(
    session: AsyncSession,
    rows: TaskRows,
    now: datetime,
    *,
    effect: TaskEffect | None = None,
) -> bool:
    """Classify an expired task or an exact owner's explicitly ambiguous result."""
    attempt = rows.attempt
    if attempt is None or attempt.effect_phase == EffectPhase.UNCERTAIN:
        return False
    if effect is None:
        if classify_task(rows, now) != WorkState.UNCERTAIN:
            return False
    elif not _matches_effect(rows, effect) or attempt.effect_phase != EffectPhase.ADMITTED:
        return False
    if attempt.effect_phase == EffectPhase.ADMITTED:
        code = _UNKNOWN_EFFECT[attempt.effect_kind]
    else:
        code = DiagnosticCode.CONVERSATION_OUTCOME_UNKNOWN
    attempt.uncheckpointed_work = True
    marked = mark_uncertain(session, rows.run, rows.registration, code, now)
    if attempt.effect_phase == EffectPhase.RECORDED:
        # Preserve the receipt even when the surrounding conversation was abandoned.
        return marked
    attempt.effect_phase = EffectPhase.UNCERTAIN
    return True


@dataclass(frozen=True, slots=True)
class FinalizerTarget:
    kind: TargetKind
    target_uuid: str
    revision: int

    def __post_init__(self) -> None:
        if type(self.kind) is not TargetKind or self.kind == TargetKind.TASK:
            raise ValueError("Expected a snapshot or rollback target.")
        canonical_uuid(self.target_uuid)
        bounded_int(self.revision, 1, MAX_REVISION)


@dataclass(frozen=True, slots=True)
class FinalizerClaim:
    run_id: str
    target: FinalizerTarget
    owner: str
    epoch: int


def current_finalizer(row: TemporalRunRecord) -> FinalizerTarget | None:
    if row.finalizer_kind is None:
        return None
    return FinalizerTarget(
        TargetKind(row.finalizer_kind), row.finalizer_target_uuid, row.finalizer_revision
    )


def prepare_finalizer(row: TemporalRunRecord, target: FinalizerTarget) -> bool:
    """Prepare one immutable target before the caller depends on its outcome."""
    if row.uncertainty_code is not None or row.start_phase == StartPhase.DRAINED:
        return False
    if row.finalizer_phase is not None:
        return current_finalizer(row) == target
    row.finalizer_kind = target.kind
    row.finalizer_target_uuid = target.target_uuid
    row.finalizer_revision = target.revision
    row.finalizer_phase = FinalizerPhase.PREPARED
    return True


def classify_finalizer(
    row: TemporalRunRecord, target: FinalizerTarget, now: datetime
) -> WorkState:
    if current_finalizer(row) != target:
        return WorkState.STALE
    if _alive(row.finalizer_expires_at, now):
        return WorkState.LIVE
    if row.finalizer_phase == FinalizerPhase.SETTLED:
        return WorkState.PUBLISHED
    if row.finalizer_phase in {FinalizerPhase.UNCERTAIN, FinalizerPhase.ADMITTED}:
        return WorkState.UNCERTAIN
    return WorkState.ELIGIBLE


async def _attempt_exists(session: AsyncSession, run_id: str, *conditions) -> bool:
    evidence = select(1).select_from(TemporalTaskAttemptRecord).join(QueueItemRecord).where(
        QueueItemRecord.run_id == run_id, *conditions
    )
    return bool(await session.scalar(select(evidence.exists())))


async def live_owner_exists(
    session: AsyncSession, row: TemporalRunRecord, now: datetime
) -> bool:
    """Use durable owner evidence, including owners on publicly cancelled work."""
    return _alive(row.finalizer_expires_at, now) or await _attempt_exists(
        session, row.run_id, TemporalTaskAttemptRecord.owner_expires_at > now
    )


async def unresolved_task_effect_exists(session: AsyncSession, run_id: str) -> bool:
    return await _attempt_exists(
        session,
        run_id,
        or_(
            TemporalTaskAttemptRecord.uncheckpointed_work,
            TemporalTaskAttemptRecord.effect_phase.in_(
                (EffectPhase.ADMITTED, EffectPhase.UNCERTAIN)
            ),
        ),
    )


def _finalizer_allowed(run: RunRecord, row: TemporalRunRecord, target: FinalizerTarget) -> bool:
    if (
        row.run_id != run.id
        or row.uncertainty_code is not None
        or row.start_phase == StartPhase.DRAINED
    ):
        return False
    if target.kind == TargetKind.ROLLBACK:
        return run.status in TERMINAL_RUN_STATUSES and row.cleanup_phase == CleanupPhase.PENDING
    return run.status in ACTIVE_RUN_STATUSES


async def _rollback_ready(session: AsyncSession, claim: FinalizerClaim) -> bool:
    if claim.target.kind != TargetKind.ROLLBACK:
        return True
    receipt = await session.get(ToolCallRecord, claim.target.target_uuid, populate_existing=True)
    return (
        receipt is not None
        and receipt.run_id == claim.run_id
        and receipt.side_effect
        and receipt.status == "succeeded"
        and receipt.rollback_status == "pending"
    )


async def claim_finalizer(
    session: AsyncSession,
    run: RunRecord,
    row: TemporalRunRecord,
    target: FinalizerTarget,
    *,
    owner: str,
    now: datetime,
    lease_seconds: float,
    admission_open: Callable[[], bool],
) -> FinalizerClaim | None:
    canonical_uuid(owner)
    if (
        classify_finalizer(row, target, now) != WorkState.ELIGIBLE
        or not _finalizer_allowed(run, row, target)
        or await live_owner_exists(session, row, now)
        or await unresolved_task_effect_exists(session, run.id)
        or not admission_open()
    ):
        return None
    row.finalizer_epoch = bounded_int(row.finalizer_epoch + 1, 1, MAX_GENERATION)
    row.finalizer_owner = owner
    row.finalizer_expires_at = _expires(now, lease_seconds)
    return FinalizerClaim(run.id, target, owner, row.finalizer_epoch)


def _matches_finalizer(row: TemporalRunRecord, claim: FinalizerClaim) -> bool:
    return (
        row.run_id == claim.run_id
        and current_finalizer(row) == claim.target
        and row.finalizer_owner == claim.owner
        and row.finalizer_epoch == claim.epoch
    )


async def finalizer_receipt(
    session: AsyncSession, row: TemporalRunRecord, target: FinalizerTarget
) -> VersionRecord | ToolCallRecord | None:
    """Read the matching definitive receipt from a settled, still-current slot."""
    if (
        current_finalizer(row) != target
        or row.finalizer_phase != FinalizerPhase.SETTLED
        or row.finalizer_receipt_id is None
    ):
        return None
    return await _lookup_finalizer_receipt(session, row, target, row.finalizer_receipt_id)


async def _lookup_finalizer_receipt(
    session: AsyncSession, row: TemporalRunRecord, target: FinalizerTarget, receipt_id: str
) -> VersionRecord | ToolCallRecord | None:
    if receipt_id != target.target_uuid:
        return None
    await session.flush()
    if target.kind == TargetKind.ROLLBACK:
        receipt = await session.get(ToolCallRecord, receipt_id, populate_existing=True)
        if (
            receipt is None
            or not receipt.side_effect
            or receipt.status != "succeeded"
            or receipt.rollback_status not in {"succeeded", "conflict", "failed"}
        ):
            return None
    else:
        receipt = await session.get(VersionRecord, receipt_id, populate_existing=True)
        if (
            receipt is None
            or receipt.cycle != target.revision
            or receipt.status not in {"created", "unchanged", "unavailable", "failed"}
        ):
            return None
    return receipt if receipt.run_id == row.run_id else None


async def record_finalizer_receipt(
    session: AsyncSession,
    run: RunRecord,
    row: TemporalRunRecord,
    claim: FinalizerClaim,
    receipt_id: str,
    now: datetime,
) -> bool:
    """Co-commit the exact slot with its staged receipt, including late evidence."""
    if (
        run.id != row.run_id
        or not _matches_finalizer(row, claim)
        or row.finalizer_phase not in {FinalizerPhase.ADMITTED, FinalizerPhase.UNCERTAIN}
        or await _lookup_finalizer_receipt(
            session, row, claim.target, canonical_uuid(receipt_id)
        ) is None
    ):
        return False
    row.finalizer_receipt_id = receipt_id
    row.finalizer_phase = FinalizerPhase.SETTLED
    row.finalizer_owner = None
    row.finalizer_expires_at = None
    if claim.target.kind == TargetKind.SNAPSHOT and run.status in TERMINAL_RUN_STATUSES:
        if row.cleanup_phase != CleanupPhase.UNCERTAIN:
            row.cleanup_phase = CleanupPhase.BLOCKED
        _diag(row, DiagnosticCode.CLEANUP_REQUIRED, now)
    return True


def consume_finalizer(
    row: TemporalRunRecord, target: FinalizerTarget, receipt_id: str
) -> bool:
    """Clear a matched settled slot alongside the caller's original SQL transition."""
    if (
        current_finalizer(row) != target
        or row.finalizer_phase != FinalizerPhase.SETTLED
        or row.finalizer_receipt_id != canonical_uuid(receipt_id)
    ):
        return False
    _clear_finalizer(row)
    return True


def discard_prepared_finalizer(row: TemporalRunRecord, target: FinalizerTarget) -> bool:
    """Cancel a still-unadmitted target without destroying an admitted owner's evidence."""
    if current_finalizer(row) != target or row.finalizer_phase != FinalizerPhase.PREPARED:
        return False
    _clear_finalizer(row)
    return True


def _clear_finalizer(row: TemporalRunRecord) -> None:
    row.finalizer_kind = row.finalizer_target_uuid = row.finalizer_revision = None
    row.finalizer_phase = row.finalizer_receipt_id = None
    row.finalizer_owner = row.finalizer_expires_at = None


def mark_finalizer_uncertain(
    session: AsyncSession,
    run: RunRecord,
    row: TemporalRunRecord,
    target: FinalizerTarget,
    now: datetime,
    *,
    claim: FinalizerClaim | None = None,
) -> bool:
    if current_finalizer(row) != target or row.finalizer_phase != FinalizerPhase.ADMITTED:
        return False
    if claim is None:
        if _alive(row.finalizer_expires_at, now):
            return False
    elif claim.target != target or not _matches_finalizer(row, claim):
        return False
    row.finalizer_phase = FinalizerPhase.UNCERTAIN
    row.cleanup_phase = CleanupPhase.UNCERTAIN
    code = (
        DiagnosticCode.SNAPSHOT_OUTCOME_UNKNOWN
        if target.kind == TargetKind.SNAPSHOT
        else DiagnosticCode.ROLLBACK_OUTCOME_UNKNOWN
    )
    mark_uncertain(session, run, row, code, now)
    return True


class DurableState:
    """Injected-factory operations that commit before returning to their callers."""

    def __init__(self, factory: SessionFactory):
        self.factory = factory

    async def attest_activity_chain(
        self,
        authority: ActivityAuthority,
        first_chain_uuid: str,
        namespace_uuid: str,
        *,
        reconcile_seconds: float = 30,
    ) -> bool:
        """Commit the activity boundary's fresh namespace and execution attestation."""
        run_id = authority.workflow_id.removeprefix("teamswarm-run-")
        async with self._run(run_id) as (session, _, row):
            first_latch = row is not None and row.first_chain_uuid is None
            if not authorize_activity(
                row, authority, first_chain_uuid, verified_namespace_uuid=namespace_uuid,
                reconcile_seconds=reconcile_seconds, now=await sql_now(session),
            ):
                return False
            if first_latch:
                await sync_relay_block_trace(session, row)
            await session.commit()
            return True

    @asynccontextmanager
    async def _run(
        self, run_id: str
    ) -> AsyncIterator[tuple[AsyncSession, RunRecord | None, TemporalRunRecord | None]]:
        async with self.factory() as session:
            await transaction_gate(session, canonical_uuid(run_id))
            run = await session.get(RunRecord, run_id)
            row = await lock_registration(session, run_id) if run is not None else None
            yield session, run, row

    @asynccontextmanager
    async def _task(self, claim: TaskClaim) -> AsyncIterator[tuple[AsyncSession, TaskRows | None]]:
        async with self._run(claim.run_id) as (session, run, row):
            rows = None
            if run is not None and row is not None:
                rows = await lock_task(session, run, row, claim.queue_item_id)
            yield session, rows

    async def reserve_relay(
        self, route: TemporalRoute, queue: RelayQueue, *, limit: int, lease_seconds: float
    ) -> tuple[RelayReservation, ...]:
        """Reserve up to the caller's available RPC slots in indexed, fair due order."""
        bounded_int(limit, 0, 32)
        if limit == 0:
            return ()
        due = _DUE_COLUMNS[queue]
        async with self.factory() as session:
            await self._relay_writer_gate(session)
            now = await sql_now(session)
            rows = (await session.scalars(
                select(TemporalRunRecord)
                .where(
                    TemporalRunRecord.route_fingerprint == route.fingerprint,
                    TemporalRunRecord.start_phase != StartPhase.DRAINED,
                    due <= now,
                    or_(
                        TemporalRunRecord.relay_expires_at.is_(None),
                        TemporalRunRecord.relay_expires_at <= now,
                    ),
                )
                .order_by(due, TemporalRunRecord.run_id)
                .limit(limit)
                .with_for_update(skip_locked=True)
            )).all()
            expiration = _expires(await sql_now(session), lease_seconds)
            reservations = []
            for row in rows:
                row.relay_token = str(uuid4())
                row.relay_expires_at = expiration
                reservations.append(RelayReservation(
                    row.run_id, row.route_fingerprint, row.workflow_id, row.relay_token,
                    expiration, queue, row.desired_generation, row.delivered_generation,
                    StartPhase(row.start_phase), CoordinatorState(row.coordinator_state),
                    row.namespace_uuid, row.first_chain_uuid, _proof(row),
                ))
            await session.commit()
            return tuple(reservations)

    @staticmethod
    async def _relay_writer_gate(session: AsyncSession) -> None:
        if session.bind.dialect.name == "sqlite":
            # PostgreSQL locks registrations independently of the scheduler.
            await session.execute(text("BEGIN IMMEDIATE"))

    @staticmethod
    async def _relay_row(
        session: AsyncSession, reservation: RelayReservation
    ) -> tuple[TemporalRunRecord | None, datetime]:
        row = await lock_registration(session, reservation.run_id)
        now = await sql_now(session)
        if row is None or (
            row.route_fingerprint != reservation.route_fingerprint
            or row.workflow_id != reservation.workflow_id
            or row.relay_token != reservation.token
            or not _alive(row.relay_expires_at, now)
        ):
            return None, now
        return row, now

    async def renew_relay(
        self, reservation: RelayReservation, *, lease_seconds: float
    ) -> RelayReservation | None:
        """Commit a fresh expiry for a live token without changing its captured intent."""
        async with self.factory() as session:
            await self._relay_writer_gate(session)
            row, now = await self._relay_row(session, reservation)
            if row is None:
                return None
            expiration = max(_expires(now, lease_seconds), _utc(row.relay_expires_at))
            row.relay_expires_at = expiration
            await session.commit()
            return replace(reservation, expires_at=expiration)

    async def begin_start(
        self,
        reservation: RelayReservation,
        *,
        namespace_uuid: str,
        retention_seconds: int,
        reconcile_seconds: float = 30,
    ) -> bool:
        """Record a known-committed pre-Start marker after positive NOT_FOUND.

        The caller supplies fresh affirmative namespace/absence observations from
        outside SQL under this reservation. An exception means no Start authority.
        """
        canonical_uuid(namespace_uuid)
        async with self._run(reservation.run_id) as (session, run, _):
            row, now = await self._relay_row(session, reservation)
            if row is None or run is None or row.first_chain_uuid is not None:
                return False
            if row.start_phase not in {StartPhase.PENDING, StartPhase.POSSIBLY_SENT}:
                return False
            proof = _proof(row)
            if run.status in TERMINAL_RUN_STATUSES:
                if proof is not None:
                    await stage_relay_block(
                        session, row, DiagnosticCode.START_OUTCOME_UNPROVEN, now,
                        reconcile_seconds=reconcile_seconds,
                    )
                    await session.commit()
                    return False
                if row.cleanup_phase != CleanupPhase.PENDING:
                    return False
            if proof is None:
                try:
                    proof = StartProof(namespace_uuid, retention_seconds, now)
                except ValueError:
                    _diag(row, DiagnosticCode.START_OUTCOME_UNPROVEN, now)
                    row.dispatch_due_at = _expires(now, RELAY_RETRY_BACKOFF_SECONDS[0])
                    row.reconcile_due_at = _expires(now, reconcile_seconds)
                    await session.commit()
                    return False
                row.namespace_uuid = proof.namespace_uuid
                row.namespace_retention_seconds = proof.retention_seconds
                row.first_start_at = proof.first_start_at
                row.start_proof_deadline = proof.deadline
                row.start_phase = StartPhase.POSSIBLY_SENT
            elif not proof.permits_absence_retry(
                now=now, namespace_uuid=namespace_uuid, retention_seconds=retention_seconds
            ):
                await stage_relay_block(
                    session, row, DiagnosticCode.START_OUTCOME_UNPROVEN, now,
                    reconcile_seconds=reconcile_seconds,
                )
                await session.commit()
                return False
            row.coordinator_state = CoordinatorState.MISSING
            await session.commit()
            return True

    async def observe_coordinator(
        self,
        reservation: RelayReservation,
        *,
        namespace_uuid: str,
        state: CoordinatorState,
        first_chain_uuid: str | None = None,
        reconcile_seconds: float = 30,
    ) -> bool:
        """Apply positive Describe/Start proof under the token without issuing a Start."""
        canonical_uuid(namespace_uuid)
        if state in {CoordinatorState.OPEN, CoordinatorState.CLOSED}:
            canonical_uuid(first_chain_uuid)
        elif state != CoordinatorState.MISSING or first_chain_uuid is not None:
            raise ValueError("Expected a positive durable coordinator observation.")
        async with self.factory() as session:
            # The trace FK participates in this transaction. Match other run
            # writers by locking the run before the registration.
            await transaction_gate(session, reservation.run_id)
            row, now = await self._relay_row(session, reservation)
            if row is None or row.start_phase == StartPhase.DRAINED:
                return False
            if row.namespace_uuid != namespace_uuid:
                if row.namespace_uuid is None and state == CoordinatorState.MISSING:
                    return False
                await stage_relay_block(
                    session, row, DiagnosticCode.START_OUTCOME_UNPROVEN, now,
                    reconcile_seconds=reconcile_seconds,
                )
                await session.commit()
                return False
            was_open = (
                row.start_phase == StartPhase.ACKNOWLEDGED
                and row.coordinator_state == CoordinatorState.OPEN
            )
            if first_chain_uuid is not None:
                if row.first_chain_uuid is not None and row.first_chain_uuid != first_chain_uuid:
                    await stage_relay_block(
                        session, row, DiagnosticCode.CHAIN_MISMATCH, now,
                        reconcile_seconds=reconcile_seconds,
                    )
                    await session.commit()
                    return False
                row.first_chain_uuid = first_chain_uuid
                row.start_phase = StartPhase.ACKNOWLEDGED
                row.diagnostic_code = row.diagnostic_at = None
            row.coordinator_state = state
            row.reconcile_due_at = _expires(now, reconcile_seconds)
            if state == CoordinatorState.OPEN and row.desired_generation > row.delivered_generation:
                _due_now(row, now)
            elif row.first_chain_uuid is not None:
                row.dispatch_due_at = None
            if state == CoordinatorState.OPEN and not was_open:
                await sync_relay_block_trace(session, row)
            await session.commit()
            return True

    async def finish_relay(
        self,
        reservation: RelayReservation,
        *,
        delivered_generation: int | None = None,
        error: DiagnosticCode | None = None,
        reconcile_seconds: float = 30,
    ) -> bool:
        """Release a live token, acknowledging only its captured wake generation."""
        if delivered_generation is not None:
            bounded_int(delivered_generation, reservation.generation, reservation.generation)
            bounded_int(delivered_generation, 1, MAX_GENERATION)
            if error is not None:
                raise ValueError("A failed wake cannot acknowledge delivery.")
        async with self.factory() as session:
            await self._relay_writer_gate(session)
            row, now = await self._relay_row(session, reservation)
            if row is None:
                return False
            if delivered_generation is not None:
                if (
                    row.start_phase != StartPhase.ACKNOWLEDGED
                    or row.coordinator_state != CoordinatorState.OPEN
                    or delivered_generation > row.desired_generation
                ):
                    return False
                row.delivered_generation = max(row.delivered_generation, delivered_generation)
            if error is not None:
                _diag(row, error, now)
                row.relay_retries = min(row.relay_retries + 1, MAX_RELAY_RETRIES)
                backoff = RELAY_RETRY_BACKOFF_SECONDS[
                    min(row.relay_retries, len(RELAY_RETRY_BACKOFF_SECONDS)) - 1
                ]
                retry_at = _expires(now, backoff)
                if (
                    reservation.queue == RelayQueue.RECONCILE
                    or row.start_phase == StartPhase.BLOCKED
                ):
                    row.reconcile_due_at = retry_at
                    if row.start_phase == StartPhase.BLOCKED:
                        row.dispatch_due_at = None
                else:
                    row.dispatch_due_at = retry_at
                    if (
                        error == DiagnosticCode.LOOKUP_UNAVAILABLE
                        and row.reconcile_due_at is None
                    ):
                        row.reconcile_due_at = retry_at
            else:
                row.relay_retries = 0
                if (
                    reservation.queue == RelayQueue.RECONCILE
                    and row.start_phase in {StartPhase.ACKNOWLEDGED, StartPhase.BLOCKED}
                ):
                    row.reconcile_due_at = _expires(now, reconcile_seconds)
                if row.start_phase == StartPhase.ACKNOWLEDGED:
                    if (
                        row.coordinator_state == CoordinatorState.OPEN
                        and row.desired_generation > row.delivered_generation
                    ):
                        _due_now(row, now)
                    else:
                        row.dispatch_due_at = None
                elif row.start_phase == StartPhase.BLOCKED:
                    row.dispatch_due_at = None
            _clear_relay(row)
            await session.commit()
            return True

    async def drain(self, reservation: RelayReservation) -> bool:
        """Drain terminal SQL with no outstanding work and a proven safe coordinator end."""
        async with self._run(reservation.run_id) as (session, run, _):
            row, now = await self._relay_row(session, reservation)
            if row is None or run is None or run.status not in TERMINAL_RUN_STATUSES:
                return False
            unsent = row.start_phase == StartPhase.PENDING and row.first_start_at is None
            closed = (
                row.start_phase == StartPhase.ACKNOWLEDGED
                and row.coordinator_state == CoordinatorState.CLOSED
                and row.first_chain_uuid is not None
            )
            if not (unsent or closed):
                return False
            if (
                row.cleanup_phase in _ACTIVE_CLEANUP
                or row.finalizer_phase in {
                    FinalizerPhase.PREPARED, FinalizerPhase.ADMITTED, FinalizerPhase.UNCERTAIN,
                }
                or await live_owner_exists(session, row, now)
                or await unresolved_task_effect_exists(session, run.id)
            ):
                return False
            outstanding = await session.scalar(select(or_(
                exists().where(
                    TaskRecord.run_id == run.id, TaskRecord.status.in_(("pending", "running"))
                ),
                exists().where(
                    QueueItemRecord.run_id == run.id,
                    QueueItemRecord.status.in_(("queued", "claimed")),
                ),
                exists().where(
                    ToolCallRecord.run_id == run.id, ToolCallRecord.rollback_status == "pending"
                ),
            )))
            if outstanding or (unsent and await _attempt_exists(session, run.id)):
                return False
            row.start_phase = StartPhase.DRAINED
            row.dispatch_due_at = row.reconcile_due_at = None
            _clear_relay(row)
            await session.commit()
            return True

    async def begin_outer(
        self, claim: TaskClaim, *, admission_open: Callable[[], bool]
    ) -> int | None:
        """Spend one bounded outer attempt or reuse its still-pristine ordinal."""
        async with self._task(claim) as (session, rows):
            now = await sql_now(session)
            if rows is None or not task_can_continue(rows, claim, now) or not admission_open():
                return None
            attempt = rows.attempt
            if attempt.effect_phase not in {EffectPhase.PRISTINE, EffectPhase.KNOWN_FAILURE}:
                return None
            if attempt.effect_phase == EffectPhase.PRISTINE and attempt.outer_attempt:
                return attempt.outer_attempt
            if attempt.outer_attempt >= attempt.attempt_cap:
                return None
            attempt.outer_attempt += 1
            outer = attempt.outer_attempt
            attempt.inner_step = 0
            attempt.effect_kind = None
            attempt.effect_phase = EffectPhase.PRISTINE
            committed = await self._try_commit(session)
        if not committed:
            async with self._task(claim) as (session, rows):
                now = await sql_now(session)
                committed = (
                    rows is not None
                    and task_can_continue(rows, claim, now)
                    and rows.attempt.outer_attempt == outer
                    and rows.attempt.inner_step == 0
                    and rows.attempt.effect_phase == EffectPhase.PRISTINE
                )
        return outer if committed and admission_open() else None

    async def admit_task_effect(
        self,
        claim: TaskClaim,
        outer: int,
        inner: int,
        kind: EffectKind,
        *,
        admission_open: Callable[[], bool],
        authorize: Callable[[AsyncSession, TaskRows], Awaitable[bool]] | None = None,
    ) -> TaskEffect | None:
        """Commit the exact next inner marker, resolving commit ambiguity by a fresh read.

        The optional authorization callback may only perform SQL policy checks
        inside this locked transaction. The physical operation starts after return.
        """
        bounded_int(outer, 1, claim.attempt_cap)
        bounded_int(inner, 1, MAX_REVISION)
        if type(kind) is not EffectKind:
            raise ValueError("Expected a bounded durable effect kind.")
        async with self._task(claim) as (session, rows):
            now = await sql_now(session)
            if rows is None or not task_can_continue(rows, claim, now):
                return None
            attempt = rows.attempt
            if (
                attempt.outer_attempt != outer
                or attempt.inner_step + 1 != inner
                or attempt.effect_phase not in {EffectPhase.PRISTINE, EffectPhase.RECORDED}
                or not admission_open()
                or (authorize is not None and not await authorize(session, rows))
            ):
                return None
            if not admission_open() or not task_can_continue(rows, claim, await sql_now(session)):
                return None
            attempt.inner_step = inner
            attempt.effect_kind = kind
            attempt.effect_phase = EffectPhase.ADMITTED
            attempt.uncheckpointed_work = True
            effect = TaskEffect(claim, outer, inner, kind)
            committed = await self._try_commit(session)
        if not committed:
            async with self._task(claim) as (session, rows):
                now = await sql_now(session)
                committed = (
                    rows is not None
                    and task_can_continue(rows, claim, now)
                    and _matches_effect(rows, effect)
                    and rows.attempt.effect_phase == EffectPhase.ADMITTED
                    and rows.attempt.uncheckpointed_work
                )
        return effect if committed and admission_open() else None

    @staticmethod
    async def _try_commit(session: AsyncSession) -> bool:
        try:
            await session.commit()
        except Exception:
            # A driver may lose the reply to a committed write. The caller
            # closes this session before using a fresh transaction as evidence.
            return False
        return True

    async def renew_task(
        self, claim: TaskClaim, *, lease_seconds: float, admission_open: Callable[[], bool]
    ) -> bool:
        async with self._task(claim) as (session, rows):
            now = await sql_now(session)
            if rows is None or not task_can_continue(rows, claim, now) or not admission_open():
                return False
            expires = _expires(now, lease_seconds)
            rows.item.lease_expires_at = max(expires, _utc(rows.item.lease_expires_at))
            rows.attempt.owner_expires_at = max(expires, _utc(rows.attempt.owner_expires_at))
            await session.commit()
            return True

    async def admit_finalizer(
        self, claim: FinalizerClaim, *, admission_open: Callable[[], bool]
    ) -> bool:
        async with self._run(claim.run_id) as (session, run, row):
            now = await sql_now(session)
            if (
                run is None
                or row is None
                or row.finalizer_phase != FinalizerPhase.PREPARED
                or not _matches_finalizer(row, claim)
                or not _finalizer_allowed(run, row, claim.target)
                or await _attempt_exists(
                    session, run.id, TemporalTaskAttemptRecord.owner_expires_at > now
                )
                or await unresolved_task_effect_exists(session, run.id)
                or not await _rollback_ready(session, claim)
            ):
                return False
            if not _alive(row.finalizer_expires_at, await sql_now(session)) or not admission_open():
                return False
            row.finalizer_phase = FinalizerPhase.ADMITTED
            committed = await self._try_commit(session)
        if not committed:
            async with self._run(claim.run_id) as (session, run, row):
                now = await sql_now(session)
                committed = (
                    run is not None
                    and row is not None
                    and _matches_finalizer(row, claim)
                    and row.finalizer_phase == FinalizerPhase.ADMITTED
                    and _finalizer_allowed(run, row, claim.target)
                    and _alive(row.finalizer_expires_at, now)
                    and await _rollback_ready(session, claim)
                )
        return committed and admission_open()

    async def renew_finalizer(
        self,
        claim: FinalizerClaim,
        *,
        lease_seconds: float,
        admission_open: Callable[[], bool],
    ) -> bool:
        async with self._run(claim.run_id) as (session, run, row):
            now = await sql_now(session)
            if (
                run is None
                or row is None
                or not _matches_finalizer(row, claim)
                or not _finalizer_allowed(run, row, claim.target)
                or not _alive(row.finalizer_expires_at, now)
                or not admission_open()
            ):
                return False
            row.finalizer_expires_at = max(
                _expires(now, lease_seconds), _utc(row.finalizer_expires_at)
            )
            await session.commit()
            return True
