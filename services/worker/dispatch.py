"""Route-scoped SQL intent relay with a shared, fair pool of RPC slots."""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Protocol

from sqlalchemy import exists, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from temporalio.service import RPCError, RPCStatusCode

from services.api.app.durable_state import (
    TERMINAL_RUN_STATUSES,
    DurableState,
    RelayQueue,
    RelayReservation,
    TaskRows,
    WorkState,
    classify_task,
    current_finalizer,
    discard_prepared_finalizer,
    finalizer_receipt,
    live_owner_exists,
    lock_registration,
    mark_finalizer_uncertain,
    mark_task_uncertain,
    mark_uncertain,
    sql_now,
    stage_relay_block,
    sync_relay_block_trace,
)
from services.api.app.models import (
    QueueItemRecord,
    RunRecord,
    TaskRecord,
    TemporalRunRecord,
    TemporalTaskAttemptRecord,
    ToolCallRecord,
)
from services.api.app.queue_scheduler import transaction_gate

from .durable_contracts import (
    START_PROOF_SECONDS,
    CleanupPhase,
    CoordinatorState,
    DiagnosticCode,
    EffectPhase,
    FinalizerPhase,
    StartPhase,
    TemporalRoute,
)
from .temporal_transport import NamespaceDescription, WorkflowDescription


class RelayTransport(Protocol):
    route: TemporalRoute

    async def describe_namespace(self) -> NamespaceDescription: ...

    async def describe_workflow(
        self, run_uuid: str, *, execution_run_uuid: str | None = None
    ) -> WorkflowDescription | None: ...

    async def start(self, run_uuid: str) -> None: ...

    async def signal(self, run_uuid: str, generation: int) -> None: ...


class _ReservationLost(Exception):
    pass


class _Unavailable(Exception):
    def __init__(self, code: DiagnosticCode) -> None:
        self.code = code


class TemporalRelay:
    def __init__(
        self,
        state: DurableState,
        transport: RelayTransport,
        *,
        poll_seconds: float = 1,
        lease_seconds: float = 3,
        concurrency: int = 4,
        reconcile_seconds: float = 30,
    ) -> None:
        self._state = state
        self._transport = transport
        self._poll_seconds = poll_seconds
        self._lease_seconds = lease_seconds
        self._concurrency = concurrency
        self._reconcile_seconds = reconcile_seconds
        self._stopping = asyncio.Event()
        self._tasks: dict[asyncio.Task, RelayQueue] = {}
        self._next_queue = RelayQueue.DISPATCH

    def stop(self) -> None:
        self._stopping.set()

    async def run(self) -> None:
        try:
            while not self._stopping.is_set():
                await self.poll_once()
                try:
                    await asyncio.wait_for(self._stopping.wait(), timeout=self._poll_seconds)
                except TimeoutError:
                    pass
        finally:
            self.stop()
            await self.drain()

    async def drain(self) -> None:
        await asyncio.gather(*self._tasks)
        self._tasks.clear()

    async def poll_once(self) -> int:
        """Fill free slots. Neither lane can borrow another lane's available quota first."""
        self._tasks = {task: queue for task, queue in self._tasks.items() if not task.done()}
        remaining = self._concurrency - len(self._tasks)
        if self._stopping.is_set() or remaining == 0:
            return 0
        initial = remaining
        first = self._next_queue
        second = RelayQueue.RECONCILE if first is RelayQueue.DISPATCH else RelayQueue.DISPATCH
        self._next_queue = second
        quotas = (self._concurrency - self._concurrency // 2, self._concurrency // 2)
        deficits = [
            max(0, quota - sum(active is queue for active in self._tasks.values()))
            for queue, quota in zip((first, second), quotas, strict=True)
        ]
        for queue, deficit in zip((first, second), deficits, strict=True):
            remaining -= await self._reserve(queue, min(remaining, deficit))
        for queue in (first, second):
            remaining -= await self._reserve(queue, remaining)
        return initial - remaining

    async def _reserve(self, queue: RelayQueue, limit: int) -> int:
        if limit == 0 or self._stopping.is_set():
            return 0
        try:
            reservations = await self._state.reserve_relay(
                self._transport.route, queue, limit=limit, lease_seconds=self._lease_seconds
            )
        except Exception:
            # The SQL intent and token expiry are authoritative on a failed commit.
            return 0
        for reservation in reservations:
            self._tasks[asyncio.create_task(self._deliver(reservation))] = queue
        return len(reservations)

    async def _deliver(self, reservation: RelayReservation) -> None:
        delivered = diagnostic = None
        try:
            delivered = await self._route(reservation)
        except _Unavailable as error:
            diagnostic = error.code
        except _ReservationLost:
            pass
        except Exception:
            # A lost SQL commit ACK confers no authority for another physical call.
            return
        try:
            await self._state.finish_relay(
                reservation, delivered_generation=delivered, error=diagnostic,
                reconcile_seconds=self._reconcile_seconds,
            )
        except Exception:
            # A replacement can reserve only after SQL releases or expires this token.
            pass

    async def _rpc[T](
        self,
        reservation: RelayReservation,
        call: Callable[[], Awaitable[T]],
        *,
        start_deadline: float | None = None,
    ) -> T:
        if self._stopping.is_set():
            raise _ReservationLost()
        clock = asyncio.get_running_loop().time
        lease = timedelta(seconds=self._lease_seconds)
        renewal_started = clock()
        # A committing database may answer after its renewed lease has expired.
        lease_deadline = renewal_started + lease.total_seconds()
        live = await self._state.renew_relay(reservation, lease_seconds=self._lease_seconds)
        if live is None or self._stopping.is_set() or clock() >= lease_deadline:
            raise _ReservationLost()
        if start_deadline is not None and live.start_proof is not None:
            # Non-shortening expiry minus the configured lease bounds the SQL
            # sample from above. Charge the entire renewal await to that budget.
            latest_sample = live.expires_at - lease
            proof_remaining = (live.start_proof.deadline - latest_sample).total_seconds()
            start_deadline = min(start_deadline, renewal_started + proof_remaining)
        now = clock()
        if self._stopping.is_set() or now >= lease_deadline:
            raise _ReservationLost()
        if start_deadline is not None and now >= start_deadline:
            raise _Unavailable(DiagnosticCode.START_OUTCOME_UNPROVEN)
        return await call()

    async def _namespace(self, reservation: RelayReservation) -> NamespaceDescription:
        try:
            return await self._rpc(reservation, self._transport.describe_namespace)
        except _ReservationLost:
            raise
        except Exception:
            raise _Unavailable(DiagnosticCode.LOOKUP_UNAVAILABLE) from None

    async def _describe(
        self, reservation: RelayReservation, *, execution_run_uuid: str | None = None
    ) -> WorkflowDescription | None:
        try:
            return await self._rpc(
                reservation, lambda: self._transport.describe_workflow(
                    reservation.run_id, execution_run_uuid=execution_run_uuid
                )
            )
        except _ReservationLost:
            raise
        except Exception:
            raise _Unavailable(DiagnosticCode.LOOKUP_UNAVAILABLE) from None

    async def _route(self, reservation: RelayReservation) -> int | None:
        if reservation.start_phase is StartPhase.BLOCKED or (
            reservation.start_phase is StartPhase.ACKNOWLEDGED
            and reservation.coordinator_state is CoordinatorState.OPEN
        ):
            # Reconcile legacy audit state before another observation changes it.
            await self._sync_block_trace(reservation)

        # An ACK path must not perpetually push the independent latest-Describe sweep out.
        if (
            reservation.queue is RelayQueue.DISPATCH
            and reservation.start_phase is StartPhase.ACKNOWLEDGED
            and reservation.coordinator_state is CoordinatorState.OPEN
            and reservation.generation > reservation.delivered_generation
        ):
            namespace = await self._namespace(reservation)
            if namespace.namespace_uuid == reservation.namespace_uuid:
                return await self._wake(reservation)
            await self._block_contradiction(reservation, DiagnosticCode.START_OUTCOME_UNPROVEN)
            try:
                return await self._observe(reservation, read_only=True)
            except _Unavailable as error:
                # A lookup failure cannot erase the contradiction we already proved.
                if error.code is not DiagnosticCode.LOOKUP_UNAVAILABLE:
                    raise
                raise _Unavailable(DiagnosticCode.START_OUTCOME_UNPROVEN) from None
        return await self._observe(reservation)

    async def _block_contradiction(
        self, reservation: RelayReservation, code: DiagnosticCode
    ) -> None:
        async with self._state.factory() as session:
            row, now = await self._lock_live_reservation(session, reservation)
            if (
                row.namespace_uuid != reservation.namespace_uuid
                or row.first_chain_uuid != reservation.first_chain_uuid
            ):
                raise _ReservationLost()
            await stage_relay_block(
                session, row, code, now, reconcile_seconds=self._reconcile_seconds,
            )
            await session.commit()

    @staticmethod
    async def _lock_live_reservation(
        session: AsyncSession, reservation: RelayReservation
    ) -> tuple[TemporalRunRecord, datetime]:
        await transaction_gate(session, reservation.run_id)
        row = await lock_registration(session, reservation.run_id)
        now = await sql_now(session)
        if (
            row is None
            or row.route_fingerprint != reservation.route_fingerprint
            or row.workflow_id != reservation.workflow_id
            or row.relay_token != reservation.token
            or row.relay_expires_at is None
            or row.relay_expires_at.replace(tzinfo=UTC) <= now
            or row.start_phase == StartPhase.DRAINED
        ):
            raise _ReservationLost()
        return row, now

    async def _sync_block_trace(self, reservation: RelayReservation) -> None:
        async with self._state.factory() as session:
            row, _ = await self._lock_live_reservation(session, reservation)
            if await sync_relay_block_trace(session, row):
                await session.commit()

    async def _observe(
        self, reservation: RelayReservation, *, read_only: bool = False
    ) -> int | None:
        if reservation.start_phase is StartPhase.PENDING and await self._state.drain(reservation):
            return None

        description = await self._describe(reservation)
        if description is not None:
            return await self._observe_positive(reservation, description, read_only=read_only)

        namespace = await self._namespace(reservation)
        if reservation.start_phase in {StartPhase.PENDING, StartPhase.POSSIBLY_SENT}:
            # On the first attempt the reservation predates its SQL proof. Start
            # the local budget before the transaction that binds that proof.
            start_deadline = asyncio.get_running_loop().time() + START_PROOF_SECONDS
            if not await self._state.begin_start(
                reservation, namespace_uuid=namespace.namespace_uuid,
                retention_seconds=namespace.retention_seconds,
                reconcile_seconds=self._reconcile_seconds,
            ):
                return None
            await self._start(reservation, start_deadline=start_deadline)
            description = await self._describe(reservation)
            if description is None:
                raise _Unavailable(DiagnosticCode.LOOKUP_UNAVAILABLE)
            return await self._observe_positive(reservation, description)

        observed = await self._state.observe_coordinator(
            reservation, namespace_uuid=namespace.namespace_uuid, state=CoordinatorState.MISSING,
            reconcile_seconds=self._reconcile_seconds,
        )
        if observed and reservation.first_chain_uuid is not None:
            await self._reconcile_loss(reservation, CoordinatorState.MISSING)
        return None

    async def _observe_positive(
        self, reservation: RelayReservation, latest: WorkflowDescription, *, read_only: bool = False
    ) -> int | None:
        chain_mismatch = False
        if reservation.first_chain_uuid is None:
            pinned = await self._describe(reservation, execution_run_uuid=latest.execution_run_uuid)
            if pinned != latest:
                # A continuation/closure can race the snapshot. Try again from the latest ID.
                raise _Unavailable(DiagnosticCode.LOOKUP_UNAVAILABLE)
        elif latest.first_execution_uuid != reservation.first_chain_uuid:
            chain_mismatch = True
            await self._block_contradiction(reservation, DiagnosticCode.CHAIN_MISMATCH)
        try:
            namespace = await self._namespace(reservation)
        except _Unavailable:
            if chain_mismatch:
                raise _Unavailable(DiagnosticCode.CHAIN_MISMATCH) from None
            raise
        if chain_mismatch:
            return None
        observed = await self._state.observe_coordinator(
            reservation, namespace_uuid=namespace.namespace_uuid, state=latest.state,
            first_chain_uuid=latest.first_execution_uuid, reconcile_seconds=self._reconcile_seconds,
        )
        if not observed:
            return None
        if latest.state is CoordinatorState.CLOSED:
            if not await self._state.drain(reservation):
                await self._reconcile_loss(reservation, CoordinatorState.CLOSED)
                await self._state.drain(reservation)
        elif (
            not read_only and reservation.queue is RelayQueue.DISPATCH
            and reservation.generation > reservation.delivered_generation
        ):
            return await self._wake(reservation)
        return None

    async def _reconcile_loss(
        self, reservation: RelayReservation, coordinator_state: CoordinatorState
    ) -> None:
        code = (
            DiagnosticCode.COORDINATOR_CLOSED if coordinator_state is CoordinatorState.CLOSED
            else DiagnosticCode.COORDINATOR_MISSING
        )
        async with self._state.factory() as session:
            await transaction_gate(session, reservation.run_id)
            run = await session.get(RunRecord, reservation.run_id)
            row = await lock_registration(session, reservation.run_id)
            now = await sql_now(session)
            if (
                run is None or row is None
                or row.route_fingerprint != reservation.route_fingerprint
                or row.workflow_id != reservation.workflow_id
                or row.relay_token != reservation.token
                or row.relay_expires_at is None
                or row.relay_expires_at.replace(tzinfo=UTC) <= now
                or row.start_phase != StartPhase.ACKNOWLEDGED
                or row.coordinator_state != coordinator_state
            ):
                return
            row.diagnostic_code, row.diagnostic_at = code, now
            if await live_owner_exists(session, row, now):
                await session.commit()
                return

            # Classify committed receipts before fencing abandoned work. This path
            # neither admits another effect nor releases its durable owner evidence.
            tasks = await session.execute(
                select(QueueItemRecord, TaskRecord, TemporalTaskAttemptRecord)
                .join(TaskRecord, TaskRecord.id == QueueItemRecord.task_id)
                .outerjoin(
                    TemporalTaskAttemptRecord,
                    TemporalTaskAttemptRecord.queue_item_id == QueueItemRecord.id,
                )
                .where(
                    QueueItemRecord.run_id == run.id, TaskRecord.run_id == run.id,
                    or_(
                        QueueItemRecord.status.in_(("queued", "claimed")),
                        TaskRecord.status.in_(("pending", "running")),
                        TemporalTaskAttemptRecord.uncheckpointed_work,
                        TemporalTaskAttemptRecord.effect_phase.in_(
                            (EffectPhase.ADMITTED, EffectPhase.UNCERTAIN)
                        ),
                    ),
                )
            )
            for item, task, attempt in tasks:
                rows = TaskRows(run, row, item, task, attempt)
                if task.status in {"succeeded", "failed"}:
                    if attempt is not None:
                        attempt.effect_phase = EffectPhase.SETTLED
                        attempt.uncheckpointed_work = False
                else:
                    if classify_task(rows, now) is WorkState.UNCERTAIN:
                        mark_task_uncertain(session, rows, now)
                    if task.status in {"pending", "running"}:
                        task.status = "cancelled"
                if item.status in {"queued", "claimed"}:
                    item.status = "completed" if task.status == "succeeded" else task.status
                    item.completed_at = now
                    item.worker_id = item.lease_expires_at = None

            target = current_finalizer(row)
            if target is not None:
                if row.finalizer_phase == FinalizerPhase.PREPARED:
                    discard_prepared_finalizer(row, target)
                elif row.finalizer_phase == FinalizerPhase.ADMITTED:
                    mark_finalizer_uncertain(session, run, row, target, now)
                elif row.finalizer_phase == FinalizerPhase.UNCERTAIN:
                    row.cleanup_phase = CleanupPhase.UNCERTAIN
                elif (
                    row.finalizer_phase == FinalizerPhase.SETTLED
                    and await finalizer_receipt(session, row, target) is None
                ):
                    row.cleanup_phase = CleanupPhase.UNCERTAIN

            pending_cleanup = await session.scalar(select(exists().where(
                ToolCallRecord.run_id == run.id, ToolCallRecord.rollback_status == "pending",
            )))
            if row.cleanup_phase == CleanupPhase.PENDING or (
                pending_cleanup and row.cleanup_phase != CleanupPhase.UNCERTAIN
            ):
                row.cleanup_phase = CleanupPhase.BLOCKED
            if run.status not in TERMINAL_RUN_STATUSES:
                mark_uncertain(session, run, row, code, now)
                # Known coordinator loss remains the terminal reason if there is
                # already a retained earlier uncertainty entry.
                if run.status not in TERMINAL_RUN_STATUSES:
                    run.status, run.error = "failed", code.value
            row.diagnostic_code, row.diagnostic_at = code, now
            await session.commit()

    async def _start(self, reservation: RelayReservation, *, start_deadline: float) -> None:
        async def start() -> None:
            try:
                await self._transport.start(reservation.run_id)
            except RPCError as error:
                if error.status is not RPCStatusCode.ALREADY_EXISTS:
                    raise _Unavailable(DiagnosticCode.START_UNAVAILABLE) from None
            except Exception:
                raise _Unavailable(DiagnosticCode.START_UNAVAILABLE) from None

        await self._rpc(reservation, start, start_deadline=start_deadline)

    async def _wake(self, reservation: RelayReservation) -> int:
        try:
            await self._rpc(
                reservation,
                lambda: self._transport.signal(reservation.run_id, reservation.generation),
            )
        except _ReservationLost:
            raise
        except Exception:
            raise _Unavailable(DiagnosticCode.WAKE_UNAVAILABLE) from None
        return reservation.generation
