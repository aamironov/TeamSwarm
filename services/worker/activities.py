"""Temporal activity adapters for the SQL runtime's exact-run and exact-target ports."""

import asyncio
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import select
from temporalio import activity
from temporalio.exceptions import CancelledError

from services.api.app.durable_state import DurableState
from services.api.app.models import TemporalRunRecord

from .dispatch import RelayTransport
from .durable_contracts import (
    ADVANCE_ACTIVITY_NAME,
    HEARTBEAT_INTERVAL_SECONDS,
    INSPECT_ACTIVITY_NAME,
    ActivityAuthority,
    AdvanceRequest,
    AdvanceResult,
    AdvanceStatus,
    CoordinatorState,
    DurableRuntimePort,
    InspectRequest,
    InspectResult,
    InspectStatus,
    TargetKind,
    TimeoutClass,
    workflow_id_for,
)
from .temporal_transport import sanitized_activity_error
from .workflow import RunWorkflow


class DurableActivities:
    def __init__(
        self,
        runtime: DurableRuntimePort,
        state: DurableState,
        transport: RelayTransport,
        *,
        accepting: Callable[[], bool],
        reconcile_seconds: float = 30,
    ) -> None:
        self._runtime = runtime
        self._state = state
        self._transport = transport
        self._accepting = accepting
        self._reconcile_seconds = reconcile_seconds

    @activity.defn(name=INSPECT_ACTIVITY_NAME)
    async def inspect(self, request: InspectRequest) -> InspectResult:
        try:
            if not self._activity_open():
                return InspectResult(InspectStatus.WAITING, 0)
            authority = await self._authority(request)
            if not self._activity_open():
                return InspectResult(InspectStatus.WAITING, 0)
            if authority is None:
                return InspectResult(InspectStatus.BLOCKED, 0)
            return await self._runtime.inspect_run(request, authority=authority)
        except (Exception, asyncio.CancelledError) as error:
            failure = sanitized_activity_error(error)
        raise failure from None

    @activity.defn(name=ADVANCE_ACTIVITY_NAME)
    async def advance(self, request: AdvanceRequest) -> AdvanceResult:
        try:
            return await self._advance(request)
        except (Exception, asyncio.CancelledError) as error:
            failure = sanitized_activity_error(error)
        raise failure from None

    def _activity_open(self) -> bool:
        return (
            self._accepting() and not activity.is_cancelled() and not activity.is_worker_shutdown()
        )

    async def _authority(
        self, request: InspectRequest | AdvanceRequest
    ) -> ActivityAuthority | None:
        delivery = activity.info()
        route = self._transport.route
        if (
            delivery.is_local
            or (delivery.namespace, delivery.task_queue) != (route.namespace, route.task_queue)
            or delivery.workflow_id != workflow_id_for(request.run_uuid)
            or delivery.workflow_type != RunWorkflow.__name__
        ):
            return None
        try:
            authority = ActivityAuthority(
                route, delivery.namespace, delivery.task_queue, delivery.workflow_id,
                delivery.workflow_run_id, str(uuid4()),
            )
        except ValueError:
            return None

        async with self._state.factory() as session:
            registration = (await session.execute(select(
                TemporalRunRecord.first_chain_uuid, TemporalRunRecord.namespace_uuid,
            ).where(
                TemporalRunRecord.run_id == request.run_uuid,
                TemporalRunRecord.route_fingerprint == route.fingerprint,
                TemporalRunRecord.workflow_id == delivery.workflow_id,
            ))).one_or_none()
        if registration is None or registration.namespace_uuid is None:
            return None
        if registration.first_chain_uuid is not None:
            return authority if registration.first_chain_uuid == request.first_chain_uuid else None

        description = await self._transport.describe_workflow(
            request.run_uuid, execution_run_uuid=authority.execution_run_uuid
        )
        if description is None:
            raise RuntimeError("Durable activity execution lookup was unavailable.")
        if (
            description.state is not CoordinatorState.OPEN
            or description.execution_run_uuid != authority.execution_run_uuid
            or description.first_execution_uuid != request.first_chain_uuid
        ):
            return None
        # Do not reuse a namespace lookup made before observing the pinned execution.
        namespace = await self._transport.describe_namespace()
        if not self._activity_open():
            return None
        authority = replace(
            authority, verified_first_execution_uuid=description.first_execution_uuid
        )
        attested = await self._state.attest_activity_chain(
            authority, request.first_chain_uuid, namespace.namespace_uuid,
            reconcile_seconds=self._reconcile_seconds,
        )
        return authority if attested else None

    async def _advance(self, request: AdvanceRequest) -> AdvanceResult:
        delivery = activity.info()
        timeout = delivery.start_to_close_timeout
        if timeout is None or timeout.total_seconds() <= 0:
            return AdvanceResult(AdvanceStatus.BLOCKED)
        maximum = (
            TimeoutClass.TASK_24H if request.kind is TargetKind.TASK else TimeoutClass.FINALIZER_5M
        )
        loop = asyncio.get_running_loop()
        elapsed = max(0, (datetime.now(UTC) - delivery.started_time).total_seconds())
        deadline = loop.time() + min(timeout.total_seconds(), maximum) - elapsed
        stopped = False
        heartbeat_failure = None

        def admission_open() -> bool:
            return not stopped and loop.time() < deadline and self._activity_open()

        if not admission_open():
            return AdvanceResult(AdvanceStatus.WAITING)
        activity.heartbeat()

        async def heartbeat() -> None:
            nonlocal stopped, heartbeat_failure
            while admission_open():
                await asyncio.sleep(min(HEARTBEAT_INTERVAL_SECONDS, max(0, deadline - loop.time())))
                if admission_open():
                    try:
                        activity.heartbeat()
                    except Exception as error:
                        stopped = True
                        heartbeat_failure = sanitized_activity_error(error)

        async def advance() -> AdvanceResult:
            authority = await self._authority(request)
            if not admission_open():
                return AdvanceResult(AdvanceStatus.WAITING)
            if authority is None:
                return AdvanceResult(AdvanceStatus.BLOCKED)
            return await self._runtime.advance_run(
                request, authority=authority, admission_open=admission_open
            )

        heartbeats = asyncio.create_task(heartbeat())
        operation = asyncio.create_task(advance())
        cancelled = False
        try:
            # Keep an admitted operation owned until it publishes/classifies its late receipt.
            while not operation.done():
                try:
                    await asyncio.shield(operation)
                except asyncio.CancelledError:
                    stopped = cancelled = True
                except Exception:
                    # Read the result below, after any cancellation has been resolved.
                    break
            if cancelled or activity.is_cancelled():
                if not operation.cancelled():
                    operation.exception()
                raise CancelledError("Durable activity cancelled.")
            if heartbeat_failure is not None:
                if not operation.cancelled():
                    operation.exception()
                raise heartbeat_failure
            return operation.result()
        finally:
            stopped = True
            heartbeats.cancel()
            await asyncio.gather(heartbeats, return_exceptions=True)
