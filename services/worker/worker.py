"""Dedicated Temporal process for one configured TeamSwarm route."""

import asyncio
import logging
import signal
from collections.abc import Awaitable, Callable
from datetime import timedelta
from itertools import chain, repeat
from typing import Protocol

from sqlalchemy.ext.asyncio import AsyncEngine
from temporalio.worker import Worker

from services.api.app import db
from services.api.app.config import Settings, get_settings
from services.api.app.durable_state import DurableState, SessionFactory

from .activities import DurableActivities
from .dispatch import TemporalRelay
from .durable_contracts import (
    HEARTBEAT_INTERVAL_SECONDS,
    RELAY_RETRY_BACKOFF_SECONDS,
    SHUTDOWN_GRACE_SECONDS,
    DurableRuntimePort,
    task_timeout_class,
)
from .temporal_transport import TemporalTransport
from .workflow import RunWorkflow

logger = logging.getLogger(__name__)


class _ClosableRuntime(DurableRuntimePort, Protocol):
    async def aclose(self) -> None: ...


def _make_runtime() -> _ClosableRuntime:
    from services.api.app.runtime import RunService

    return RunService(inline_worker_enabled=False)


class TemporalWorkerProcess:
    """Own run, reconnect and shutdown on the same event loop."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        service_factory: Callable[[], _ClosableRuntime] = _make_runtime,
        service: DurableRuntimePort | None = None,
        engine: AsyncEngine | None = None,
        session_factory: SessionFactory | None = None,
        transport: TemporalTransport | None = None,
        connect: Callable[..., Awaitable[TemporalTransport]] = TemporalTransport.connect,
        worker_factory: Callable[..., Worker] = Worker,
        initialize_db: Callable[..., Awaitable[None]] = db.init_db,
    ) -> None:
        if (engine is None) != (session_factory is None):
            raise ValueError("Supply the borrowed engine and its session factory together.")
        if engine is not None and service is None and service_factory is _make_runtime:
            raise ValueError("Supply a runtime using the borrowed database.")
        self.settings = get_settings() if settings is None else settings
        self._route = self.settings.temporal_route
        if transport is not None and transport.route != self._route:
            raise ValueError("Borrowed Temporal transport has a different route.")
        self._borrowed_engine = engine
        self._session_factory = session_factory
        self._borrowed_service = service
        self._service_factory = service_factory
        self._borrowed_transport = transport
        self._connect = connect
        self._worker_factory = worker_factory
        self._initialize_db = initialize_db
        self._stopping = asyncio.Event()
        self._lifecycle: asyncio.Task[None] | None = None
        self._relay: TemporalRelay | None = None

    def stop(self) -> None:
        self._stopping.set()
        if self._relay is not None:
            self._relay.stop()

    async def run(self) -> None:
        if self._lifecycle is None and not self._stopping.is_set():
            self._lifecycle = asyncio.create_task(self._run_owned())
        if self._lifecycle is not None:
            await asyncio.shield(self._lifecycle)

    async def aclose(self) -> None:
        self.stop()
        if self._lifecycle is not None:
            await asyncio.shield(self._lifecycle)

    async def _run_owned(self) -> None:
        settings = self.settings
        # This process may also drain an original route after local admissions resume.
        if min(
            settings.max_task_attempts, settings.task_lease_seconds,
            settings.max_concurrent_tasks, settings.max_concurrent_tasks_per_profile,
        ) < 1:
            raise ValueError("Temporal attempts, lease and task concurrency must be positive.")
        task_timeout_class(
            min(settings.max_task_attempts, 2), settings.max_tool_calls_per_task,
            settings.task_timeout_seconds, settings.tool_timeout_seconds,
        )
        engine = db.engine if self._borrowed_engine is None else self._borrowed_engine
        factory = db.SessionLocal if self._session_factory is None else self._session_factory
        service = self._borrowed_service
        owned_service = None
        try:
            await self._initialize_db(database_engine=engine)
            if self._stopping.is_set():
                return
            if service is None:
                service = owned_service = self._service_factory()
            await self._reconnect(service, DurableState(factory))
        finally:
            try:
                if owned_service is not None:
                    await owned_service.aclose()
            finally:
                if self._borrowed_engine is None:
                    await engine.dispose()

    async def _reconnect(self, service: DurableRuntimePort, state: DurableState) -> None:
        backoff = RELAY_RETRY_BACKOFF_SECONDS
        delays = chain(backoff, repeat(backoff[-1]))
        outage = False
        while not self._stopping.is_set():
            transport = self._borrowed_transport
            if transport is None:
                try:
                    transport = await self._connect(
                        self._route, rpc_timeout_seconds=self.settings.temporal_rpc_timeout_seconds
                    )
                except Exception:
                    transport = None
            if self._stopping.is_set():
                break
            if transport is not None:
                if transport.route != self._route:
                    raise ValueError("Temporal transport has a different route.")
                await self._serve_connection(service, state, transport)
            if self._stopping.is_set():
                break
            if not outage:
                logger.warning("Temporal worker unavailable. Reconnecting to the configured route.")
                outage = True
            try:
                await asyncio.wait_for(self._stopping.wait(), timeout=next(delays))
            except TimeoutError:
                pass

    async def _serve_connection(
        self, service: DurableRuntimePort, state: DurableState, transport: TemporalTransport
    ) -> None:
        settings = self.settings
        connection_closed = asyncio.Event()
        activities = DurableActivities(
            service, state, transport,
            accepting=lambda: not self._stopping.is_set() and not connection_closed.is_set(),
            reconcile_seconds=settings.temporal_reconcile_seconds,
        )
        worker = self._worker_factory(
            transport.client,
            identity=transport.client.identity,
            task_queue=self._route.task_queue,
            workflows=[RunWorkflow],
            activities=[activities.inspect, activities.advance],
            max_heartbeat_throttle_interval=timedelta(seconds=HEARTBEAT_INTERVAL_SECONDS),
            default_heartbeat_throttle_interval=timedelta(seconds=HEARTBEAT_INTERVAL_SECONDS),
            graceful_shutdown_timeout=timedelta(seconds=SHUTDOWN_GRACE_SECONDS),
        )
        relay = self._relay = TemporalRelay(
            state, transport,
            poll_seconds=settings.temporal_dispatch_poll_seconds,
            lease_seconds=settings.temporal_relay_lease_seconds,
            concurrency=settings.temporal_relay_concurrency,
            reconcile_seconds=settings.temporal_reconcile_seconds,
        )
        worker_run = asyncio.create_task(worker.run())
        relay_run = asyncio.create_task(relay.run())
        stop_waiter = asyncio.create_task(self._stopping.wait())
        try:
            await asyncio.wait((worker_run, relay_run, stop_waiter),
                               return_when=asyncio.FIRST_COMPLETED)
        finally:
            connection_closed.set()
            relay.stop()
            stop_waiter.cancel()
            try:
                await asyncio.gather(
                    self._shutdown_worker(worker, worker_run), relay_run, stop_waiter,
                    return_exceptions=True,
                )
            finally:
                self._relay = None

    @staticmethod
    async def _shutdown_worker(worker: Worker, worker_run: asyncio.Task[None]) -> None:
        if not worker_run.done():
            shutdown = asyncio.create_task(worker.shutdown())
            await asyncio.wait((worker_run, shutdown), return_when=asyncio.FIRST_COMPLETED)
            if worker_run.done() and not shutdown.done():
                # SDK 1.30 validate() can fail before its shutdown-complete event exists.
                shutdown.cancel()
            await asyncio.gather(shutdown, return_exceptions=True)
        await asyncio.gather(worker_run, return_exceptions=True)


async def main() -> None:
    process = TemporalWorkerProcess()
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, process.stop)
    try:
        await process.run()
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
        await process.aclose()


if __name__ == "__main__":
    asyncio.run(main())
