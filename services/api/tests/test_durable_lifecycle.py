import asyncio
from datetime import timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest

from services.api.app.config import Settings
from services.api.tests.test_durable_dispatch import FakeTransport
from services.worker import worker as worker_module
from services.worker.durable_contracts import (
    ADVANCE_ACTIVITY_NAME,
    HEARTBEAT_INTERVAL_SECONDS,
    INSPECT_ACTIVITY_NAME,
    SHUTDOWN_GRACE_SECONDS,
)
from services.worker.temporal_transport import TEMPORAL_DATA_CONVERTER
from services.worker.worker import TemporalWorkerProcess
from services.worker.workflow import RunWorkflow


class FakeEngine:
    def __init__(self, calls):
        self.calls = calls

    async def dispose(self):
        self.calls.append("dispose")


class FakeService:
    def __init__(self, calls):
        self.calls = calls
        self.closed = 0

    async def aclose(self):
        self.closed += 1
        self.calls.append("close_service")


class FakeSDKWorker:
    def __init__(self, calls, *, fatal=False):
        self.calls = calls
        self.fatal = fatal
        self.ready = asyncio.Event()
        self.cancel_requested = asyncio.Event()
        self.release = asyncio.Event()
        self.done = asyncio.Event()

    async def run(self):
        self.calls.append("poll")
        self.ready.set()
        if self.fatal:
            # Matches SDK validation failure before shutdown-complete can be set.
            raise OSError("/private/synthetic worker internals")
        await self.cancel_requested.wait()
        await self.release.wait()
        self.calls.append("receipt_drained")
        self.done.set()

    async def shutdown(self):
        self.calls.append("request_cancel")
        self.cancel_requested.set()
        await self.done.wait()


class FakeRelay:
    def __init__(self, calls, transport):
        self.calls = calls
        self.transport = transport
        self.stopped = asyncio.Event()

    def stop(self):
        if not self.stopped.is_set():
            self.calls.append("stop_relay")
            self.stopped.set()

    async def run(self):
        self.calls.append("start_relay")
        await self.stopped.wait()
        self.calls.append("drain_relay")


@pytest.fixture
def assembly(monkeypatch):
    calls = []
    service = FakeService(calls)
    engine = FakeEngine(calls)
    route_settings = Settings(
        _env_file=None, workflow_backend="local", temporal_address="example.test:7233",
    )
    workers = []
    relays = []

    class Client:
        identity = str(uuid4())
        data_converter = TEMPORAL_DATA_CONVERTER

        def close(self):
            pytest.fail("SDK client ownership does not imply a close method")

        aclose = close

    def transport():
        result = FakeTransport()
        result.client = Client()
        return result

    def session_factory():
        pytest.fail("The lifecycle fake must not use a database")

    def service_factory():
        calls.append("acquire_service")
        return service

    async def initialize_db(*, database_engine):
        assert database_engine is engine
        calls.append("init_db")

    async def connect(route, *, rpc_timeout_seconds):
        assert route == route_settings.temporal_route
        assert rpc_timeout_seconds == route_settings.temporal_rpc_timeout_seconds
        calls.append("connect")
        return transport()

    def make_worker(client, **kwargs):
        assert client.data_converter is TEMPORAL_DATA_CONVERTER
        assert kwargs["identity"] == client.identity
        assert kwargs["task_queue"] == route_settings.temporal_task_queue
        assert kwargs["workflows"] == [RunWorkflow]
        assert [fn.__temporal_activity_definition.name for fn in kwargs["activities"]] == [
            INSPECT_ACTIVITY_NAME, ADVANCE_ACTIVITY_NAME,
        ]
        for attribute in ("max_heartbeat_throttle_interval", "default_heartbeat_throttle_interval"):
            assert kwargs[attribute] == timedelta(seconds=HEARTBEAT_INTERVAL_SECONDS)
        assert kwargs["graceful_shutdown_timeout"] == timedelta(seconds=SHUTDOWN_GRACE_SECONDS)
        worker = FakeSDKWorker(calls)
        worker.accepting = kwargs["activities"][0].__self__._accepting
        workers.append(worker)
        return worker

    def make_relay(state, transport, **kwargs):
        assert state.factory is session_factory
        assert kwargs == {
            "poll_seconds": route_settings.temporal_dispatch_poll_seconds,
            "lease_seconds": route_settings.temporal_relay_lease_seconds,
            "concurrency": route_settings.temporal_relay_concurrency,
            "reconcile_seconds": route_settings.temporal_reconcile_seconds,
        }
        relay = FakeRelay(calls, transport)
        relays.append(relay)
        return relay

    monkeypatch.setattr(worker_module, "TemporalRelay", make_relay)
    monkeypatch.setattr(worker_module.db, "engine", engine)
    monkeypatch.setattr(worker_module.db, "SessionLocal", session_factory)
    monkeypatch.setattr(worker_module, "RELAY_RETRY_BACKOFF_SECONDS", (0.001, 0.002, 0.003))

    def process(**overrides):
        options = {
            "settings": route_settings, "service_factory": service_factory,
            "worker_factory": make_worker, "initialize_db": initialize_db, "connect": connect,
        }
        return TemporalWorkerProcess(**(options | overrides))

    return SimpleNamespace(
        calls=calls, service=service, engine=engine, workers=workers, relays=relays,
        process=process, connect=connect, make_worker=make_worker, transport=transport,
        session_factory=session_factory,
    )


async def wait_until(condition):
    async with asyncio.timeout(2):
        while not condition():
            await asyncio.sleep(0.001)


async def test_stop_during_local_admission_drains_before_owned_resources_and_close_is_shielded(
    assembly,
):
    process = assembly.process()
    running = asyncio.create_task(process.run())
    await wait_until(lambda: assembly.workers and assembly.workers[-1].ready.is_set())
    worker = assembly.workers[0]
    assert worker.accepting()
    first_close = asyncio.create_task(process.aclose())
    await worker.cancel_requested.wait()
    assert not worker.accepting() and not assembly.service.closed
    assert assembly.calls.index("stop_relay") < assembly.calls.index("request_cancel")
    first_close.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_close
    assert not running.done()
    second_close = asyncio.create_task(process.aclose())
    worker.release.set()
    await second_close
    await running
    await process.aclose()
    assert assembly.calls.count("request_cancel") == 1
    assert assembly.calls[-3:] == ["receipt_drained", "close_service", "dispose"]


async def test_connection_and_sdk_validation_failure_restart_on_same_route(assembly, caplog):
    attempts = 0

    async def connect(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise TimeoutError("private connection sentinel")
        return await assembly.connect(*args, **kwargs)

    def worker_factory(*args, **kwargs):
        worker = assembly.make_worker(*args, **kwargs)
        worker.fatal = len(assembly.workers) == 1
        return worker

    process = assembly.process(connect=connect, worker_factory=worker_factory)
    running = asyncio.create_task(process.run())
    await wait_until(lambda: len(assembly.workers) == 2 and assembly.workers[-1].ready.is_set())
    assert not assembly.workers[0].accepting()
    assert assembly.workers[1].accepting()
    assert attempts == 3 and len(assembly.relays) == 2
    assert assembly.relays[0].transport.route == assembly.relays[1].transport.route
    assert assembly.relays[0].stopped.is_set()
    assert not assembly.service.closed
    assert "private connection sentinel" not in caplog.text
    assert "private/synthetic" not in caplog.text
    assembly.workers[1].release.set()
    await process.aclose()
    await running
    assert assembly.calls.count("acquire_service") == 1
    assert assembly.calls.count("dispose") == 1


async def test_worker_construction_failure_closes_acquired_service_and_engine(assembly):
    def fail_worker(*args, **kwargs):
        raise ValueError("worker factory fixture error")

    process = assembly.process(worker_factory=fail_worker)
    with pytest.raises(ValueError, match="worker factory fixture error"):
        await process.run()
    assert assembly.calls == ["init_db", "acquire_service", "connect", "close_service", "dispose"]


async def test_partial_database_startup_releases_owned_pool_only(assembly):
    async def fail_init(*, database_engine):
        assert database_engine is assembly.engine
        raise OSError("synthetic schema failure")

    process = assembly.process(initialize_db=fail_init)
    with pytest.raises(OSError, match="synthetic schema failure"):
        await process.run()
    assert assembly.calls == ["dispose"]


async def test_borrowed_service_engine_transport_remain_borrowed(assembly):
    transport = assembly.transport()
    process = assembly.process(
        transport=transport, service=assembly.service, engine=assembly.engine,
        session_factory=assembly.session_factory,
    )
    running = asyncio.create_task(process.run())
    await wait_until(lambda: assembly.workers and assembly.workers[-1].ready.is_set())
    worker = assembly.workers[0]
    worker.release.set()
    await process.aclose()
    await running
    await process.aclose()
    assert assembly.relays[0].transport is transport
    assert "connect" not in assembly.calls and "acquire_service" not in assembly.calls
    assert "dispose" not in assembly.calls and not assembly.service.closed
    assert "receipt_drained" in assembly.calls
