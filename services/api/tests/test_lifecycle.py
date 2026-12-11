import asyncio
import threading
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from services.api.app import chat, db, main, runtime
from services.api.app.chat import ChatService
from services.api.app.models import TaskRecord, TemporalRunRecord
from services.api.app.providers import MockProvider
from services.api.app.runtime import QueueClaim, RunService
from services.api.app.schemas import ChatMessageInput, RunCreate


class ClosingProvider(MockProvider):
    def __init__(self, events):
        self.events = events
        self.closed = 0

    async def aclose(self):
        self.events.append("provider_closed")
        self.closed += 1


@pytest.mark.asyncio
@pytest.mark.parametrize("owned", [True, False])
async def test_run_close_drains_explicit_work_and_close_once(monkeypatch, owned):
    events = []
    provider = ClosingProvider(events)
    monkeypatch.setattr(runtime, "get_provider", lambda: provider)
    service = RunService() if owned else RunService(provider=provider)
    entered = asyncio.Event()

    async def claim(*args):
        return QueueClaim("queue", "run", "task")

    async def execute(*args):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            events.append("writer_drained")

    async def settle(*args):
        events.append("settled")

    async def finalize(*args):
        pass

    monkeypatch.setattr(service, "_claim_next", claim)
    monkeypatch.setattr(service, "_execute_task", execute)
    monkeypatch.setattr(service, "_settle_claim", settle)
    monkeypatch.setattr(service, "_finalize_run", finalize)
    job = asyncio.create_task(service.work_once("worker"))
    await entered.wait()
    await service.aclose()
    await service.aclose()
    assert job.done() and not service._operations
    assert events[:2] == ["writer_drained", "settled"]
    assert provider.closed == int(owned)
    if owned:
        assert events[-1] == "provider_closed"
    with pytest.raises(RuntimeError, match="closed"):
        await service.work_once("worker")


@pytest.mark.asyncio
async def test_run_close_cancels_inflight_provider_planning(monkeypatch):
    events = []
    provider = ClosingProvider(events)
    monkeypatch.setattr(runtime, "get_provider", lambda: provider)
    service = RunService()
    started = asyncio.Event()

    class Planner:
        async def generate(self, *args, **kwargs):
            started.set()
            try:
                await asyncio.Future()
            finally:
                events.append("planner_drained")

    monkeypatch.setattr(runtime, "get_task_generator", lambda *args: Planner())
    create = asyncio.create_task(service.create(RunCreate(objective="synthetic planning")))
    await asyncio.wait_for(started.wait(), 2)
    await service.aclose()
    assert create.cancelled() and events == ["planner_drained", "provider_closed"]


@pytest.mark.asyncio
async def test_chat_close_drains_send_and_context_after_close_awaiter_cancel(monkeypatch):
    events = []
    provider = ClosingProvider(events)
    monkeypatch.setattr(chat, "get_provider", lambda: provider)
    service = ChatService()
    entered, release = threading.Event(), threading.Event()

    def context():
        entered.set()
        assert release.wait(3)
        events.append("context_drained")

    async def send(*args):
        await service._context_executor.run(context)
        events.append("send_drained")

    async def get(*args):
        return None

    monkeypatch.setattr(service, "_send_message", send)
    monkeypatch.setattr(service, "get_chat", get)
    sending = asyncio.create_task(
        service.send_message("chat", ChatMessageInput(content="synthetic"))
    )
    while not entered.is_set():
        await asyncio.sleep(0.001)
    closing = asyncio.create_task(service.aclose())
    await asyncio.sleep(0.01)
    closing.cancel()
    await asyncio.sleep(0.01)
    assert not closing.done() and provider.closed == 0
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await closing
    await sending
    await service.aclose()
    assert events == ["context_drained", "send_drained", "provider_closed"]
    assert provider.closed == 1 and service._context_executor.pending == 0


@pytest.mark.asyncio
async def test_chat_borrowed_provider_is_not_closed():
    provider = ClosingProvider([])
    service = ChatService(provider=provider)
    await service.aclose()
    await service.aclose()
    assert provider.closed == 0


@pytest.mark.asyncio
async def test_lifespan_recreates_resources_and_cleans_startup_failure(monkeypatch, tmp_path):
    events = []
    providers = []
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'restart.db'}")
    monkeypatch.setattr(db, "engine", engine)

    def factory():
        provider = ClosingProvider(events)
        providers.append(provider)
        return provider

    async def init():
        await db.init_db()

    monkeypatch.setattr(runtime, "get_provider", factory)
    monkeypatch.setattr(chat, "get_provider", factory)
    monkeypatch.setattr(main, "init_db", init)
    monkeypatch.setattr(main, "service", RunService())
    monkeypatch.setattr(main, "chat_service", ChatService())
    first = main.service
    first_pool = engine.pool
    async with main.lifespan(main.app):
        assert main.service is first
        assert engine.pool.checkedin() == 1
    assert first_pool.checkedin() == engine.pool.checkedin() == 0
    assert all(provider.closed == 1 for provider in providers)
    second_pool = engine.pool
    async with main.lifespan(main.app):
        assert main.service is not first and not main.service._closed
        assert engine.pool.checkedin() == 1
    assert second_pool.checkedin() == engine.pool.checkedin() == 0
    assert len(providers) == 4 and all(provider.closed == 1 for provider in providers)

    async def fail():
        raise ValueError("synthetic startup failure")

    monkeypatch.setattr(main, "init_db", fail)
    with pytest.raises(ValueError, match="startup failure"):
        async with main.lifespan(main.app):
            pytest.fail("startup must fail")
    assert len(providers) == 6 and all(provider.closed == 1 for provider in providers)
    assert engine.pool.checkedin() == 0
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    None, "startup", "startup_cancel", "body_cancel", "run_close", "chat_close",
    "shutdown_cancel", "dispose",
])
async def test_lifespan_disposes_only_app_pool_after_services_drain(monkeypatch, tmp_path, failure):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'application.db'}")
    borrowed = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'borrowed.db'}")
    events = []
    closing, release, body_entered = asyncio.Event(), asyncio.Event(), asyncio.Event()
    monkeypatch.setattr(db, "engine", engine)
    sessions = async_sessionmaker(borrowed, expire_on_commit=False)
    monkeypatch.setattr(runtime, "SessionLocal", sessions)
    monkeypatch.setattr(chat, "SessionLocal", sessions)
    run_service = RunService(provider=MockProvider())
    chats = ChatService(provider=MockProvider())
    monkeypatch.setattr(main, "service", run_service)
    monkeypatch.setattr(main, "chat_service", chats)

    async def init():
        await db.init_db()
        if failure == "startup":
            raise ValueError("synthetic startup failure")
        if failure == "startup_cancel":
            raise asyncio.CancelledError

    monkeypatch.setattr(main, "init_db", init)

    def wrap_close(resource, name):
        original = resource.aclose

        async def close():
            if failure == "shutdown_cancel":
                closing.set()
                await release.wait()
            await original()
            # An active session here proves disposal follows service draining.
            async with engine.connect() as connection:
                assert await connection.scalar(text("SELECT 1")) == 1
            events.append(name)
            if failure == name:
                raise ValueError(f"synthetic {name} failure")

        monkeypatch.setattr(resource, "aclose", close)

    wrap_close(run_service, "run_close")
    wrap_close(chats, "chat_close")
    event.listen(engine.sync_engine, "engine_disposed", lambda _: events.append("dispose"))
    event.listen(borrowed.sync_engine, "engine_disposed", lambda _: events.append("borrowed"))
    original_dispose = type(engine).dispose
    if failure == "dispose":
        async def dispose(self, *args, **kwargs):
            await original_dispose(self, *args, **kwargs)
            if self is engine:
                raise ValueError("synthetic dispose failure")

        monkeypatch.setattr(type(engine), "dispose", dispose)

    async def live():
        async with main.lifespan(main.app):
            assert engine.pool.checkedin() == 1
            body_entered.set()
            if failure == "body_cancel":
                await asyncio.Future()

    old_pool = engine.pool
    try:
        async with borrowed.connect() as connection:
            await connection.execute(text("SELECT 1"))
        task = asyncio.create_task(live())
        if failure == "body_cancel":
            await asyncio.wait_for(body_entered.wait(), 2)
            task.cancel()
        elif failure == "shutdown_cancel":
            await asyncio.wait_for(closing.wait(), 2)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done() and "dispose" not in events
            release.set()
        if failure and failure.endswith("cancel"):
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        elif failure:
            with pytest.raises(ValueError, match=f"synthetic {failure} failure"):
                await asyncio.wait_for(task, 2)
        else:
            await asyncio.wait_for(task, 2)
        assert set(events[:2]) == {"run_close", "chat_close"}
        assert events[2:] == ["dispose"]
        assert old_pool.checkedin() == engine.pool.checkedin() == 0
        assert borrowed.pool.checkedin() == 1
        assert run_service._closed and chats._closed
        assert not run_service._operations and not run_service._jobs and not chats._operations
    finally:
        release.set()
        await borrowed.dispose()
        await original_dispose(engine)


@pytest.mark.asyncio
async def test_chat_close_cancels_hung_request_before_provider_close(monkeypatch):
    events = []
    provider = ClosingProvider(events)
    monkeypatch.setattr(chat, "get_provider", lambda: provider)
    service = ChatService()
    service._shutdown_grace_seconds = 0.01
    started = asyncio.Event()

    async def hung(*args):
        started.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.01)
            events.append("request_drained")

    monkeypatch.setattr(service, "_send_message", hung)
    task = asyncio.create_task(service.send_message("chat", ChatMessageInput(content="synthetic")))
    await started.wait()
    await asyncio.wait_for(service.aclose(), 1)
    assert task.cancelled() and events == ["request_drained", "provider_closed"]


@pytest.mark.asyncio
async def test_inline_shutdown_does_not_interrupt_child_cleanup(monkeypatch):
    events = []
    provider = ClosingProvider(events)
    monkeypatch.setattr(runtime, "get_provider", lambda: provider)
    service = RunService()
    entered = asyncio.Event()

    class TaskCountSession:
        async def scalar(self, statement):
            if statement.get_final_froms() == [TaskRecord.__table__]:
                return 3
            assert TemporalRunRecord.__tablename__ in str(statement)
            return None

    @asynccontextmanager
    async def sessions():
        yield TaskCountSession()

    async def claim(*args):
        return QueueClaim("queue", "run", "task")

    async def execute(*args):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            await asyncio.sleep(0.02)
            events.append("writer_drained")

    async def noop(*args):
        pass

    monkeypatch.setattr(service, "_claim_next", claim)
    monkeypatch.setattr(service, "_execute_task", execute)
    monkeypatch.setattr(service, "_settle_claim", noop)
    monkeypatch.setattr(service, "_finalize_run", noop)
    monkeypatch.setattr(runtime, "SessionLocal", sessions)
    service._jobs["run"] = asyncio.create_task(service.execute("run"))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        closing = asyncio.create_task(service.aclose())
        await asyncio.sleep(0.001)
        closing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 2)
    finally:
        await asyncio.wait_for(service.aclose(), 2)
    assert events[-1] == "provider_closed"
    assert events.count("writer_drained") >= 1
    assert not service._operations and not service._jobs


@pytest.mark.asyncio
async def test_external_worker_closes_service_on_cancellation(monkeypatch):
    from services.worker import local_worker

    events = []

    class WorkerService:
        def __init__(self, **kwargs):
            assert kwargs == {"inline_worker_enabled": False}

        async def work_once(self, worker_id):
            events.append("work")
            raise asyncio.CancelledError

        async def aclose(self):
            events.append("service_closed")

    async def init():
        pass

    monkeypatch.setattr(local_worker, "RunService", WorkerService)
    monkeypatch.setattr(local_worker, "init_db", init)
    with pytest.raises(asyncio.CancelledError):
        await local_worker.main()
    assert events == ["work", "service_closed"]
