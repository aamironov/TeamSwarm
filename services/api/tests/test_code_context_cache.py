import asyncio
import threading
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from services.api.app import runtime
from services.api.app.code_context import HashingEmbedder, IndexLimits, RepositoryCodeIndex
from services.api.app.code_context_cache import CodeContextCache
from services.api.app.performance import PerformanceRecorder
from services.api.app.providers import MockProvider, ProviderResult
from services.api.app.runtime import RunService
from services.api.app.tools import ToolGateway, ToolRequest


def source(root, name="alpha", filename="a.py"):
    path = root / filename
    path.write_text(f"def {name}():\n    return 123\n")
    return path


async def entered(event):
    async with asyncio.timeout(3):
        while not event.is_set():
            await asyncio.sleep(.001)


@pytest.mark.asyncio
async def test_fresh_full_path_reuses_build_and_unchanged_nodes(tmp_path, monkeypatch):
    source(tmp_path)
    original = RepositoryCodeIndex.build.__func__
    builds = []

    def build(cls, *args, **kwargs):
        result = original(cls, *args, **kwargs)
        builds.append(result)
        return result

    monkeypatch.setattr(RepositoryCodeIndex, "build", classmethod(build))
    cache = CodeContextCache(recorder=PerformanceRecorder(enabled=True))
    try:
        first = await cache.retrieve(tmp_path, "alpha")
        second = await cache.retrieve(tmp_path, "alpha")
        assert first == second and len(builds) == 1
        source(tmp_path, "beta", "b.py")
        await cache.retrieve(tmp_path, "alpha beta")
        assert builds[1].nodes[0] is builds[0].nodes[0]
        assert cache.recorder.snapshot()["context_revision"]["count"] == 5
        assert cache._roots == {}
    finally:
        await cache.aclose()


@pytest.mark.asyncio
async def test_external_edit_delete_rename_and_configuration(tmp_path):
    path = source(tmp_path)
    cache = CodeContextCache()
    try:
        first = await cache.retrieve(tmp_path, "alpha")
        source(tmp_path, "omega")
        changed = await cache.retrieve(tmp_path, "omega")
        assert changed[0].metadata["symbol"] == "omega"
        assert changed[0].metadata["index_revision"] != first[0].metadata["index_revision"]
        path.rename(tmp_path / "renamed.py")
        assert (await cache.retrieve(tmp_path, "omega"))[0].metadata["path"] == "renamed.py"
        assert await cache.retrieve(tmp_path, "omega", max_files=0) == []
        await cache.retrieve(tmp_path, "omega", embedder=HashingEmbedder(dimensions=16))
        cache.limits = IndexLimits(max_nodes=0)
        assert await cache.retrieve(tmp_path, "omega") == []
        path = tmp_path / "renamed.py"
        path.unlink()
        assert await cache.retrieve(tmp_path, "omega") == []
    finally:
        await cache.aclose()


@pytest.mark.asyncio
async def test_unstable_build_retries_once_and_omits_only_changed_files(tmp_path, monkeypatch):
    source(tmp_path, "alpha")
    source(tmp_path, "stable", "b.py")
    original = RepositoryCodeIndex.build.__func__
    count = 0

    def build(cls, *args, **kwargs):
        nonlocal count
        index = original(cls, *args, **kwargs)
        count += 1
        source(tmp_path, f"changed_{count}")
        return index

    monkeypatch.setattr(RepositoryCodeIndex, "build", classmethod(build))
    cache = CodeContextCache()
    try:
        items = await cache.retrieve(tmp_path, "alpha stable", limit=6)
        assert count == 2
        assert items and all(item.metadata["path"] == "b.py" for item in items)
        assert not cache._entries
        assert cache.diagnostics["unstable_files"] == 1
        assert cache.diagnostics["unstable_lookups"] == 1
    finally:
        await cache.aclose()


@pytest.mark.asyncio
async def test_singleflight_cancellation_loop_progress_and_close(tmp_path, monkeypatch):
    source(tmp_path)
    started, release = threading.Event(), threading.Event()
    original = RepositoryCodeIndex.build.__func__
    calls = 0

    def build(cls, *args, **kwargs):
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(3)
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(RepositoryCodeIndex, "build", classmethod(build))
    cache = CodeContextCache()
    first = asyncio.create_task(cache.retrieve(tmp_path, "alpha"))
    await entered(started)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    second = asyncio.create_task(cache.retrieve(tmp_path, "alpha"))
    await asyncio.sleep(.005)
    closing = asyncio.create_task(cache.aclose())
    await asyncio.sleep(.02)  # Unrelated async work and a heartbeat can progress.
    assert not second.done() and not closing.done()
    assert cache.executor.pending >= 1
    release.set()
    # Let second admission complete before close in an independently tested path.
    outcomes = await asyncio.gather(second, closing, return_exceptions=True)
    assert isinstance(outcomes[0], list)
    assert not isinstance(outcomes[1], BaseException)
    assert calls == 1
    assert cache.executor.pending == 0 and not cache._roots
    with pytest.raises(RuntimeError, match="closed"):
        await cache.retrieve(tmp_path, "alpha")


@pytest.mark.asyncio
async def test_cancelled_mutation_holds_guard_and_invalidates_failed_write(tmp_path):
    source(tmp_path)
    cache = CodeContextCache()
    await cache.retrieve(tmp_path, "alpha")
    started, release = threading.Event(), threading.Event()

    def write_then_fail():
        source(tmp_path, "new_symbol")
        started.set()
        assert release.wait(3)
        raise ValueError("synthetic partial write")

    mutation = asyncio.create_task(cache.mutate(tmp_path, write_then_fail))
    await entered(started)
    assert not cache._entries  # Invalidation happened before the side effect.
    mutation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await mutation
    lookup = asyncio.create_task(cache.retrieve(tmp_path, "new_symbol"))
    await asyncio.sleep(.02)
    assert not lookup.done()
    release.set()
    try:
        assert (await lookup)[0].metadata["symbol"] == "new_symbol"
        assert not cache._roots
    finally:
        await cache.aclose()


@pytest.mark.asyncio
async def test_lru_byte_caps_oversize_and_idle_state(tmp_path):
    roots = []
    for n in range(10):
        root = tmp_path / str(n)
        root.mkdir()
        source(root)
        roots.append(root)
    cache = CodeContextCache(max_entries=2)
    try:
        for root in roots:
            await cache.retrieve(root, "alpha")
        assert len(cache._entries) == 2 and not cache._roots
        assert cache.retained_bytes == sum(i.estimated_bytes for i in cache._entries.values())
        await cache.retrieve(roots[-2], "alpha")
        await cache.retrieve(roots[0], "alpha")
        assert [key[0] for key in cache._entries] == [roots[-2], roots[0]]
        cache.max_bytes = 1
        await cache.mutate(roots[0], lambda: None)
        await cache.retrieve(roots[0], "alpha")
        assert all(key[0] != roots[0] for key in cache._entries)
    finally:
        await cache.aclose()
    assert cache.retained_bytes == 0


@pytest.mark.asyncio
async def test_runtime_context_warm_path_and_tool_rollback(tmp_path, monkeypatch):
    source(tmp_path)
    service = RunService(provider=MockProvider(), inline_worker_enabled=False)
    settings = SimpleNamespace(code_context_enabled=True, code_context_max_files=500,
                               code_context_max_items=6)
    monkeypatch.setattr(runtime, "get_settings", lambda: settings)
    run = SimpleNamespace(attachments=[], skills=[], workspace_root=str(tmp_path), id="run")
    task = SimpleNamespace(objective="alpha", id="task")

    class Session:
        async def scalar(self, *args):
            return None

    try:
        first = await service._context_items(Session(), run, task)
        second = await service._context_items(Session(), run, task)
        assert first == second
        gateway = ToolGateway(tmp_path)
        request = ToolRequest(name="workspace.write_file", arguments={"path": "a.py", "content":
                              "def replacement():\n    return 42\n"}, idempotency_key="once")
        result = await service.code_context_cache.mutate(
            tmp_path, gateway.execute, request, ["tool:workspace.write_file"], True,
        )
        assert result.status == "succeeded"
        task.objective = "replacement"
        assert "replacement" in (await service._context_items(Session(), run, task))[0].text
        restored = await service.code_context_cache.mutate(
            tmp_path, gateway.rollback, result.rollback
        )
        assert restored.status == "succeeded"
        task.objective = "alpha"
        restored_items = await service._context_items(Session(), run, task)
        assert restored_items[0].text == first[0].text
        assert restored_items[0].metadata["index_revision"] != first[0].metadata["index_revision"]
        service.code_context_cache.limits = IndexLimits(max_nodes=0)
        emitted = []

        async def event(session, run, kind, message, task_id, metadata):
            emitted.append((kind, metadata))

        monkeypatch.setattr(service, "_event", event)
        assert await service._context_items(Session(), run, task) == []
        assert emitted[0][0] == "code_context_coverage"
        assert emitted[0][1]["nodes"] == 1
        assert all(isinstance(value, int) for value in emitted[0][1].values())
    finally:
        await service.code_context_cache.aclose()


@pytest.mark.asyncio
async def test_tool_loop_sums_all_optional_timings(monkeypatch):
    results = iter([
        ProviderResult('TOOL_CALL: {"name": "workspace.read_file", "arguments": {"path": "a.py"}}',
                       1, 2, "synthetic", **{field: 1 for field in runtime._PROVIDER_TIMINGS}),
        ProviderResult("done", 3, 4, "synthetic",
                       **{field: 2 for field in runtime._PROVIDER_TIMINGS}),
    ])

    class Provider:
        async def generate(self, *args):
            return next(results)

    @asynccontextmanager
    async def session(*args):
        yield None

    async def noop(*args, **kwargs):
        return None

    service = RunService(provider=Provider(), inline_worker_enabled=False)
    monkeypatch.setattr(runtime, "run_session", session)
    monkeypatch.setattr(runtime, "SessionLocal", session)
    monkeypatch.setattr(service, "_fence", noop)
    monkeypatch.setattr(service, "_enforce_tool_loop_budget", noop)

    async def tool(*args):
        return SimpleNamespace(status="succeeded", output="synthetic")

    monkeypatch.setattr(service, "_invoke_tool", tool)
    totals = {}
    try:
        result = await service._generate_with_tools(
            run_id="run", task_id="task", prompt="prompt", model="model", gateway=None,
            permissions=[], write_approved=False, max_calls=2, provider_timeout=5, profile="fast",
            timing_totals=totals,
        )
        assert result.text == "done" and result.input_tokens == 4 and result.output_tokens == 6
        assert all(getattr(result, field) == 3 for field in runtime._PROVIDER_TIMINGS)
        assert totals == {field: 3 for field in runtime._PROVIDER_TIMINGS}
        results = iter([
            ProviderResult("", 1, 2, "synthetic", request_seconds=.5),
            ProviderResult("recovered", 3, 4, "synthetic"),
        ])
        totals = {}
        arguments = dict(run_id="run", task_id="task", prompt="prompt", model="model",
                         gateway=None, permissions=[], write_approved=False, max_calls=0,
                         provider_timeout=5, profile="fast", timing_totals=totals)
        with pytest.raises(ValueError):
            await service._generate_with_tools(**arguments)
        recovered = await service._generate_with_tools(**arguments)
        assert recovered.request_seconds is None
        assert totals == {"request_seconds": .5}
    finally:
        await service.code_context_cache.aclose()


@pytest.mark.asyncio
async def test_changed_once_retry_returns_fresh_target(tmp_path, monkeypatch):
    source(tmp_path)
    original = RepositoryCodeIndex.build.__func__
    calls = 0

    def build(cls, *args, **kwargs):
        nonlocal calls
        index = original(cls, *args, **kwargs)
        calls += 1
        if calls == 1:
            source(tmp_path, "fresh_target")
        return index

    monkeypatch.setattr(RepositoryCodeIndex, "build", classmethod(build))
    cache = CodeContextCache()
    try:
        items = await cache.retrieve(tmp_path, "fresh_target")
        assert calls == 2 and items[0].metadata["symbol"] == "fresh_target"
        assert len(cache._entries) == 1
        assert cache.diagnostics["unstable_lookups"] == 0
    finally:
        await cache.aclose()


@pytest.mark.asyncio
async def test_concurrent_build_and_admission_bounds(tmp_path, monkeypatch):
    original = RepositoryCodeIndex.build.__func__
    release = threading.Event()
    active_lock = threading.Lock()
    active = peak = 0
    roots = []
    for n in range(20):
        root = tmp_path / str(n)
        root.mkdir()
        source(root)
        roots.append(root)

    def build(cls, *args, **kwargs):
        nonlocal active, peak
        with active_lock:
            active += 1
            peak = max(peak, active)
        try:
            assert release.wait(3)
            return original(cls, *args, **kwargs)
        finally:
            with active_lock:
                active -= 1

    monkeypatch.setattr(RepositoryCodeIndex, "build", classmethod(build))
    cache = CodeContextCache()
    jobs = [asyncio.create_task(cache.retrieve(root, "alpha")) for root in roots]
    try:
        await asyncio.sleep(.03)
        assert peak == 2 and cache.executor.pending == 16
        assert len(cache._roots) == 2
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        assert cache.executor.pending == 16  # Actual thread lifetime owns admission.
    finally:
        release.set()
        await cache.aclose()
    assert peak == 2 and not cache._roots and not cache._entries


@pytest.mark.asyncio
@pytest.mark.parametrize("shared", [True, False])
async def test_timing_recorders_count_each_response_once(shared, monkeypatch):
    provider_recorder = PerformanceRecorder(enabled=True)
    service_recorder = provider_recorder if shared else PerformanceRecorder(enabled=True)

    class Provider:
        recorder = provider_recorder

        async def generate(self, *args):
            self.recorder.record("request", .25)
            self.recorder.record("limiter_wait", .1)
            return ProviderResult("done", 1, 2, "synthetic", request_seconds=.25,
                                  limiter_wait_seconds=.1)

    @asynccontextmanager
    async def session(*args):
        yield None

    async def noop(*args, **kwargs):
        pass

    service = RunService(
        provider=Provider(), recorder=service_recorder, inline_worker_enabled=False
    )
    monkeypatch.setattr(runtime, "run_session", session)
    monkeypatch.setattr(runtime, "SessionLocal", session)
    monkeypatch.setattr(service, "_fence", noop)
    monkeypatch.setattr(service, "_enforce_tool_loop_budget", noop)
    try:
        result = await service._generate_with_tools(
            run_id="run", task_id="task", prompt="prompt", model="model", gateway=None,
            permissions=[], write_approved=False, max_calls=0, provider_timeout=5, profile="fast",
        )
        assert result.request_seconds == .25
        assert result.retry_seconds is None
        assert service_recorder.snapshot()["request"]["count"] == 1
        assert service_recorder.snapshot()["limiter_wait"]["count"] == 1
    finally:
        await service.code_context_cache.aclose()


@pytest.mark.asyncio
async def test_concurrent_root_coverage_stays_in_calling_task(tmp_path):
    small = tmp_path / "small"
    large = tmp_path / "large"
    small.mkdir()
    large.mkdir()
    source(small)
    (large / "large.py").write_text("x" * 1000)
    cache = CodeContextCache(limits=IndexLimits(max_file_bytes=100))

    async def lookup(root):
        await cache.retrieve(root, "alpha")
        await asyncio.sleep(.01)
        return cache.lookup_diagnostics()

    try:
        first, second = await asyncio.gather(lookup(small), lookup(large))
        assert first["file_bytes"] == 0
        assert second["file_bytes"] == 1
        assert cache.lookup_diagnostics() == {}  # Other tasks never mutate this context.
    finally:
        await cache.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["workspace.write_file", "workspace.run_command"])
async def test_runtime_mutating_tool_failure_invalidates(tmp_path, monkeypatch, tool_name):
    source(tmp_path)
    service = RunService(provider=MockProvider(), inline_worker_enabled=False)
    await service.code_context_cache.retrieve(tmp_path, "alpha")

    class Session:
        async def get(self, *args):
            return None

    @asynccontextmanager
    async def session(*args):
        yield Session()

    async def noop(*args):
        pass

    def execute(*args):
        assert not service.code_context_cache._entries
        source(tmp_path, "after_failure")
        return SimpleNamespace(status="failed")

    monkeypatch.setattr(runtime, "run_session", session)
    monkeypatch.setattr(runtime, "SessionLocal", session)
    monkeypatch.setattr(service, "_fence", noop)
    gateway = SimpleNamespace(workspace_root=tmp_path, execute=execute)
    try:
        result = await service._invoke_tool(
            "run", "task", gateway, ToolRequest(name=tool_name), [], False,
        )
        assert result.status == "failed" and not service.code_context_cache._entries
        items = await service.code_context_cache.retrieve(tmp_path, "after_failure")
        assert items[0].metadata["symbol"] == "after_failure"
    finally:
        await service.code_context_cache.aclose()


@pytest.mark.asyncio
async def test_runtime_rollback_invalidates(tmp_path, monkeypatch):
    source(tmp_path, "modified")
    service = RunService(provider=MockProvider(), inline_worker_enabled=False)
    await service.code_context_cache.retrieve(tmp_path, "modified")
    call = SimpleNamespace(rollback_json={}, task_id="task", tool_name="workspace.write_file",
                           result_hash="synthetic", rollback_status="pending")

    class Session:
        async def scalars(self, *args):
            return SimpleNamespace(all=lambda: [call])

    def rollback(*args):
        assert not service.code_context_cache._entries
        source(tmp_path, "restored")
        return SimpleNamespace(status="succeeded", output="synthetic")

    async def noop(*args):
        pass

    gateway = SimpleNamespace(workspace_root=tmp_path, rollback=rollback)
    monkeypatch.setattr(runtime, "ToolGateway", lambda *args, **kwargs: gateway)
    monkeypatch.setattr(service, "_event", noop)
    try:
        await service._rollback_workspace_changes(
            Session(), SimpleNamespace(id="run", workspace_root=str(tmp_path))
        )
        assert call.rollback_status == "succeeded"
        items = await service.code_context_cache.retrieve(tmp_path, "restored")
        assert items[0].metadata["symbol"] == "restored"
    finally:
        await service.code_context_cache.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("interruption", ["none", "cancel", "expired", "capability"])
async def test_context_preparation_releases_sqlite_writer_and_refences(
    tmp_path, monkeypatch, interruption,
):
    from datetime import UTC, datetime, timedelta

    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from services.api.app.config import Settings
    from services.api.app.db import Base
    from services.api.app.models import (
        ContextManifestRecord,
        QueueItemRecord,
        TaskCapabilityRecord,
        TraceEventRecord,
        UsageRecord,
    )
    from services.api.app.schemas import RunCreate
    from services.api.tests.test_runtime import UnchangedVersionControl

    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path}/context-progress.db", connect_args={"timeout": .05}
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    settings = Settings(_env_file=None, provider_mode="mock", response_cache_enabled=False,
                        project_context_roots=str(tmp_path), code_context_enabled=True)
    monkeypatch.setattr(runtime, "SessionLocal", factory)
    monkeypatch.setattr(runtime, "get_settings", lambda: settings)
    service = RunService(MockProvider(), False, UnchangedVersionControl())
    started, release = asyncio.Event(), asyncio.Event()

    async def paused(*args):
        started.set()
        await release.wait()
        return []

    monkeypatch.setattr(service.code_context_cache, "retrieve", paused)
    execution = None
    try:
        first = await service.create(RunCreate(objective="alpha", workspace_root=str(tmp_path)))
        other = await service.create(RunCreate(objective="unrelated"))
        claim = await service._claim_next("first", first.id)
        token = runtime._claim_context.set((claim, "first"))
        try:
            execution = asyncio.create_task(service._execute_task(first.id, claim.task_id))
        finally:
            runtime._claim_context.reset(token)
        await asyncio.wait_for(started.wait(), 2)
        # Genuine writes on independent sessions must finish before context is released.
        assert await asyncio.wait_for(service._heartbeat_claim(claim, "first"), 1)
        unrelated = await asyncio.wait_for(service._claim_next("other", other.id), 1)
        assert unrelated and unrelated.run_id == other.id and not execution.done()
        if interruption == "cancel":
            await service.cancel(first.id)
        elif interruption == "expired":
            async with factory() as session:
                item = await session.get(QueueItemRecord, claim.queue_item_id)
                item.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
                await session.commit()
        elif interruption == "capability":
            async with factory() as session:
                capability = await session.scalar(select(TaskCapabilityRecord).where(
                    TaskCapabilityRecord.task_id == claim.task_id))
                capability.permissions = []
                await session.commit()
        release.set()
        if interruption in {"cancel", "expired"}:
            with pytest.raises(runtime.LostLease):
                await execution
        else:
            await execution
        async with factory() as session:
            manifests = await session.scalar(select(func.count()).select_from(
                ContextManifestRecord).where(ContextManifestRecord.run_id == first.id))
            usage = await session.scalar(select(func.count()).select_from(UsageRecord).where(
                UsageRecord.run_id == first.id))
            reserved = await session.scalar(
                select(func.count()).select_from(TraceEventRecord).where(
                    TraceEventRecord.run_id == first.id, TraceEventRecord.kind == "usage_reserved"))
            assert (manifests, usage, reserved) == ((1, 1, 1) if interruption == "none"
                                                  else (0, 0, 0))
    finally:
        release.set()
        if execution is not None:
            execution.cancel()
            await asyncio.gather(execution, return_exceptions=True)
        await service.aclose()
        await engine.dispose()
