import asyncio
import json

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from services.api.app.performance import PHASES, PerformanceRecorder


def test_numeric_only_bounded_and_private():
    recorder = PerformanceRecorder(True, max_samples=3)
    for value in range(100):
        recorder.record("claim", value)
    snapshot = recorder.snapshot()
    assert snapshot["claim"] == {
        "count": 100, "total": 4950, "retained": 3, "p50": 98, "p95": 99, "max": 99,
    }
    for value in ("secret prompt", {}, True):
        with pytest.raises(TypeError):
            recorder.record("provider", value)
    for value in (float("nan"), float("inf"), -1):
        with pytest.raises(ValueError):
            recorder.record("provider", value)
    with pytest.raises(ValueError):
        recorder.record("secret path", 1)
    assert set(snapshot) <= PHASES
    assert "secret" not in json.dumps(snapshot)


def test_disabled_and_exception_measurement():
    recorder = PerformanceRecorder()
    with recorder.measure("provider"):
        recorder.record("sql", 4)
    assert recorder.snapshot() == {}
    recorder.enabled = True
    with pytest.raises(RuntimeError), recorder.measure("provider"):
        raise RuntimeError("private error")
    assert recorder.snapshot()["provider"]["count"] == 1


async def test_sql_hooks_remove_and_exclude_content():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    recorder = PerformanceRecorder(True)
    try:
        with recorder.sql_hooks(engine):
            async with engine.connect() as connection:
                assert await connection.scalar(text("select :value"), {"value": "private"})
        async with engine.connect() as connection:
            await connection.scalar(text("select 1"))
        assert recorder.snapshot()["sql"]["count"] == 1
        assert "private" not in json.dumps(recorder.snapshot())
    finally:
        await engine.dispose()


async def test_loop_probe_is_bounded():
    recorder = PerformanceRecorder(True, 2)
    stop = asyncio.Event()
    task = asyncio.create_task(recorder.monitor_loop(stop, .001))
    await asyncio.sleep(.02)
    stop.set()
    await task
    assert recorder.snapshot()["loop_lag"]["retained"] <= 2


def test_memory_probe_only_when_enabled():
    recorder = PerformanceRecorder()
    with recorder.memory_probe():
        pass
    assert recorder.snapshot() == {}
    recorder.enabled = True
    with recorder.memory_probe():
        value = bytearray(10000)
        assert len(value) == 10000
    assert recorder.snapshot()["memory"]["max"] >= 10000


async def test_sql_hooks_attach_during_inflight_query():
    import threading

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    recorder = PerformanceRecorder(True)
    started, release = threading.Event(), threading.Event()

    def pause():
        started.set()
        release.wait(5)
        return 1

    try:
        async with engine.connect() as connection:
            raw = await connection.get_raw_connection()
            await raw.driver_connection.create_function("pause", 0, pause)
            query = asyncio.create_task(connection.scalar(text("select pause()")))
            while not started.is_set():
                await asyncio.sleep(.001)
            with recorder.sql_hooks(engine):
                release.set()
                assert await query == 1
                # The partial first query is skipped; the next complete window is counted.
                assert await connection.scalar(text("select 1")) == 1
            assert recorder.snapshot()["sql"]["count"] == 1
    finally:
        release.set()
        await engine.dispose()
