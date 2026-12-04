import asyncio
import threading

import pytest

from services.api.app.background import BoundedExecutor


async def test_cancelled_awaiter_holds_admission_until_thread_exits():
    executor = BoundedExecutor(1, 1)
    entered, release = threading.Event(), threading.Event()

    def blocked():
        entered.set()
        release.wait(5)

    first = asyncio.create_task(executor.run(blocked))
    try:
        while not entered.is_set():
            await asyncio.sleep(.001)
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        assert executor.pending == 1
        second = asyncio.create_task(executor.run(lambda: 42))
        await asyncio.sleep(.02)
        assert not second.done()
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second
        closing = asyncio.create_task(executor.aclose())
        await asyncio.sleep(.01)
        assert not closing.done()
        release.set()
        await closing
        assert executor.pending == 0
        with pytest.raises(RuntimeError):
            await executor.run(lambda: 1)
    finally:
        release.set()
        await executor.aclose()


async def test_exception_releases_capacity_and_close_is_idempotent():
    executor = BoundedExecutor(1, 2)

    def fail():
        raise ValueError("synthetic")

    with pytest.raises(ValueError):
        await executor.run(fail)
    assert await executor.run(lambda: 7) == 7
    await executor.aclose()
    await executor.aclose()


async def test_worker_concurrency_bound():
    executor = BoundedExecutor(2, 3)
    active = peak = 0
    lock = threading.Lock()
    release = threading.Event()

    def work():
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        release.wait(.03)
        with lock:
            active -= 1

    try:
        await asyncio.gather(*(executor.run(work) for _ in range(9)))
        assert peak == 2
    finally:
        release.set()
        await executor.aclose()
