"""Owned bounded thread work whose admission survives cancellation of its awaiter."""
import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from functools import partial


class BoundedExecutor:
    def __init__(self, max_workers: int = 2, max_pending: int = 16) -> None:
        if max_workers < 1 or max_pending < max_workers:
            raise ValueError("Require 1 <= max_workers <= max_pending")
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="context")
        self._slots = asyncio.Semaphore(max_pending)
        self._pending: set[asyncio.Future] = set()
        self._closed = False
        self._loop = None

    @property
    def pending(self) -> int:
        return len(self._pending)

    async def run(self, function, /, *args, **kwargs):
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        if loop is not self._loop:
            raise RuntimeError("Executor belongs to another event loop")
        if self._closed:
            raise RuntimeError("Executor is closed")
        await self._slots.acquire()
        if self._closed:
            self._slots.release()
            raise RuntimeError("Executor is closed")
        try:
            call = partial(function, *args, **kwargs)
            future = loop.run_in_executor(self._executor, contextvars.copy_context().run, call)
        except BaseException:
            self._slots.release()
            raise
        self._pending.add(future)

        def finished(done):
            self._pending.discard(done)
            self._slots.release()
            # Retrieve orphaned exceptions when the original waiter was cancelled.
            if not done.cancelled():
                done.exception()

        future.add_done_callback(finished)
        return await asyncio.shield(future)

    async def aclose(self) -> None:
        self._closed = True
        # Shield each future: cancellation of shutdown cannot free admission early.
        while self._pending:
            await asyncio.gather(*(asyncio.shield(job) for job in tuple(self._pending)),
                                 return_exceptions=True)
        self._executor.shutdown(wait=True)
