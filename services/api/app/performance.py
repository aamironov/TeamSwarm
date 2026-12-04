"""Opt-in, bounded numeric measurements. Never accepts arbitrary metric labels or payloads."""
import asyncio
import math
import threading
import time
import tracemalloc
from collections import deque
from contextlib import contextmanager

PHASES = frozenset({
    "queue_wait", "claim", "context_revision", "context_build", "context_retrieval",
    "context", "provider", "limiter_wait", "retry", "fallback", "finalization",
    "endpoint", "lock_wait", "recovery", "provider_attempt", "request", "run", "sql",
    "loop_lag", "memory", "traversal", "usage", "chat",
})


class PerformanceRecorder:
    def __init__(self, enabled: bool = False, max_samples: int = 256) -> None:
        if not 1 <= max_samples <= 100_000:
            raise ValueError("max_samples must be in 1..100000")
        self.enabled = enabled
        self.max_samples = max_samples
        self._lock = threading.Lock()
        self._values: dict[str, tuple[int, float, deque]] = {}

    def record(self, phase: str, value: float) -> None:
        if phase not in PHASES:
            raise ValueError("Unknown performance phase")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError("Only numeric measurements are supported")
        if not math.isfinite(value) or value < 0:
            raise ValueError("Measurements must be finite and nonnegative")
        if not self.enabled:
            return
        with self._lock:
            count, total, samples = self._values.get(
                phase, (0, 0.0, deque(maxlen=self.max_samples))
            )
            samples.append(float(value))
            # Saturate aggregates rather than allow unbounded integer growth/infinity.
            self._values[phase] = (
                min(count + 1, 2**63 - 1), min(total + value, 1e300), samples
            )

    @contextmanager
    def measure(self, phase: str):
        if phase not in PHASES:
            raise ValueError("Unknown performance phase")
        if not self.enabled:
            yield
            return
        start = time.perf_counter()
        try:
            yield
        finally:
            self.record(phase, time.perf_counter() - start)

    def snapshot(self) -> dict[str, dict[str, int | float]]:
        with self._lock:
            result = {}
            for phase, (count, total, samples) in self._values.items():
                ordered = sorted(samples)
                result[phase] = {
                    "count": count, "total": total, "retained": len(ordered),
                    "p50": ordered[math.ceil(len(ordered) * .5) - 1],
                    "p95": ordered[math.ceil(len(ordered) * .95) - 1],
                    "max": ordered[-1],
                }
            return result

    @contextmanager
    def sql_hooks(self, engine):
        """Record DBAPI execution wall time; SELECT row counts are not inferred."""
        if not self.enabled:
            yield
            return
        from sqlalchemy import event

        attribute = f"_performance_started_{id(self)}"

        def before(conn, cursor, statement, parameters, context, executemany):
            setattr(context, attribute, time.perf_counter())

        def after(conn, cursor, statement, parameters, context, executemany):
            # A hook may be attached while another task already has a query in flight.
            started = getattr(context, attribute, None)
            if started is not None:
                self.record("sql", time.perf_counter() - started)

        target = getattr(engine, "sync_engine", engine)
        event.listen(target, "before_cursor_execute", before)
        event.listen(target, "after_cursor_execute", after)
        try:
            yield
        finally:
            event.remove(target, "before_cursor_execute", before)
            event.remove(target, "after_cursor_execute", after)

    async def monitor_loop(self, stop: asyncio.Event, interval: float = .005) -> None:
        if interval <= 0:
            raise ValueError("interval must be positive")
        while self.enabled and not stop.is_set():
            start = asyncio.get_running_loop().time()
            await asyncio.sleep(interval)
            self.record("loop_lag", max(0, asyncio.get_running_loop().time() - start - interval))

    @contextmanager
    def memory_probe(self):
        """Record Python allocation peak bytes; preserve an existing tracing owner."""
        if not self.enabled:
            yield
            return
        owned = not tracemalloc.is_tracing()
        if owned:
            tracemalloc.start()
        try:
            yield
        finally:
            self.record("memory", tracemalloc.get_traced_memory()[1])
            if owned:
                tracemalloc.stop()
