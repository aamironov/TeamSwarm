"""Bounded, metadata-fresh local context, serialized with local workspace writes.

Stat manifests detect ordinary external changes; they are not filesystem snapshots.
All root guards live in worker threads, including after cancellation of an awaiter.
"""
import threading
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from .background import BoundedExecutor
from .code_context import IndexLimits, RepositoryCodeIndex
from .performance import PerformanceRecorder


@dataclass
class _Root:
    lock: threading.Lock = field(default_factory=threading.Lock)
    users: int = 0
    generation: int = 0


class CodeContextCache:
    def __init__(self, *, max_entries=8, max_bytes=64 * 1024 * 1024,
                 limits=None, recorder=None):
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("Cache bounds must be nonnegative")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.limits = limits or IndexLimits()
        self.recorder = recorder or PerformanceRecorder()
        self.executor = BoundedExecutor(max_workers=2, max_pending=16)
        self._lock = threading.Lock()
        self._roots = {}
        self._entries = OrderedDict()
        self._lookup_diagnostics = ContextVar("context_coverage", default=None)
        self.retained_bytes = 0
        # Bounded numeric diagnostics; never retain paths, prompts or source text.
        self.diagnostics = {"unstable_files": 0, "unstable_lookups": 0}

    @contextmanager
    def _guard(self, root):
        with self._lock:
            state = self._roots.setdefault(root, _Root())
            state.users += 1
        try:
            with state.lock:
                yield state
        finally:
            with self._lock:
                state.users -= 1
                if state.users == 0:
                    del self._roots[root]

    def _invalidate(self, root, state):
        # Called only while the root guard is held. An old job cannot publish
        # between these invalidations, even if its async waiter is cancelled.
        state.generation += 1
        with self._lock:
            for key in tuple(self._entries):
                if key[0] == root:
                    self.retained_bytes -= self._entries.pop(key).estimated_bytes

    async def mutate(self, root, function, /, *args, **kwargs):
        return await self.executor.run(self._mutate, root, function, args, kwargs)

    def _mutate(self, root, function, args, kwargs):
        root = Path(root).resolve()
        with self._guard(root) as state:
            self._invalidate(root, state)
            try:
                return function(*args, **kwargs)
            finally:
                self._invalidate(root, state)

    async def retrieve(self, root, query, max_files=500, limit=6, *, embedder=None):
        items, coverage = await self.executor.run(
            self._retrieve, root, query, max_files, limit, embedder
        )
        self._lookup_diagnostics.set(coverage)
        return items

    def lookup_diagnostics(self):
        """Numeric coverage for the calling async context's latest lookup."""
        return dict(self._lookup_diagnostics.get() or {})

    def _scan(self, root, max_files):
        with self.recorder.measure("context_revision"):
            return RepositoryCodeIndex.scan_manifest(root, max_files, limits=self.limits)

    def _retrieve(self, root, query, max_files, limit, embedder):
        root = Path(root).resolve()
        with self.recorder.measure("context"), self._guard(root) as state:
            generation = state.generation
            manifest = self._scan(root, max_files)
            key = (root, RepositoryCodeIndex.configuration_identity(manifest, embedder))
            with self._lock:
                previous = self._entries.get(key)
                if previous is not None:
                    self._entries.move_to_end(key)
            index = previous
            unstable = set()
            stable = index is not None and index.revision == manifest.revision
            if not stable:
                for _ in range(2):
                    with self.recorder.measure("context_build"):
                        index = RepositoryCodeIndex.build(
                            root, max_files, embedder, manifest=manifest,
                            previous=index, limits=self.limits,
                        )
                    after = self._scan(root, max_files)
                    if manifest == after:
                        unstable.clear()
                        stable = True
                        break
                    before_files = {f.relative_path: f.identity for f in manifest.files}
                    after_files = {f.relative_path: f.identity for f in after.files}
                    unstable = {p for p in before_files.keys() | after_files.keys()
                                if before_files.get(p) != after_files.get(p)}
                    manifest = after
                if stable and state.generation == generation:
                    self._retain(key, index)
                else:
                    with self._lock:
                        self.diagnostics["unstable_files"] = min(len(unstable), 2**31 - 1)
                        self.diagnostics["unstable_lookups"] = min(
                            self.diagnostics["unstable_lookups"] + 1, 2**31 - 1
                        )
            with self.recorder.measure("context_retrieval"):
                items = index.retrieve(query, limit)
            coverage = {name: min(count, 2**31 - 1)
                        for name, count in index.omission_counts.items()}
            coverage["unstable_files"] = min(len(unstable), 2**31 - 1)
            with self._lock:
                for name, count in coverage.items():
                    if name != "unstable_files":
                        self.diagnostics[name] = count
            return [item for item in items if item.metadata["path"] not in unstable], coverage

    def _retain(self, key, index):
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                self.retained_bytes -= old.estimated_bytes
            if not self.max_entries or index.estimated_bytes > self.max_bytes:
                return
            self._entries[key] = index
            self.retained_bytes += index.estimated_bytes
            while len(self._entries) > self.max_entries or self.retained_bytes > self.max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self.retained_bytes -= evicted.estimated_bytes

    async def aclose(self):
        await self.executor.aclose()
        with self._lock:
            self._entries.clear()
            self.retained_bytes = 0
