"""Bounded hybrid retrieval for Python repository context."""

from __future__ import annotations

import ast
import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .context import ContextItem

TERM_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
SKIPPED_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "__pycache__",
    "node_modules",
    "site-packages",
    "venv",
}


def _terms(value: str) -> set[str]:
    terms: set[str] = set()
    for token in TERM_PATTERN.findall(value):
        lowered = token.casefold()
        terms.add(lowered)
        terms.update(part for part in lowered.split("_") if part)
    return terms


class EmbeddingProvider(Protocol):
    """Versioned embedding contract used by repository indexes and queries."""

    version: str

    def embed(self, value: str) -> tuple[float, ...]: ...


class HashingEmbedder:
    """Dependency-free embeddings for local, deterministic semantic recall.

    Word features preserve exact concepts while character trigrams connect
    morphological variants such as ``normalize`` and ``normalization``. The
    interface can later be replaced by a learned embedding adapter without
    changing index or manifest contracts.
    """

    version = "feature-hash-word-trigram-v1"

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions <= 0:
            raise ValueError("Embedding dimensions must be positive.")
        self.dimensions = dimensions

    def embed(self, value: str) -> tuple[float, ...]:
        vector = [0.0] * self.dimensions
        words = sorted(_terms(value))
        features: list[tuple[str, float]] = [(f"word:{word}", 2.0) for word in words]
        for word in words:
            if len(word) >= 4:
                padded = f"^{word}$"
                features.extend(
                    (f"tri:{padded[index:index + 3]}", 0.35)
                    for index in range(len(padded) - 2)
                )
        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign * weight
        magnitude = math.sqrt(sum(component * component for component in vector))
        if magnitude == 0:
            return tuple(vector)
        return tuple(component / magnitude for component in vector)


def _similarity(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions do not match.")
    return max(0.0, sum(a * b for a, b in zip(left, right)))


@dataclass(frozen=True)
class IndexLimits:
    max_file_bytes: int = 1024 * 1024
    max_source_bytes: int = 8 * 1024 * 1024
    max_nodes: int = 4096

    def __post_init__(self) -> None:
        if min(self.max_file_bytes, self.max_source_bytes, self.max_nodes) < 0:
            raise ValueError("Index limits must be nonnegative.")


@dataclass(frozen=True)
class SelectedFile:
    path: Path
    relative_path: str
    identity: tuple[int, int, int, int, int]

    @property
    def size(self) -> int:
        return self.identity[2]


@dataclass(frozen=True)
class SelectedFileManifest:
    root: Path
    files: tuple[SelectedFile, ...]
    revision: str
    max_files: int
    limits: IndexLimits


@dataclass(frozen=True)
class CodeNode:
    id: str
    path: str
    symbol: str
    kind: str
    text: str
    contextual_header: str
    embedding: tuple[float, ...]
    start_line: int
    end_line: int
    references: frozenset[str]


class RepositoryCodeIndex:
    """In-memory hybrid index with lexical, embedding, and graph rankings."""

    version = "python-hybrid-graph-v3"
    reciprocal_rank_constant = 60
    semantic_floor = 0.08
    max_rerank_candidates = 24

    def __init__(
        self,
        root: Path,
        nodes: list[CodeNode],
        revision: str,
        embedder: EmbeddingProvider,
        *,
        lexical_terms: dict[str, tuple[set[str], set[str], set[str]]] | None = None,
    ) -> None:
        self.root = root
        self.nodes = nodes
        self.revision = revision
        self.embedding_version = embedder.version
        self._embedder = embedder
        self._by_symbol: dict[str, set[str]] = {}
        self._by_id = {node.id: node for node in nodes}
        self.manifest: SelectedFileManifest | None = None
        self.config_identity: tuple = ()
        self.omission_counts: dict[str, int] = {}
        self._file_nodes: dict[str, tuple[CodeNode, ...]] = {}
        self._file_node_counts: dict[str, int] = {}
        lexical_terms = lexical_terms or {}
        self._lexical_terms = {}
        for node in nodes:
            cached_terms = lexical_terms.get(node.id)
            self._lexical_terms[node.id] = cached_terms if cached_terms is not None else (
                _terms(node.symbol), _terms(node.path), _terms(node.text)
            )
        self.estimated_bytes = sum(
            len(node.text.encode()) + len(node.contextual_header.encode())
            + len(node.embedding) * 32
            + sum(len(term) + 64 for terms in self._lexical_terms[node.id] for term in terms)
            for node in nodes
        )
        self._callers_by_symbol: dict[str, set[str]] = {}
        for node in nodes:
            self._by_symbol.setdefault(node.symbol.casefold(), set()).add(node.id)
            for reference in node.references:
                self._callers_by_symbol.setdefault(reference, set()).add(node.id)

    @staticmethod
    def _paths(root: Path, max_files: int) -> list[Path]:
        # Sorting Path objects compares components (a/x.py precedes a.py).
        # Prune before descent; never enumerate ignored subtree contents.
        paths: list[Path] = []
        for directory, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [name for name in dirs if name not in SKIPPED_PARTS]
            paths.extend(
                Path(directory) / name
                for name in files
                if name.endswith(".py") and name not in SKIPPED_PARTS
            )
            # rglob also selects matching directories; retain that cap behavior.
            paths.extend(Path(directory) / name for name in dirs if name.endswith(".py"))
        return sorted(paths)[:max_files]

    @classmethod
    def scan_manifest(
        cls, root: Path, max_files: int = 500, *, limits: IndexLimits | None = None
    ) -> SelectedFileManifest:
        """Scan once; callers may pass this immutable manifest directly to build.

        Stat identity detects ordinary edits, not an atomic filesystem snapshot.
        Runtime publication must validate a second manifest after building.
        """
        root = root.resolve()
        limits = limits or IndexLimits()
        files: list[SelectedFile] = []
        revision_hasher = hashlib.sha256()
        for path in cls._paths(root, max_files):
            try:
                stat = path.stat()
            except OSError:
                continue
            relative = path.relative_to(root).as_posix()
            identity = (
                stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            )
            files.append(SelectedFile(path, relative, identity))
            revision_hasher.update(f"{relative}:{identity}".encode())
        return SelectedFileManifest(root, tuple(files), revision_hasher.hexdigest(),
                                    max_files, limits)

    @classmethod
    def workspace_revision(cls, root: Path, max_files: int = 500) -> str:
        return cls.scan_manifest(root, max_files).revision

    @classmethod
    def configuration_identity(
        cls, manifest: SelectedFileManifest, embedder: EmbeddingProvider | None = None
    ) -> tuple:
        """Hashable cache/reuse identity; embedding versions identify model options."""
        embedder = embedder or HashingEmbedder()
        return (
            str(manifest.root), manifest.max_files, cls.version, embedder.version,
            getattr(embedder, "dimensions", None), manifest.limits, tuple(sorted(SKIPPED_PARTS)),
        )

    @classmethod
    def build(
        cls,
        root: Path,
        max_files: int = 500,
        embedder: EmbeddingProvider | None = None,
        *,
        manifest: SelectedFileManifest | None = None,
        previous: RepositoryCodeIndex | None = None,
        limits: IndexLimits | None = None,
    ) -> RepositoryCodeIndex:
        """Build bounded chunks, optionally reusing an earlier index per unchanged file.

        A supplied manifest owns selection/cap/limits and avoids another scan.
        No filesystem snapshot or runtime cache publication is performed here.
        Omission counts count files except ``nodes``, which counts definitions.
        """
        root = root.resolve()
        embedder = embedder or HashingEmbedder()
        if manifest is None:
            manifest = cls.scan_manifest(root, max_files, limits=limits)
        elif manifest.root != root or (limits is not None and limits != manifest.limits):
            raise ValueError("Manifest root or limits do not match the build.")
        limits = manifest.limits
        config_identity = cls.configuration_identity(manifest, embedder)
        reusable = previous is not None and previous.config_identity == config_identity
        old_files = {
            entry.relative_path: entry.identity
            for entry in previous.manifest.files
        } if reusable and previous.manifest else {}
        nodes: list[CodeNode] = []
        lexical_terms: dict[str, tuple[set[str], set[str], set[str]]] = {}
        file_nodes: dict[str, tuple[CodeNode, ...]] = {}
        file_node_counts: dict[str, int] = {}
        omissions = dict(file_bytes=0, build_bytes=0, nodes=0, unreadable=0, invalid_source=0)
        source_bytes = 0
        for entry in manifest.files:
            relative = entry.relative_path
            if entry.size > limits.max_file_bytes:
                omissions["file_bytes"] += 1
                continue
            if source_bytes + entry.size > limits.max_source_bytes:
                omissions["build_bytes"] += 1
                continue
            source_bytes += entry.size
            start_node = len(nodes)
            remaining = limits.max_nodes - start_node
            if (reusable and old_files.get(relative) == entry.identity
                    and relative in previous._file_nodes
                    and len(previous._file_nodes[relative]) >= min(
                        remaining, previous._file_node_counts[relative])):
                cached = previous._file_nodes[relative]
                total_nodes = previous._file_node_counts[relative]
                nodes.extend(cached[:remaining])
                lexical_terms.update(
                    (node.id, previous._lexical_terms[node.id]) for node in cached[:remaining]
                )
                file_nodes[relative] = tuple(nodes[start_node:])
                file_node_counts[relative] = total_nodes
                omissions["nodes"] += max(0, total_nodes - remaining)
                continue
            try:
                with entry.path.open("rb") as stream:
                    # One sentinel byte detects growth without trusting new file size.
                    raw = stream.read(entry.size + 1)
                if len(raw) > entry.size:
                    omissions["unreadable"] += 1
                    continue
                source = raw.decode("utf-8")
                tree = ast.parse(source)
            except OSError:
                omissions["unreadable"] += 1
                continue
            except (SyntaxError, UnicodeDecodeError, ValueError, RecursionError):
                omissions["invalid_source"] += 1
                continue
            total_nodes = 0
            lines = source.splitlines()
            for item in ast.walk(tree):
                if not isinstance(item, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                total_nodes += 1
                if len(nodes) >= limits.max_nodes:
                    continue
                start = item.lineno
                end = min(getattr(item, "end_lineno", start), start + 119)
                excerpt = "\n".join(lines[start - 1 : end])[:12_000]
                references = frozenset(
                    child.func.id.casefold()
                    for child in ast.walk(item)
                    if isinstance(child, ast.Call) and isinstance(child.func, ast.Name)
                )
                kind = "class" if isinstance(item, ast.ClassDef) else "function"
                signature = lines[start - 1].strip() if lines else item.name
                docstring = (ast.get_docstring(item) or "").splitlines()
                summary = f" Purpose: {docstring[0][:300]}" if docstring else ""
                header = (
                    f"Python {kind} {item.name} in {relative}. "
                    f"Signature: {signature}.{summary}"
                )
                nodes.append(
                    CodeNode(
                        id=f"{relative}:{item.name}:{start}",
                        path=relative,
                        symbol=item.name,
                        kind=kind,
                        text=excerpt,
                        contextual_header=header,
                        embedding=embedder.embed(f"{header}\n{excerpt}"),
                        start_line=start,
                        end_line=end,
                        references=references,
                    )
                )
            file_nodes[relative] = tuple(nodes[start_node:])
            file_node_counts[relative] = total_nodes
            omissions["nodes"] += max(0, total_nodes - remaining)
        index = cls(root, nodes, manifest.revision, embedder, lexical_terms=lexical_terms)
        index.manifest = manifest
        index.config_identity = config_identity
        index.omission_counts = omissions
        index._file_nodes = file_nodes
        index._file_node_counts = file_node_counts
        return index

    @staticmethod
    def _rank(scores: dict[str, float]) -> list[str]:
        return [
            item_id
            for item_id, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))
            if score > 0
        ]

    def _graph_scores(self, seed_ids: list[str]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for seed_rank, seed_id in enumerate(seed_ids, start=1):
            seed = self._by_id[seed_id]
            neighbor_ids = set(self._callers_by_symbol.get(seed.symbol.casefold(), set()))
            for reference in seed.references:
                neighbor_ids.update(self._by_symbol.get(reference, set()))
            for neighbor_id in neighbor_ids:
                if neighbor_id != seed_id:
                    scores[neighbor_id] = max(scores.get(neighbor_id, 0), 1 / seed_rank)
        return scores

    def retrieve(
        self,
        query: str,
        limit: int = 6,
        embedder: EmbeddingProvider | None = None,
    ) -> list[ContextItem]:
        query_terms = _terms(query)
        if not query_terms or not self.nodes or limit <= 0:
            return []
        embedder = embedder or self._embedder
        if embedder.version != self.embedding_version:
            raise ValueError("Query embedder version does not match the repository index.")
        query_embedding = embedder.embed(query)
        lexical_scores: dict[str, float] = {}
        semantic_scores: dict[str, float] = {}
        exact_scores: dict[str, float] = {}
        for node in self.nodes:
            symbol_terms, path_terms, text_terms = self._lexical_terms[node.id]
            lexical = (
                8 * len(query_terms & symbol_terms)
                + 4 * len(query_terms & path_terms)
                + len(query_terms & text_terms)
            )
            exact = 1.0 if node.symbol.casefold() in query.casefold() else 0.0
            if exact:
                lexical += 12
                exact_scores[node.id] = exact
            if lexical:
                lexical_scores[node.id] = float(lexical)
            semantic = _similarity(query_embedding, node.embedding)
            if semantic >= self.semantic_floor:
                semantic_scores[node.id] = semantic

        seed_ids = list(
            dict.fromkeys(self._rank(lexical_scores)[:3] + self._rank(semantic_scores)[:3])
        )
        graph_scores = self._graph_scores(seed_ids)
        rankings = {
            "lexical": self._rank(lexical_scores),
            "semantic": self._rank(semantic_scores),
            "graph": self._rank(graph_scores),
        }
        weights = {"lexical": 1.0, "semantic": 0.9, "graph": 0.75}
        fused_scores: dict[str, float] = {}
        for signal, ranking in rankings.items():
            for rank, item_id in enumerate(ranking, start=1):
                fused_scores[item_id] = fused_scores.get(item_id, 0) + weights[signal] / (
                    self.reciprocal_rank_constant + rank
                )

        pool_limit = min(self.max_rerank_candidates, max(limit, limit * 4))
        fused_ranking = self._rank(fused_scores)[:pool_limit]
        max_lexical = max(lexical_scores.values(), default=1.0)
        max_graph = max(graph_scores.values(), default=1.0)
        reranked: list[tuple[float, str]] = []
        seen_content: set[str] = set()
        for item_id in fused_ranking:
            node = self._by_id[item_id]
            content_hash = hashlib.sha256(node.text.encode()).hexdigest()
            if content_hash in seen_content:
                continue
            seen_content.add(content_hash)
            rerank_score = (
                fused_scores[item_id] * 20
                + lexical_scores.get(item_id, 0) / max_lexical
                + semantic_scores.get(item_id, 0)
                + 0.15 * graph_scores.get(item_id, 0) / max_graph
                + 2 * exact_scores.get(item_id, 0)
            )
            reranked.append((rerank_score, item_id))
        reranked.sort(key=lambda item: (-item[0], self._by_id[item[1]].path, item[1]))

        results: list[ContextItem] = []
        for rerank_score, item_id in reranked[:limit]:
            node = self._by_id[item_id]
            signals = {
                "exact": exact_scores.get(item_id, 0),
                "graph": graph_scores.get(item_id, 0) / max_graph,
                "lexical": lexical_scores.get(item_id, 0) / max_lexical,
                "semantic": semantic_scores.get(item_id, 0),
            }
            active_signals = [name for name, score in signals.items() if score > 0]
            winning_signal = max(signals, key=signals.get)
            results.append(
                ContextItem(
                    id=f"code:{node.id}",
                    source="workspace_code",
                    text=f"[{node.contextual_header}]\n{node.text}",
                    priority=min(79, 40 + round(rerank_score * 10)),
                    authority=60,
                    metadata={
                        "contextual_header": node.contextual_header,
                        "embedding_version": self.embedding_version,
                        "end_line": str(node.end_line),
                        "index_revision": self.revision,
                        "index_version": self.version,
                        "kind": node.kind,
                        "path": node.path,
                        "retrieval_score": f"{rerank_score:.6f}",
                        "retrieval_signal": winning_signal,
                        "retrieval_signals": ",".join(active_signals),
                        "start_line": str(node.start_line),
                        "symbol": node.symbol,
                    },
                )
            )
        return results
