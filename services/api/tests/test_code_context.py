from services.api.app.code_context import RepositoryCodeIndex


def test_code_index_combines_symbol_search_with_call_graph_expansion(tmp_path) -> None:
    source = tmp_path / "orders.py"
    source.write_text(
        "def normalize_payload(raw):\n"
        "    return raw.strip()\n\n"
        "def process_order(raw):\n"
        "    return normalize_payload(raw)\n",
        encoding="utf-8",
    )

    index = RepositoryCodeIndex.build(tmp_path)
    results = index.retrieve("Update process_order", limit=2)

    assert [item.metadata["symbol"] for item in results] == [
        "process_order",
        "normalize_payload",
    ]
    assert all(item.source == "workspace_code" for item in results)
    assert results[0].metadata["path"] == "orders.py"
    assert results[0].metadata["index_revision"] == index.revision


def test_code_index_revision_changes_when_workspace_changes(tmp_path) -> None:
    source = tmp_path / "feature.py"
    source.write_text("def before():\n    return 1\n", encoding="utf-8")
    first = RepositoryCodeIndex.workspace_revision(tmp_path)

    source.write_text("def after_change():\n    return 200\n", encoding="utf-8")
    second = RepositoryCodeIndex.workspace_revision(tmp_path)

    assert first != second


def test_hybrid_index_recalls_morphological_matches_and_records_signal_provenance(
    tmp_path,
) -> None:
    source = tmp_path / "payloads.py"
    source.write_text(
        "def normalize_payload(raw):\n"
        "    return raw.strip().lower()\n\n"
        "def process_order(raw):\n"
        "    return normalize_payload(raw)\n",
        encoding="utf-8",
    )

    index = RepositoryCodeIndex.build(tmp_path)
    results = index.retrieve("Repair normalization", limit=2)

    assert [item.metadata["symbol"] for item in results] == [
        "normalize_payload",
        "process_order",
    ]
    assert results[0].metadata["retrieval_signal"] == "semantic"
    assert "semantic" in results[0].metadata["retrieval_signals"]
    assert "graph" in results[1].metadata["retrieval_signals"]
    assert results[0].metadata["embedding_version"] == "feature-hash-word-trigram-v1"
    assert results[0].metadata["index_version"] == "python-hybrid-graph-v3"
    assert results[0].metadata["index_revision"] == index.revision
    assert results[0].metadata["path"] == "payloads.py"
    assert results[0].metadata["start_line"] == "1"
    assert int(results[0].metadata["end_line"]) >= 2
    assert float(results[0].metadata["retrieval_score"]) > 0
    assert results[0].metadata["contextual_header"] in results[0].text


def test_hybrid_index_deduplicates_identical_chunks_before_bounded_reranking(
    tmp_path,
) -> None:
    duplicate = "def shared_helper(value):\n    return value.strip()\n"
    (tmp_path / "first.py").write_text(duplicate, encoding="utf-8")
    (tmp_path / "second.py").write_text(duplicate, encoding="utf-8")

    index = RepositoryCodeIndex.build(tmp_path)
    results = index.retrieve("shared_helper", limit=10)

    assert len(results) == 1
    assert results[0].metadata["symbol"] == "shared_helper"


def test_hybrid_index_caps_the_reranking_candidate_pool(tmp_path) -> None:
    for number in range(40):
        (tmp_path / f"shared_{number}.py").write_text(
            f"def shared_helper_{number}(value):\n    return value + {number}\n",
            encoding="utf-8",
        )

    index = RepositoryCodeIndex.build(tmp_path)
    results = index.retrieve("shared helper", limit=100)

    assert len(results) == index.max_rerank_candidates


def test_pruned_selection_matches_sorted_path_cap_without_ignored_descent(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from services.api.app.code_context import SKIPPED_PARTS

    for name in ("a.py", "a/z.py", "a/a.py", "a0.py", "b.py", "b/a.py", "z.py"):
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text("def selected():\n    pass\n")
    (tmp_path / "directory.py").mkdir()
    for ignored in SKIPPED_PARTS:
        path = tmp_path / ignored / "nested"
        path.mkdir(parents=True)
        (path / "hidden.py").touch()
    expected = [
        path for path in sorted(tmp_path.rglob("*.py"))
        if not any(part in SKIPPED_PARTS for part in path.relative_to(tmp_path).parts)
    ]
    original_walk = os.walk
    visited = []

    def checked_walk(*args, **kwargs):
        for directory, dirs, files in original_walk(*args, **kwargs):
            relative_parts = Path(directory).relative_to(tmp_path).parts
            assert not any(part in SKIPPED_PARTS for part in relative_parts)
            visited.append(directory)
            yield directory, dirs, files

    monkeypatch.setattr(os, "walk", checked_walk)
    for cap in (0, 1, 2, 3, 7, 500):
        assert RepositoryCodeIndex._paths(tmp_path, cap) == expected[:cap]
    assert visited


def test_manifest_build_scans_once_and_reuses_unchanged_nodes_and_terms(tmp_path, monkeypatch):
    from services.api.app.code_context import HashingEmbedder

    class CountingEmbedder(HashingEmbedder):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def embed(self, value):
            self.calls += 1
            return super().embed(value)

    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n")
    (tmp_path / "b.py").write_text("def beta():\n    return 2\n")
    embedder = CountingEmbedder()
    first = RepositoryCodeIndex.build(tmp_path, embedder=embedder)
    assert embedder.calls == 2
    manifest = RepositoryCodeIndex.scan_manifest(tmp_path)
    assert manifest.revision == first.revision
    assert len(manifest.files[0].identity) == 5

    def forbidden_scan(*args, **kwargs):
        raise AssertionError("build must consume the supplied manifest")

    monkeypatch.setattr(RepositoryCodeIndex, "_paths", forbidden_scan)
    second = RepositoryCodeIndex.build(tmp_path, embedder=embedder,
                                       manifest=manifest, previous=first)
    assert embedder.calls == 2
    assert second.nodes[0] is first.nodes[0]
    assert second._lexical_terms[second.nodes[0].id] is first._lexical_terms[first.nodes[0].id]
    assert second.retrieve("alpha") == first.retrieve("alpha")
    assert second.estimated_bytes > 0


def test_incremental_add_edit_delete_rename_and_selection_boundary(tmp_path):
    (tmp_path / "b.py").write_text("def beta():\n    return 1\n")
    (tmp_path / "c.py").write_text("def gamma():\n    return 1\n")
    (tmp_path / "z.py").write_text("def outside():\n    return 1\n")
    index = RepositoryCodeIndex.build(tmp_path, max_files=2)

    def compare_rebuild():
        nonlocal index
        updated = RepositoryCodeIndex.build(tmp_path, max_files=2, previous=index)
        fresh = RepositoryCodeIndex.build(tmp_path, max_files=2)
        assert updated.revision != index.revision
        assert updated.nodes == fresh.nodes
        assert updated.retrieve("alpha beta gamma") == fresh.retrieve("alpha beta gamma")
        index = updated

    (tmp_path / "a.py").write_text("def alpha():\n    return 2\n")
    compare_rebuild()
    (tmp_path / "b.py").write_text("def beta_changed():\n    return 3\n")
    compare_rebuild()
    (tmp_path / "a.py").unlink()
    compare_rebuild()
    (tmp_path / "c.py").rename(tmp_path / "a.py")
    compare_rebuild()
    assert [node.path for node in index.nodes] == ["a.py", "b.py"]


def test_coverage_limits_count_omissions_and_are_in_configuration_identity(tmp_path):
    from services.api.app.code_context import IndexLimits

    assert IndexLimits() == IndexLimits(1024 * 1024, 8 * 1024 * 1024, 4096)
    (tmp_path / "a.py").write_text("#" * 100)
    source = "def alpha():\n    pass\ndef beta():\n    pass\n"
    for name in ("b.py", "c.py", "d.py"):
        (tmp_path / name).write_text(source)
    limits = IndexLimits(max_file_bytes=80, max_source_bytes=len(source) * 2, max_nodes=1)
    limited = RepositoryCodeIndex.build(tmp_path, limits=limits)
    assert len(limited.nodes) == 1
    assert limited.omission_counts == {
        "file_bytes": 1, "build_bytes": 1, "nodes": 3, "unreadable": 0,
        "invalid_source": 0,
    }
    expanded = RepositoryCodeIndex.build(tmp_path, previous=limited)
    assert len(expanded.nodes) == 6
    assert expanded.config_identity != limited.config_identity
    # A cap boundary shift must not reuse a previously truncated file as complete.
    (tmp_path / "b.py").unlink()
    incremental = RepositoryCodeIndex.build(tmp_path, limits=limits, previous=limited)
    fresh = RepositoryCodeIndex.build(tmp_path, limits=limits)
    assert incremental.nodes == fresh.nodes
    assert incremental.omission_counts == fresh.omission_counts


def test_node_reuse_reparses_when_more_nodes_become_available(tmp_path):
    from services.api.app.code_context import IndexLimits

    (tmp_path / "a.py").write_text("def a():\n    pass\n")
    (tmp_path / "b.py").write_text("def b():\n    pass\ndef c():\n    pass\n")
    limits = IndexLimits(max_nodes=2)
    first = RepositoryCodeIndex.build(tmp_path, limits=limits)
    assert [node.symbol for node in first.nodes] == ["a", "b"]
    (tmp_path / "a.py").unlink()
    second = RepositoryCodeIndex.build(tmp_path, limits=limits, previous=first)
    assert [node.symbol for node in second.nodes] == ["b", "c"]
    assert second.omission_counts["nodes"] == 0


def test_retrieve_uses_precomputed_lexical_terms(tmp_path, monkeypatch):
    from services.api.app import code_context

    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n")
    index = RepositoryCodeIndex.build(tmp_path)
    original = code_context._terms
    values = []

    def tracked_terms(value):
        values.append(value)
        return original(value)

    monkeypatch.setattr(code_context, "_terms", tracked_terms)
    index.retrieve("alpha query")
    assert values == ["alpha query", "alpha query"]  # query and query embedding only


def test_manifest_identity_detects_same_size_replacement_even_with_restored_mtime(tmp_path):
    import os

    source = tmp_path / "a.py"
    source.write_text("def old():\n    pass\n")
    before = RepositoryCodeIndex.scan_manifest(tmp_path)
    replacement = tmp_path / "replacement"
    replacement.write_text("def new():\n    pass\n")
    os.utime(replacement, ns=(source.stat().st_atime_ns, source.stat().st_mtime_ns))
    replacement.replace(source)
    after = RepositoryCodeIndex.scan_manifest(tmp_path)
    assert after.revision != before.revision
    assert after.files[0].identity != before.files[0].identity


def test_source_reads_are_bounded_and_growing_file_is_omitted(tmp_path, monkeypatch):
    from pathlib import Path

    from services.api.app.code_context import IndexLimits

    source = tmp_path / "a.py"
    source.write_text("def alpha():\n    pass\n")
    limits = IndexLimits(max_file_bytes=32, max_source_bytes=32)
    manifest = RepositoryCodeIndex.scan_manifest(tmp_path, limits=limits)
    source.write_text("#" * 1024)
    original_open = Path.open
    reads = []

    class BoundedRead:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.stream.close()

        def read(self, size):
            reads.append(size)
            return self.stream.read(size)

    def tracked_open(path, *args, **kwargs):
        return BoundedRead(original_open(path, *args, **kwargs))

    monkeypatch.setattr(Path, "open", tracked_open)
    index = RepositoryCodeIndex.build(tmp_path, manifest=manifest)
    assert reads == [manifest.files[0].size + 1]
    assert index.nodes == []
    assert index.omission_counts["unreadable"] == 1


def test_original_constructor_and_changed_embedding_configuration_remain_supported(tmp_path):
    from services.api.app.code_context import HashingEmbedder

    (tmp_path / "a.py").write_text("def alpha():\n    pass\n")
    first = RepositoryCodeIndex.build(tmp_path)
    reconstructed = RepositoryCodeIndex(tmp_path, first.nodes, first.revision, HashingEmbedder())
    assert reconstructed.retrieve("alpha") == first.retrieve("alpha")
    changed = RepositoryCodeIndex.build(tmp_path, embedder=HashingEmbedder(64), previous=first)
    assert changed.config_identity != first.config_identity
    assert len(changed.nodes[0].embedding) == 64
    assert changed.nodes[0] is not first.nodes[0]
    assert changed.config_identity == RepositoryCodeIndex.configuration_identity(
        changed.manifest, HashingEmbedder(64)
    )
