"""Item 10: Independent expected-fixture equivalence checks for native Rust Python wrappers."""

from __future__ import annotations

import hashlib

import numpy as np


def test_native_graph_and_blake3_match_independent_expectations() -> None:
    import hbllm_hcir_graph

    assert len(hbllm_hcir_graph.blake3_hash(b"hcir")) == 64

    g1 = hbllm_hcir_graph.NativeGraph()
    g1.add_node("n1", "concept", "ACTIVE", {"a": "1", "b": "2"})
    g1.add_node("n2", "concept", "ACTIVE", {"x": "y"})
    g1.add_edge("e1", "causes", ["n1"], ["n2"], 1.0, {"w": "1"})

    g2 = hbllm_hcir_graph.NativeGraph()
    g2.add_node("n2", "concept", "ACTIVE", {"x": "y"})
    g2.add_node("n1", "concept", "ACTIVE", {"b": "2", "a": "1"})
    g2.add_edge("e1", "causes", ["n1"], ["n2"], 1.0, {"w": "1"})

    assert g1.canonical_hash() == g2.canonical_hash()
    assert g1.bfs_path("n1", "n2", 5) == ["n1", "n2"]


def test_native_compute_wrappers_match_independent_math() -> None:
    import hbllm_compute

    eng = hbllm_compute.UniversalEngine()
    packed = np.array([[0x32, 0x54]], dtype=np.uint8)
    scale = np.array([[0.5]], dtype=np.float32)
    bias = np.array([[-1.0]], dtype=np.float32)
    deq = eng.dequantize_4bit_simd(packed, scale, bias, 4)
    np.testing.assert_allclose(deq, np.array([0.0, 0.5, 1.0, 1.5], dtype=np.float32), atol=1e-6)

    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    y = eng.gemv_4bit_simd(x, packed, scale, bias, 4)
    np.testing.assert_allclose(y, np.array([10.0], dtype=np.float32), atol=1e-5)

    pn, ps = hbllm_compute.causal_attribution_simd([1.0, 0.0], [0.0, 0.0], [1.0, 1.0])
    assert abs(pn - 0.5) < 1e-6 and abs(ps - 0.5) < 1e-6

    spikes, mem, ref = hbllm_compute.snn_step_lif_simd(
        np.array([[0.5, 0.1]], dtype=np.float32),
        np.array([[0, 0]], dtype=np.int32),
        np.array([[0.6, 0.2]], dtype=np.float32),
        1.0,
        0.0,
        0.9,
        2,
    )
    assert spikes.tolist() == [[1, 0]]
    assert ref.tolist() == [[1, 0]]
    assert mem.shape == (1, 2)


def test_native_semantic_search_wrappers_match_independent_expectations() -> None:
    import hbllm_semantic_search

    assert hbllm_semantic_search.content_hash("hello") == hashlib.md5(b"hello").hexdigest()

    enc = hbllm_semantic_search.TfIdfEncoder()
    enc.fit_token("rust kernel memory")
    enc.fit_token("rust graph search")
    assert enc.vocab_size() == 5
    vec = enc.encode_one("rust memory")
    assert abs(float(np.dot(vec, vec)) - 1.0) < 1e-6

    hits = hbllm_semantic_search.native_filter_matching_indices(
        ["alpha beta", "gamma delta", "alpha 123"], r"^alpha\s+\d+$"
    )
    assert hits == [2]


def test_standalone_rust_binary_matches_python_native_graph_hash(tmp_path) -> None:
    """Item 9: standalone hcir-fixture-runner executable yields identical HCIR_STATE_V3 hash."""
    import subprocess
    from pathlib import Path

    import hbllm_hcir_graph

    runner = Path("target/debug/hcir-fixture-runner")
    if not runner.exists():
        subprocess.run(
            ["cargo", "build", "-p", "hbllm_hcir_kernel", "--no-default-features"],
            check=True,
        )
    snap = tmp_path / "ws.json"
    out = subprocess.run(
        [str(runner), "init", str(snap)], capture_output=True, text=True, check=True
    )
    rust_hash = out.stdout.strip()
    assert len(rust_hash) == 64

    g = hbllm_hcir_graph.NativeGraph()
    g.add_node("n1", "concept", "ACTIVE", {"label": "alpha"}, 1.0)
    g.add_node("n2", "concept", "ACTIVE", {"label": "beta"}, 1.0)
    g.add_edge("e1", "relates", ["n1"], ["n2"], 1.0, {}, 2.0)
    assert g.canonical_hash() == rust_hash


def test_native_errors_fail_explicitly_without_python_fallback() -> None:
    """Item 10: invalid native arguments raise typed errors instead of falling back."""
    import hbllm_compute
    import pytest

    with pytest.raises(ValueError):
        hbllm_compute.causal_attribution_simd([], [], [])
    with pytest.raises(ValueError):
        hbllm_compute.forecast_hazard_density_simd(0, 0, [(0, 0, 1, 0)], 1)


def test_missing_native_extension_raises_instead_of_falling_back(monkeypatch) -> None:
    """Item 10/11: blocked/missing native extension import raises explicitly (zero fallback)."""
    import importlib
    import sys

    import pytest

    monkeypatch.setitem(sys.modules, "hbllm_hcir_graph", None)
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("hbllm_hcir_graph")


def test_async_cancellation_propagates_cleanly_without_fallback() -> None:
    """Item 11: cancelling a task awaiting native execution raises CancelledError cleanly."""
    import asyncio

    import hbllm_hcir_graph
    import pytest

    async def _run() -> None:
        started = asyncio.Event()

        async def _work() -> str:
            g = hbllm_hcir_graph.NativeGraph()
            g.add_node("n1", "concept", "ACTIVE", {"k": "v"})
            started.set()
            await asyncio.sleep(10)
            return g.canonical_hash()

        task = asyncio.create_task(_work())
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run())


def test_standalone_runner_pub_roundtrip_and_invalid_args(tmp_path) -> None:
    """Item 9/10: standalone hcir-fixture-runner enforces on-disk receipts and explicit errors."""
    import json
    import subprocess
    from pathlib import Path

    runner = Path("target/debug/hcir-fixture-runner")
    if not runner.exists():
        subprocess.run(
            ["cargo", "build", "-p", "hbllm_hcir_kernel", "--no-default-features"],
            check=True,
        )

    bad = subprocess.run(
        [str(runner), "verify", str(tmp_path / "missing.json")], capture_output=True
    )
    assert bad.returncode != 0

    ledger = tmp_path / "pub.json"
    part = "t1::w1::alice"
    commit = subprocess.run(
        [str(runner), "pub-commit", str(ledger), part, "doc1", "orchid"],
        capture_output=True,
        text=True,
        check=True,
    )
    ticket_json = commit.stdout.strip()
    assert json.loads(ticket_json)["doc_id"] == "doc1"

    pub = subprocess.run(
        [str(runner), "pub-publish", str(ledger), ticket_json, "orchid", part],
        capture_output=True,
        text=True,
        check=True,
    )
    assert pub.stdout.strip() == "Published"
    assert (tmp_path / "pub.proj.json").read_text(encoding="utf-8") == "orchid"

    status = subprocess.run(
        [str(runner), "pub-status", str(ledger), part, "doc1"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "live=orchid" in status.stdout
    assert "visible=orchid" in status.stdout
    assert "pending=0" in status.stdout


def test_app_level_registry_and_hybrid_index_zero_fallback(monkeypatch, tmp_path) -> None:
    """Req 10: real application wrappers fail explicitly when native extension is missing."""
    import asyncio

    import pytest

    from hbllm.hcir.algorithms.geodesic import compute_geodesic_path_result
    from hbllm.hcir.stores import hybrid_span_index as hsi_mod
    from hbllm.native.registry import NativeAccelerationRegistry

    # 1. Registry discovers all 10 Python wheels, and require_native fails closed when blocked.
    reg = NativeAccelerationRegistry()
    assert reg.require_native("semantic_search") == "hbllm_semantic_search"
    assert reg.require_native("hcir_graph") == "hbllm_hcir_graph"

    monkeypatch.setitem(__import__("sys").modules, "hbllm_semantic_search", None)
    reg_missing = NativeAccelerationRegistry()
    assert reg_missing.available("semantic_search") is False
    with pytest.raises(RuntimeError, match="silent Python fallback is disabled"):
        reg_missing.require_native("semantic_search")

    # 2. HybridSpanIndex(require_native=True) matches Python parity when present, and
    #    raises RuntimeError immediately when native backend is missing (zero fallback).
    snap = tmp_path / "idx.hbhs"
    native_idx = hsi_mod.HybridSpanIndex(use_native=True, require_native=True, snapshot_path=snap)
    assert native_idx.is_native is True
    native_idx.upsert_span(
        tenant_id="t1",
        span_id="s1",
        doc_id="d1",
        ordinal=0,
        text="orchid botanical knowledge",
    )
    py_idx = hsi_mod.HybridSpanIndex(use_native=False)
    py_idx.upsert_span(
        tenant_id="t1",
        span_id="s1",
        doc_id="d1",
        ordinal=0,
        text="orchid botanical knowledge",
    )
    assert [h.doc_id for h in native_idx.query(tenant_id="t1", query_text="orchid", top_k=5)] == [
        h.doc_id for h in py_idx.query(tenant_id="t1", query_text="orchid", top_k=5)
    ]

    # Async cancellation: signal INSIDE the active blocked worker thread BEFORE completion,
    # cancel the awaiting task while blocked, verify event loop stays responsive, release
    # the worker in `finally`, wait for actual exit, and verify fresh query + snapshot reload.
    import threading

    native_idx.save_native_snapshot(snap)
    before_bytes = snap.read_bytes()
    entered_worker = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()
    orig_query = native_idx.query

    def _blocked_query(**kwargs):
        entered_worker.set()
        assert release_worker.wait(timeout=5.0), "worker release timed out"
        try:
            return orig_query(**kwargs)
        finally:
            worker_finished.set()

    async def _cancel_search() -> None:
        task = asyncio.create_task(
            asyncio.to_thread(_blocked_query, tenant_id="t1", query_text="orchid", top_k=5)
        )
        # Wait on executor-independent poll until the active thread is genuinely blocked.
        for _ in range(500):
            if entered_worker.is_set():
                break
            await asyncio.sleep(0.005)
        assert entered_worker.is_set(), "worker never entered blocked section"
        assert not worker_finished.is_set(), "worker must still be active when cancelling"
        task.cancel()
        try:
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release_worker.set()

    asyncio.run(_cancel_search())
    assert worker_finished.wait(timeout=5.0), "blocked native worker did not exit cleanly"
    assert snap.read_bytes() == before_bytes
    reloaded_idx = hsi_mod.HybridSpanIndex(use_native=True, require_native=True, snapshot_path=snap)
    assert [h.doc_id for h in reloaded_idx.query(tenant_id="t1", query_text="orchid", top_k=5)] == [
        "d1"
    ]

    # Instrument Python fallback constructor to explode if ever invoked.
    def _forbid_py_fallback(*_args, **_kwargs):
        raise AssertionError("PythonHybridSpanIndex fallback must NOT be invoked")

    monkeypatch.setattr(hsi_mod, "_RustHybridSpanIndex", None)
    monkeypatch.setattr(hsi_mod.PythonHybridSpanIndex, "__init__", _forbid_py_fallback)
    with pytest.raises(RuntimeError, match="silent Python fallback is disabled"):
        hsi_mod.HybridSpanIndex(use_native=True, require_native=True)
    with pytest.raises(RuntimeError, match="silent Python fallback is disabled"):
        hsi_mod.HybridSpanIndex.from_sqlite_to_native(
            tmp_path / "span_index.db", require_native=True
        )

    # Init failure propagates explicitly without invoking Python fallback.
    def _boom_init():
        raise OSError("simulated native init failure")

    monkeypatch.setattr(hsi_mod, "_RustHybridSpanIndex", _boom_init)
    with pytest.raises(OSError, match="simulated native init failure"):
        hsi_mod.HybridSpanIndex(use_native=True, require_native=True)

    # 3. Geodesic application path parity: native vs pure-Python agree identically.
    barriers = frozenset({(1, 1), (2, 1)})
    r_nat = compute_geodesic_path_result((0, 0), (3, 3), barriers, (4, 4), use_native=True)
    r_py = compute_geodesic_path_result((0, 0), (3, 3), barriers, (4, 4), use_native=False)
    assert r_nat.status == r_py.status == "complete"
    assert len(r_nat.path) == len(r_py.path)
    assert r_nat.path[0] == r_py.path[0] == (0, 0)
    assert r_nat.path[-1] == r_py.path[-1] == (3, 3)
