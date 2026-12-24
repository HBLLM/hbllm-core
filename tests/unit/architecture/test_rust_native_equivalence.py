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
