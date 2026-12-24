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
