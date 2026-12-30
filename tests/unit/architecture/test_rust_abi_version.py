from __future__ import annotations

"""Verification tests for native Rust compute, graph, search, and runtime ABI bindings.

Ensures that all compiled native libraries across the workspace are present,
match expected symbol signatures, and enforce safe FFI boundaries.
"""

import pytest


def test_native_graph_module_abi() -> None:
    """Verify hbllm_hcir_graph module symbols and basic functionality."""
    import hbllm_hcir_graph

    for sym in (
        "NativeGraph",
        "blake3_hash",
        "topological_connected_components",
        "fast_geodesic_astar",
        "fast_collision_cone_sweep",
        "fold_events_json_to_snapshot",
        "fold_events_json_to_checkpoint",
        "betweenness_centrality",
        "closeness_centrality",
        "kruskal_mst_indices",
        "compute_transitive_reduction_pairs",
        "compute_transitive_closure_pairs",
    ):
        assert hasattr(hbllm_hcir_graph, sym), f"Missing required Rust symbol: {sym}"

    g = hbllm_hcir_graph.NativeGraph()
    g.add_node("n1", "concept", "data1")
    g.add_node("n2", "concept", "data2")
    g.add_edge("e1", "causes", ["n1"], ["n2"], 1.0, {"weight": "1.0"})
    assert g.has_node("n1")
    assert g.has_edge("e1")


def test_native_compute_kernel_abi_and_ffi_bounds() -> None:
    """Verify hbllm_compute module symbols and safe FFI validation."""
    import hbllm_compute
    import numpy as np

    for sym in (
        "UniversalEngine",
        "fast_astar_search",
        "kuramoto_phase_step_simd",
        "snn_step_lif_simd",
        "snn_patch_forward_simd",
        "snn_continuous_encode_simd",
        "snn_eligibility_step_simd",
        "snn_sparse_wta_topk",
        "grid_cell_path_integrate_simd",
        "forecast_hazard_density_simd",
        "causal_attribution_simd",
        "bitboard_simulate_rollout",
    ):
        assert hasattr(hbllm_compute, sym), f"Missing required Rust symbol: {sym}"

    with pytest.raises(ValueError):
        hbllm_compute.snn_patch_forward_simd([], [], [], [], [], [], [])
    with pytest.raises(ValueError):
        hbllm_compute.snn_continuous_encode_simd([], [], [])
    with pytest.raises(ValueError):
        hbllm_compute.snn_eligibility_step_simd([1.0], -1.0, 1.0, [])
    with pytest.raises(ValueError):
        hbllm_compute.snn_sparse_wta_topk([1], [], [], [])

    path = hbllm_compute.fast_astar_search(5, 5, (0, 0), (4, 4), [(2, 2)])
    assert path is not None and path[0] == (0, 0) and path[-1] == (4, 4)

    with pytest.raises(ValueError):
        hbllm_compute.forecast_hazard_density_simd(0, 0, [(0, 0, 1, 0)], 3)

    ox, oy = hbllm_compute.grid_cell_path_integrate_simd([0.1, 0.2], [0.3], [3.0, 3.0], 1.0, 1.0)
    assert len(ox) == 1 and len(oy) == 1

    with pytest.raises(ValueError):
        hbllm_compute.snn_step_lif_simd(
            np.zeros((2, 2), dtype=np.float32),
            np.zeros((2, 3), dtype=np.int32),
            np.zeros((2, 2), dtype=np.float32),
            1.0,
            0.0,
            0.9,
            2,
        )


def test_native_semantic_search_abi_and_ffi_bounds() -> None:
    """Verify hbllm_semantic_search handles non-contiguous inputs, mismatches, and hybrid search."""
    import hbllm_semantic_search
    import numpy as np

    for sym in (
        "NativeHybridSpanIndex",
        "TfIdfEncoder",
        "batch_cosine_similarity",
        "compress_span_blob",
        "decompress_span_blob",
        "content_hash",
    ):
        assert hasattr(hbllm_semantic_search, sym), f"Missing required Rust symbol: {sym}"

    idx = hbllm_semantic_search.NativeHybridSpanIndex()
    for method_name in (
        "upsert_span",
        "upsert_spans_batch",
        "save_snapshot",
        "load_snapshot",
        "load_from_snapshot",
        "get_section_path",
        "open_redb",
        "save_redb",
        "load_redb",
        "compact_redb",
        "is_redb_backed",
        "dense_stats",
    ):
        assert hasattr(idx, method_name), f"Missing NativeHybridSpanIndex method: {method_name}"
    idx.upsert_span("t1", "s1", "d1", 0, "hello rust world", ["hello_rust"], [1.0, 0.0])
    assert idx.span_count("t1") == 1
    assert len(idx.query("t1", "hello", 5, None, None, ["d1"])) == 1
    assert idx.query("t1", "hello", 5, None, None, []) == []
    assert idx.remove_span("t1", "s1") is True
    assert idx.span_count("t1") == 0

    mat_full = np.array([[1.0, 99.0, 0.0], [0.0, 99.0, 1.0]], dtype=np.float64)
    non_contig_mat = mat_full[:, ::2]  # strided non-contiguous view
    q = np.array([1.0, 0.0], dtype=np.float64)
    scores = hbllm_semantic_search.batch_cosine_similarity(q, non_contig_mat)
    assert pytest.approx(scores[0], abs=1e-6) == 1.0
    assert pytest.approx(scores[1], abs=1e-6) == 0.0

    with pytest.raises(ValueError):
        hbllm_semantic_search.batch_cosine_similarity(np.array([1.0, 2.0, 3.0]), non_contig_mat)


def test_native_simulation_engine_abi_and_ffi_bounds() -> None:
    """Verify hbllm_simulation_engine rejects zero dimensions and out-of-bounds root moves."""
    import hbllm_simulation_engine

    for sym in (
        "NativeAdversarialSearcher",
        "NativeCognitiveRuntime",
        "NativeTransitionGraph",
        "evaluate_parallel_rollouts",
        "evaluate_support_stability",
        "search_frontier_bfs",
        "search_goal_descent_bfs",
        "search_geodesic_reach",
        "analyze_weighted_cut_set",
        "compute_weighted_min_cut",
        "compute_betti_invariants",
        "search_counterfactual_vars",
        "search_entity_set_dynamics",
    ):
        assert hasattr(hbllm_simulation_engine, sym), f"Missing required Rust symbol: {sym}"

    with pytest.raises(ValueError):
        hbllm_simulation_engine.search_counterfactual_vars([], [], [], [], [], 6, 500)
    with pytest.raises(ValueError):
        hbllm_simulation_engine.search_counterfactual_vars([0, 1], [1], [], [], [], 6, 500)
    with pytest.raises(ValueError):
        hbllm_simulation_engine.search_counterfactual_vars(
            [0, 1], [1, 1], [[(5, [(0, 1)])]], [], [], 6, 500
        )
    cf_res = hbllm_simulation_engine.search_counterfactual_vars(
        [0, 1, 0],
        [1, 1, 1],
        [
            [(0, [(0, 1), (1, 0)]), (1, [(0, 1), (1, 0)])],
            [(1, [(0, 1), (1, 0)]), (2, [(0, 1), (1, 0)])],
        ],
        [],
        [0, 1],
        6,
        500,
    )
    assert cf_res == [0, 1]

    with pytest.raises(ValueError):
        hbllm_simulation_engine.search_entity_set_dynamics(
            [(1, 0, 0)], 0, 5, [], [], [], [], [], 6, 100
        )
    es_res = hbllm_simulation_engine.search_entity_set_dynamics(
        [(3, 1, 1)],
        6,
        6,
        [(1, 2)],
        [([(3, 0, 1)], (0, 1), [], [3]), ([(3, 1, 0)], (1, 0), [], [3])],
        [],
        [],
        [(2, 2)],
        8,
        512,
    )
    assert es_res == [1, 0]

    with pytest.raises(ValueError):
        hbllm_simulation_engine.search_goal_descent_bfs([], [], [], 0, 5.0, 99, False, 10, 1024, 4)
    gd_res = hbllm_simulation_engine.search_goal_descent_bfs(
        [[(1, 0, True)], [(2, 1, True)], []],
        [4.0, 4.0, 1.0],
        [0, 0, 0],
        0,
        4.0,
        2,
        False,
        10,
        1024,
        4,
    )
    assert gd_res == [0, 1]

    with pytest.raises(ValueError):
        hbllm_simulation_engine.compute_betti_invariants(0, 0, [])
    with pytest.raises(ValueError):
        hbllm_simulation_engine.compute_betti_invariants(2, 2, [True, False])

    with pytest.raises(ValueError):
        hbllm_simulation_engine.analyze_weighted_cut_set(0, 0, 0, 0, 0, 0, [], [], [], 1.5)
    with pytest.raises(ValueError):
        hbllm_simulation_engine.analyze_weighted_cut_set(2, 2, 0, 0, 1, 1, [False], [], [], 1.5)
    with pytest.raises(ValueError):
        hbllm_simulation_engine.compute_weighted_min_cut(0, 0, 0, 0, 0, 0, [], [], [])
    with pytest.raises(ValueError):
        hbllm_simulation_engine.compute_weighted_min_cut(
            2, 2, 0, 0, 1, 1, [True, True], [False, False], []
        )

    searcher = hbllm_simulation_engine.NativeAdversarialSearcher()
    with pytest.raises(ValueError):
        searcher.search([], 0, 0, 1, 0, 0, [], [], [(0, 0, 0, 0, 0.0, False)], [], 0.0, 2, 10.0)
    with pytest.raises(ValueError):
        searcher.search(
            [0, 0, 0, 0],
            2,
            2,
            1,
            0,
            0,
            [],
            [],
            [(0, 0, 9, 9, 0.0, False)],
            [],
            0.0,
            2,
            10.0,
        )


def test_all_other_native_crates_abi() -> None:
    """Verify remaining 6 Rust extension modules load and expose expected symbols."""
    import hbllm_concept_extract
    import hbllm_data_tools_rs
    import hbllm_knowledge_graph
    import hbllm_perception_rs
    import hbllm_structure_matcher
    import hbllm_tokenizer_rs

    expected = {
        hbllm_concept_extract: (
            "extract_text_keywords",
            "extract_query_rules",
            "extract_propositions_text",
            "extract_propositions_batch",
            "match_construction_templates",
            "match_construction_templates_bounded",
            "anti_unify_surface_pairs",
        ),
        hbllm_data_tools_rs: ("Deduplicator", "fast_clean_text", "fast_clean_batch"),
        hbllm_knowledge_graph: (
            "NativeCrossSpanGraph",
            "shortest_path",
            "entity_similarity",
            "normalize_quantity",
            "dimensions_compatible",
            "intervals_compatible",
            "find_incompatible_claim_pairs",
        ),
        hbllm_perception_rs: (
            "VisionEngine",
            "ChangeDetector",
            "ExtractedPrimitive",
            "ExtractedVisualRegion",
            "extract_visual_primitives",
            "extract_visual_descriptor",
            "extract_natural_visual_regions",
            "VisualPatchDescriptor",
            "extract_multiscale_patch_descriptors",
            "match_multiscale_patch_bags",
            "compute_image_residual",
            "ExtractedAudioPrimitive",
            "extract_audio_primitives",
            "synthesize_audio_primitives",
            "compute_audio_residual",
            "compute_segmented_audio_residuals",
            "compute_audio_temporal_alignment",
            "extract_audio_window_signature",
            "extract_residual_audio_primitives",
            "SpeechFrame",
            "StreamingSpeechVad",
            "extract_speech_frames",
            "dtw_speech_distance",
            "subsequence_dtw_best_match",
            "synthesize_articulatory_speech",
            "synthesize_text_speech",
            "ExtractedSignalPrimitive",
            "ExtractedFieldPrimitive",
            "ExtractedPointCluster",
            "extract_sensory_signals",
            "synthesize_sensory_signals",
            "compute_signal_residual",
            "extract_sensory_field",
            "synthesize_sensory_field",
            "compute_field_residual",
            "extract_point_clusters",
            "ExtractedMotionSegment",
            "extract_motion_segments",
            "synthesize_motion_track",
            "compute_trajectory_residual",
        ),
        hbllm_structure_matcher: ("match_relational_schema",),
        hbllm_tokenizer_rs: ("Vocab", "Trainer"),
    }
    for mod, syms in expected.items():
        for sym in syms:
            assert hasattr(mod, sym), f"Missing symbol {sym} on {mod.__name__}"

    with pytest.raises(ValueError):
        hbllm_data_tools_rs.Deduplicator(num_perm=64, num_bands=0, threshold=0.5, shingle_size=3)
    with pytest.raises(ValueError):
        hbllm_data_tools_rs.Deduplicator(num_perm=65, num_bands=8, threshold=0.5, shingle_size=3)

    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_visual_primitives(b"not_an_image")
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_visual_descriptor(b"not_an_image")
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_natural_visual_regions(b"not_an_image")
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_multiscale_patch_descriptors(b"not_an_image")
    with pytest.raises(ValueError):
        hbllm_perception_rs.match_multiscale_patch_bags([], [[1.0]])
    with pytest.raises(ValueError):
        hbllm_perception_rs.compute_image_residual(b"bad", b"bad")
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_audio_primitives(b"not_a_wav")
    with pytest.raises(ValueError):
        hbllm_perception_rs.compute_audio_residual(b"bad", b"bad")
    with pytest.raises(ValueError):
        hbllm_perception_rs.compute_segmented_audio_residuals(b"bad", b"bad", [(0.0, 0.1)])
    with pytest.raises(ValueError):
        hbllm_perception_rs.compute_audio_temporal_alignment(b"bad", b"bad")
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_audio_window_signature(b"bad", 0.0, 0.1)
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_residual_audio_primitives(b"bad", b"bad")
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_speech_frames(b"bad")
    with pytest.raises(ValueError):
        hbllm_perception_rs.dtw_speech_distance([], [[1.0]])
    with pytest.raises(ValueError):
        hbllm_perception_rs.subsequence_dtw_best_match([], [[1.0]])
    with pytest.raises(ValueError):
        hbllm_perception_rs.synthesize_articulatory_speech([])
    with pytest.raises(ValueError):
        hbllm_perception_rs.synthesize_text_speech("")
    with pytest.raises(ValueError):
        hbllm_perception_rs.StreamingSpeechVad(sample_rate=100)
    vad = hbllm_perception_rs.StreamingSpeechVad()
    with pytest.raises(ValueError):
        vad.push_pcm_bytes(b"123")
    assert vad.push_pcm_bytes(b"") == []
    assert vad.flush() is None
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_sensory_signals([], 100.0)
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_sensory_field([1.0], 2, 2)
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_point_clusters([], 0.0)
    with pytest.raises(ValueError):
        hbllm_perception_rs.extract_motion_segments([], [], [])
    with pytest.raises(ValueError):
        hbllm_perception_rs.synthesize_motion_track([], [0.0])
    with pytest.raises(ValueError):
        hbllm_perception_rs.compute_trajectory_residual([], [])

    matched = hbllm_concept_extract.match_construction_templates(
        "blim koro?",
        [("c1", "blim {slot_0}", ["blim"], 0.9)],
        0.55,
    )
    assert matched and matched[0][0] == "c1"
    induced = hbllm_concept_extract.anti_unify_surface_pairs(
        [("blim koro?", "floo koro!"), ("blim tara?", "floo tara!")],
        2,
    )
    assert induced and induced[0][0] == "blim {slot_0}"


def test_workspace_deployment_distinguishes_pure_rust_and_python_wheel_crates() -> None:
    """Verify Cargo workspace has 15 pure-Rust crates (5 non-wheel + 10 Python extension wheels)."""
    import importlib
    import json
    import subprocess
    import tomllib
    from pathlib import Path

    cargo_toml = tomllib.loads(Path("Cargo.toml").read_text(encoding="utf-8"))
    members = cargo_toml["workspace"]["members"]
    assert len(members) == 15, f"Expected 15 Cargo workspace members, got {members}"
    pure_rust_only = (
        "rust/hcir_kernel",
        "rust/hcir_codec",
        "rust/hcir_vm",
        "rust/hcir_cognition",
        "rust/hcir_node",
    )
    for crate_path in pure_rust_only:
        assert crate_path in members

    meta = json.loads(
        subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1"])
    )
    cdylib_crates = sorted(
        Path(pkg["manifest_path"]).parent.name
        for pkg in meta["packages"]
        if any("cdylib" in t.get("kind", []) for t in pkg.get("targets", []))
    )
    assert len(cdylib_crates) == 10, f"Expected 10 cdylib crates, got {cdylib_crates}"

    python_wheels = (
        "hbllm_hcir_graph",
        "hbllm_compute",
        "hbllm_semantic_search",
        "hbllm_simulation_engine",
        "hbllm_concept_extract",
        "hbllm_data_tools_rs",
        "hbllm_knowledge_graph",
        "hbllm_perception_rs",
        "hbllm_structure_matcher",
        "hbllm_tokenizer_rs",
    )
    assert len(python_wheels) == 10
    for mod_name in python_wheels:
        assert importlib.import_module(mod_name) is not None

    # All 5 pure-Rust crates have NO Python extension wheel.
    for pure_mod in (
        "hbllm_hcir_kernel",
        "hbllm_hcir_codec",
        "hbllm_hcir_vm",
        "hbllm_hcir_cognition",
        "hbllm_node",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(pure_mod)
