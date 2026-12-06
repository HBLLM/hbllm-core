"""Comprehensive tests for Emergent Symbolic Acoustic Perception — Stages 1A through 1D."""

from __future__ import annotations

import hbllm_perception_rs
import pytest

from benchmarks.suites.acoustic.exp_a_reconstruction import run_experiment_a
from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.audio import (
    AcousticStructureAssessor,
    AudioEvidenceBlobStore,
    AudioToSymbolicDeRenderer,
    SymbolicAudioProjector,
    SymbolicAudioRefiner,
    compute_audio_temporal_alignment,
    compute_segmented_audio_residuals,
    evaluate_audio_verification,
    extract_audio_window_signature,
    extract_residual_audio_primitives,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioVerificationMetrics,
    GroundTruthAudioEvent,
    SegmentReconstructionMeasurement,
    UnknownAcousticStructure,
)
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    AudioObservationNode,
    EventNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
    PhysicalEntityNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState


def _make_verified_workspace() -> tuple[HCIRWorkspaceState, TransactionManager]:
    ws = HCIRWorkspaceState()
    tm = TransactionManager(ws, verification_stages=create_default_pipeline())
    return ws, tm


def _synth_wav(prims: list[dict[str, object]], duration_s: float = 0.6) -> bytes:
    return bytes(
        hbllm_perception_rs.synthesize_audio_primitives(
            prims, sample_rate=16000, total_duration_s=duration_s
        )
    )


def test_stage1a_contracts_and_label_independent_concept_node() -> None:
    seg = SegmentReconstructionMeasurement(
        segment_id="ev_0",
        start_s=0.05,
        end_s=0.30,
        acoustic_error=0.08,
        envelope_error=0.04,
        temporal_iou=0.92,
        onset_error_s=0.01,
        offset_error_s=0.01,
        matched_reference_id="gt_0",
        predicted_kind="tone",
        reference_kind="tone",
    )
    metrics = AudioVerificationMetrics(
        acoustic_reconstruction_error=0.09,
        temporal_reconstruction_error=0.06,
        primitive_classification_error=None,
        semantic_grounding_error=None,
        compared_duration_s=0.60,
        sample_rate=16000,
        mean_temporal_iou=0.92,
        mean_onset_error_s=0.01,
        mean_offset_error_s=0.01,
        segment_measurements=(seg,),
    )
    rt = AudioVerificationMetrics.from_dict(metrics.to_dict())
    assert rt.primitive_classification_error is None
    assert rt.semantic_grounding_error is None
    assert rt.segment_measurements[0].segment_id == "ev_0"

    concept = AcousticConceptNode(
        id="acoustic:motif_a4",
        scope=Scope(tenant_id="t1"),
        structure={
            "temporal_pattern": {"duration_s": 0.25, "attack_ratio": 0.05, "release_ratio": 0.08},
            "relative_spectral_pattern": {
                "spectral_centroid_hz": 440.0,
                "bandwidth_hz": 60.0,
                "spectral_flatness": 0.04,
                "delta_log_f0": 0.0,
                "band_ratios": [0.0, 1.0, 0.0, 0.0],
            },
        },
        membership_model={"sharpness": 4.0},
        grounding_evidence=[],
        semantic_label=None,
    )
    assert concept.semantic_label is None
    assert "temporal_pattern" in concept.structure


def test_stage1a_rust_vs_python_parity_and_four_axis_metrics() -> None:
    wav_a = _synth_wav(
        [
            {"kind": "tone", "start_s": 0.06, "duration_s": 0.25, "f0_hz": 440.0, "gain": 0.7},
            {
                "kind": "chirp",
                "start_s": 0.36,
                "duration_s": 0.22,
                "f0_hz": 300.0,
                "f1_hz": 850.0,
                "gain": 0.65,
            },
        ],
        duration_s=0.65,
    )
    wav_b = _synth_wav(
        [
            {"kind": "tone", "start_s": 0.14, "duration_s": 0.25, "f0_hz": 440.0, "gain": 0.7},
            {"kind": "tone", "start_s": 0.44, "duration_s": 0.20, "f0_hz": 300.0, "gain": 0.65},
        ],
        duration_s=0.70,
    )

    seg_rs = compute_segmented_audio_residuals(wav_a, wav_b, [(0.06, 0.31)], use_native=True)
    seg_py = compute_segmented_audio_residuals(wav_a, wav_b, [(0.06, 0.31)], use_native=False)
    assert seg_rs[0]["acoustic_error"] == pytest.approx(seg_py[0]["acoustic_error"], abs=0.02)

    al_rs = compute_audio_temporal_alignment(wav_a, wav_b, use_native=True)
    al_py = compute_audio_temporal_alignment(wav_a, wav_b, use_native=False)
    assert al_rs["mean_iou"] == pytest.approx(al_py["mean_iou"], abs=0.05)
    assert al_rs["temporal_error"] > 0.2

    sig_rs = extract_audio_window_signature(wav_a, 0.36, 0.58, use_native=True)
    sig_py = extract_audio_window_signature(wav_a, 0.36, 0.58, use_native=False)
    assert sig_rs["delta_log_f0"] > 0.3
    assert sig_rs["delta_log_f0"] == pytest.approx(sig_py["delta_log_f0"], abs=0.15)
    assert sum(sig_rs["band_ratios"]) == pytest.approx(1.0, abs=0.02)

    # No independent ground truth -> classification and semantic errors MUST be None.
    ws, _ = _make_verified_workspace()
    de_renderer = AudioToSymbolicDeRenderer()
    de_res = de_renderer.commit_to_workspace(ws, wav_a, tenant_id="t_par", scene_id="s1")
    projector = SymbolicAudioProjector()
    ver_unlabeled = projector.verify_analysis_by_synthesis(
        wav_a, ws.graph, tenant_id="t_par", scene_id="s1"
    )
    assert ver_unlabeled.metrics is not None
    assert ver_unlabeled.metrics.primitive_classification_error is None
    assert ver_unlabeled.metrics.semantic_grounding_error is None
    assert ver_unlabeled.passed is True
    assert ver_unlabeled.metrics.acoustic_reconstruction_error < 0.35

    # With independent unlabeled GT primitives -> classification populated, semantic still None.
    gt_unlabeled = [
        GroundTruthAudioEvent("gt0", "tone", 0.06, 0.25, semantic_label=None),
        GroundTruthAudioEvent("gt1", "chirp", 0.36, 0.22, semantic_label=None),
    ]
    ver_gt = projector.verify_analysis_by_synthesis(
        wav_a, ws.graph, tenant_id="t_par", scene_id="s1", ground_truth_events=gt_unlabeled
    )
    assert ver_gt.metrics is not None
    assert ver_gt.metrics.primitive_classification_error is not None
    assert ver_gt.metrics.primitive_classification_error < 0.2
    assert ver_gt.metrics.semantic_grounding_error is None

    # With explicit semantic labels -> semantic_grounding_error populated without fabrication.
    ev_nodes = [ws.graph.get_node(eid) for eid in de_res.event_ids]
    pred_sem = {
        ev_nodes[0].id: "doorbell",  # type: ignore[union-attr]
        ev_nodes[1].id: "wrong_label",  # type: ignore[union-attr]
    }
    gt_labeled = [
        GroundTruthAudioEvent("gt0", "tone", 0.06, 0.25, semantic_label="doorbell"),
        GroundTruthAudioEvent("gt1", "chirp", 0.36, 0.22, semantic_label="siren_sweep"),
    ]
    eval_sem = evaluate_audio_verification(
        wav_a,
        ver_unlabeled.synthesized_wav,
        predicted_events=[n for n in ev_nodes if isinstance(n, EventNode)],
        ground_truth_events=gt_labeled,
        predicted_semantic_labels=pred_sem,
    )
    assert eval_sem.semantic_grounding_error == pytest.approx(0.5, abs=1e-6)


def test_stage1b_unknown_discovery_separates_novelty_from_reconstruction_error() -> None:
    """Decision 1.A: A novel harmonic combination with LOW reconstruction error still yields high novelty."""
    ws, _ = _make_verified_workspace()
    tenant = "t_nov"
    scope = Scope(tenant_id=tenant)
    prov = Provenance(created_by="test_seed", source_node="test_seed")

    # Known concept is a low bass pulse around 140 Hz (Band 0).
    known_concept = AcousticConceptNode(
        id="acoustic:low_bass_thud",
        scope=scope,
        provenance=prov,
        structure={
            "temporal_pattern": {"duration_s": 0.08, "attack_ratio": 0.05, "release_ratio": 0.2},
            "relative_spectral_pattern": {
                "spectral_centroid_hz": 140.0,
                "bandwidth_hz": 50.0,
                "spectral_flatness": 0.05,
                "delta_log_f0": 0.0,
                "spectral_flux": 0.05,
                "band_ratios": [1.0, 0.0, 0.0, 0.0],
            },
        },
        membership_model={"sharpness": 4.0},
        grounding_evidence=[],
        semantic_label=None,
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=known_concept)],
        author="test_seed",
        tenant_id=tenant,
    )

    # Observed sound is a high bright harmonic chord (Band 2/3) cleanly representable by primitives.
    novel_wav = _synth_wav(
        [
            {
                "kind": "harmonic",
                "start_s": 0.06,
                "duration_s": 0.32,
                "f0_hz": 880.0,
                "harmonics": [1.0, 0.8, 0.6, 0.45],
                "gain": 0.72,
            }
        ],
        duration_s=0.45,
    )
    blob_store = AudioEvidenceBlobStore()
    de_res = AudioToSymbolicDeRenderer().commit_to_workspace(
        ws, novel_wav, tenant_id=tenant, scene_id="s_nov", evidence_store=blob_store
    )

    # Raw PCM must remain outside HCIR nodes.
    obs_node = ws.graph.get_node(de_res.observation_node_id)
    assert isinstance(obs_node, AudioObservationNode)
    obs_ref = str(obs_node.properties.get("evidence_ref", ""))
    assert obs_ref.startswith(f"audio_blob://{tenant}/")
    assert blob_store.get_wav(obs_ref, tenant_id=tenant) == novel_wav
    assert blob_store.get_wav(obs_ref, tenant_id="other_tenant") is None

    assessor = AcousticStructureAssessor()
    disc_before = assessor.commit_discoveries(
        ws,
        novel_wav,
        tenant_id=tenant,
        scene_id="s_nov",
        evidence_store=blob_store,
    )
    assert len(disc_before.unknown_structures) == 1
    unk = disc_before.unknown_structures[0]
    assert unk.reconstruction_error < 0.30
    assert unk.novelty_score > 0.55
    assert "novel_structural_pattern" in unk.discovery_reason
    assert unk.grounding_uncertainty == pytest.approx(1.0, abs=1e-6)
    assert any(r.startswith(obs_ref) and "#t=" in r for r in unk.evidence_refs)

    # Verify round-trip & hash stability.
    unk_rt = UnknownAcousticStructure.from_dict(unk.to_dict())
    assert unk_rt.content_hash() == unk.content_hash()

    # Now add independent cross-modal visual evidence linked to the observation; grounding uncertainty must drop.
    vis_node = PhysicalEntityNode(
        id="vis_bell_1",
        scope=scope,
        provenance=prov,
        entity_name="brass_bell",
    )
    edge = HCIREdge(
        id="e_cm_vis_aud",
        edge_type=HCIREdgeType.CORRELATES_WITH,
        sources=[vis_node.id],
        targets=[de_res.event_ids[0]],
        provenance=prov,
    )
    ws.commit_operations(
        [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=vis_node),
            TransactionOperation(op=TransactionOp.ADD_EDGE, edge=edge),
        ],
        author="cross_modal",
        tenant_id=tenant,
    )
    disc_after = assessor.assess_scene(
        novel_wav, ws.graph, tenant_id=tenant, scene_id="s_nov", evidence_store=blob_store
    )
    assert disc_after.unknown_structures[0].grounding_uncertainty < 0.65


def test_stage1c_transactional_refinement_improves_mix_and_preserves_provenance() -> None:
    """Decision 1.C: Refinement uses fork branches, improves MIX residual, and preserves all hypotheses."""
    wav_mix = _synth_wav(
        [
            {"kind": "tone", "start_s": 0.06, "duration_s": 0.36, "f0_hz": 440.0, "gain": 0.58},
            {"kind": "tone", "start_s": 0.06, "duration_s": 0.36, "f0_hz": 1100.0, "gain": 0.52},
        ],
        duration_s=0.48,
    )
    # Sanity check direct Rust vs Python residual pursuit parity on partial synthesis.
    wav_part = _synth_wav(
        [{"kind": "tone", "start_s": 0.06, "duration_s": 0.36, "f0_hz": 440.0, "gain": 0.58}],
        duration_s=0.48,
    )
    res_rs = extract_residual_audio_primitives(wav_mix, wav_part, use_native=True)
    res_py = extract_residual_audio_primitives(wav_mix, wav_part, use_native=False)
    assert res_rs and res_py
    assert any(abs(r.f0_hz - 1100.0) < 55.0 for r in res_rs)

    ws, _ = _make_verified_workspace()
    tenant = "t_ref"
    blob_store = AudioEvidenceBlobStore()
    de_res = AudioToSymbolicDeRenderer().commit_to_workspace(
        ws, wav_mix, tenant_id=tenant, scene_id="mix1", evidence_store=blob_store
    )
    init_event_snapshots = {
        eid: ws.graph.get_node(eid).model_copy(deep=True)  # type: ignore[union-attr]
        for eid in de_res.event_ids
    }

    gt = [
        GroundTruthAudioEvent("gt0", "tone", 0.06, 0.36, semantic_label=None, f0_hz=440.0),
        GroundTruthAudioEvent("gt1", "tone", 0.06, 0.36, semantic_label=None, f0_hz=1100.0),
    ]
    refiner = SymbolicAudioRefiner()
    ref_res = refiner.refine_workspace(
        wav_mix,
        ws,
        tenant_id=tenant,
        scene_id="mix1",
        ground_truth_events=gt,
        evidence_store=blob_store,
    )

    assert ref_res.improved is True
    assert (
        ref_res.selected_metrics.acoustic_reconstruction_error
        < ref_res.baseline_metrics.acoustic_reconstruction_error
    )
    assert ref_res.selected_metrics.semantic_grounding_error is None
    assert ws.branch_names == []

    # Initial events must remain intact and unmodified.
    for eid, snap in init_event_snapshots.items():
        cur = ws.graph.get_node(eid)
        assert isinstance(cur, EventNode)
        assert cur.event_data == snap.event_data
        assert cur.lifecycle == NodeLifecycle.OBSERVED

    # Every evaluated candidate (selected + rejected) is preserved as a HypothesisNode with metrics.
    assert len(ref_res.candidates) >= 2
    rejected = [c for c in ref_res.candidates if not c.selected]
    assert len(rejected) >= 1
    for c in ref_res.candidates:
        hnode = ws.graph.get_node(c.hypothesis_node_id)
        assert isinstance(hnode, HypothesisNode)
        assert "metrics" in hnode.properties
        if c.selected:
            assert hnode.lifecycle == NodeLifecycle.VALIDATED
        else:
            assert hnode.lifecycle == NodeLifecycle.ARCHIVED
            assert hnode.properties.get("rejection_reason")

    # Projector must project ONLY the winning refined events, not double-render initial + refined.
    projector = SymbolicAudioProjector()
    patch = projector.project_diff(ws.graph, tenant_id=tenant, scene_id="mix1", full=True)
    upsert_ids = [op.id for op in patch.ops if op.op.value == "upsert"]
    assert set(upsert_ids) == set(ref_res.refined_event_ids)
    for eid in de_res.event_ids:
        assert eid not in upsert_ids


def test_stage1d_experiment_a_compositional_reconstruction() -> None:
    report = run_experiment_a(seed=42, use_native=True)
    assert report.total_cases >= 12
    assert set(report.by_category.keys()) == {
        "sequence",
        "repeat",
        "mix_overlap",
        "nested_composite",
    }
    assert report.provenance_preservation_rate == pytest.approx(1.0)
    assert report.unlabeled_semantic_none_rate == pytest.approx(1.0)
    assert report.mean_refined_acoustic_error <= report.mean_initial_acoustic_error
    assert report.mean_temporal_iou > 0.65
    assert report.by_category["mix_overlap"]["mean_acoustic_gain"] > 0.03
