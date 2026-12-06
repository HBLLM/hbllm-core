"""Tests for Stage 2 emergent acoustic symbol discovery and Experiment B generalization."""

from __future__ import annotations

import hbllm_perception_rs

from benchmarks.suites.acoustic.exp_b_generalization import run_experiment_b
from hbllm.hcir.grounding.audio import (
    AudioEvidenceBlobStore,
    AudioToSymbolicDeRenderer,
    EmergentAcousticSymbolLearner,
    MotifRepresentationMode,
    motif_distance,
)
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import AcousticConceptNode, AudioObservationNode, HCIREdgeType
from hbllm.hcir.workspace import HCIRWorkspaceState


def _make_verified_workspace() -> tuple[HCIRWorkspaceState, TransactionManager]:
    ws = HCIRWorkspaceState()
    tm = TransactionManager(ws, verification_stages=create_default_pipeline())
    return ws, tm


def _synth_wav(prims: list[dict[str, object]], duration_s: float = 0.45) -> bytes:
    return bytes(
        hbllm_perception_rs.synthesize_audio_primitives(
            prims, sample_rate=16000, total_duration_s=duration_s
        )
    )


def test_stage2_emergent_symbol_learner_discovers_unlabeled_concepts() -> None:
    ws, _ = _make_verified_workspace()
    tenant = "t_motif_1"
    blob_store = AudioEvidenceBlobStore()
    de_renderer = AudioToSymbolicDeRenderer()
    learner = EmergentAcousticSymbolLearner()

    wav_rise_1 = _synth_wav(
        [
            {
                "kind": "chirp",
                "start_s": 0.05,
                "duration_s": 0.28,
                "f0_hz": 300.0,
                "f1_hz": 1000.0,
                "gain": 0.7,
            }
        ]
    )
    wav_rise_2 = _synth_wav(
        [
            {
                "kind": "chirp",
                "start_s": 0.05,
                "duration_s": 0.30,
                "f0_hz": 330.0,
                "f1_hz": 1080.0,
                "gain": 0.45,
            }
        ]
    )
    wav_noise_1 = _synth_wav(
        [
            {
                "kind": "noise",
                "start_s": 0.05,
                "duration_s": 0.26,
                "spectral_centroid_hz": 2600.0,
                "bandwidth_hz": 900.0,
                "gain": 0.65,
            }
        ]
    )
    wav_noise_2 = _synth_wav(
        [
            {
                "kind": "noise",
                "start_s": 0.05,
                "duration_s": 0.28,
                "spectral_centroid_hz": 2700.0,
                "bandwidth_hz": 950.0,
                "gain": 0.85,
            }
        ]
    )

    descriptors = []
    obs_hashes: dict[str, str] = {}
    for idx, wav in enumerate((wav_rise_1, wav_rise_2, wav_noise_1, wav_noise_2)):
        sc = f"sc_{idx}"
        res = de_renderer.commit_to_workspace(
            ws, wav, tenant_id=tenant, scene_id=sc, evidence_store=blob_store
        )
        obs = ws.graph.get_node(res.observation_node_id)
        assert isinstance(obs, AudioObservationNode)
        obs_hashes[res.observation_node_id] = obs.audio_hash
        descriptors.append(
            learner.extract_scene_motif(
                wav, ws.graph, tenant_id=tenant, scene_id=sc, evidence_store=blob_store
            )
        )

    cons = learner.commit_consolidation(ws, descriptors, tenant_id=tenant)
    assert len(cons.discovered_concept_ids) == 2

    # Discovered AcousticConceptNodes must remain label-independent (semantic_label=None).
    for cid in cons.discovered_concept_ids:
        node = ws.graph.get_node(cid)
        assert isinstance(node, AcousticConceptNode)
        assert node.semantic_label is None
        assert node.observation_count == 2
        assert "relative_spectral_pattern" in node.structure
        assert any(e.edge_type == HCIREdgeType.EXEMPLAR_OF for e in ws.graph.edges_to(cid))

    # Original AudioObservationNodes must be untouched.
    for oid, old_hash in obs_hashes.items():
        cur = ws.graph.get_node(oid)
        assert isinstance(cur, AudioObservationNode)
        assert cur.audio_hash == old_hash

    # Invariance vs discriminability: balanced representation separates chirp vs noise cleanly.
    assert (
        motif_distance(
            descriptors[0], descriptors[2], mode=MotifRepresentationMode.BALANCED_EMERGENT
        )
        > 0.35
    )


def test_stage2_experiment_b_generalization_invariance_discriminability_and_ood() -> None:
    report = run_experiment_b(seed=42, use_native=True)
    assert report.base_classes == 6
    assert report.held_out_eval_clips == 42
    assert report.ood_clips == 4
    assert report.all_discovered_concepts_unlabeled is True

    balanced = report.ablation_by_mode[MotifRepresentationMode.BALANCED_EMERGENT.value]
    over_norm = report.ablation_by_mode[MotifRepresentationMode.OVER_NORMALIZED.value]
    raw_abs = report.ablation_by_mode[MotifRepresentationMode.RAW_ABSOLUTE.value]

    # Balanced representation achieves strong held-out invariance AND high discriminability.
    assert balanced.discovered_concepts == 6
    assert balanced.invariance_accuracy >= 0.75
    assert balanced.discriminability_accuracy >= 0.85
    assert balanced.harmonic_mean_score >= 0.80

    # Demonstrates why invariance and discriminability must be evaluated separately (Section 4):
    assert balanced.discriminability_accuracy >= over_norm.discriminability_accuracy
    assert balanced.invariance_accuracy >= raw_abs.invariance_accuracy

    # OOD rejection & UnknownAcousticStructure emission.
    assert report.ood_rejection_rate >= 0.75
    assert report.unknown_structure_trigger_rate >= 0.75
