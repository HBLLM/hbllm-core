"""Tests for Stage 3 causal cross-modal grounding, predictive acoustic reasoning, and Experiment C."""

from __future__ import annotations

import hbllm_perception_rs
import pytest

from benchmarks.suites.acoustic.exp_c_semantic_grounding import run_experiment_c
from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.audio import (
    AcousticTransitionPredictor,
    AudioEvidenceBlobStore,
    AudioToSymbolicDeRenderer,
    CausalCrossModalGrounder,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPlacement,
    EnvelopeADSR,
    SoundNode,
    SoundOp,
)
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import SensoryChannelSpec, SensoryPacket
from hbllm.hcir.grounding.sensory import SensoryToSymbolicDeRenderer
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    EventNode,
    HCIREdgeType,
    PredictionErrorNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState


def _make_verified_workspace() -> tuple[HCIRWorkspaceState, TransactionManager]:
    ws = HCIRWorkspaceState()
    tm = TransactionManager(ws, verification_stages=create_default_pipeline())
    return ws, tm


def test_stage3_causal_grounding_requires_independent_physical_evidence() -> None:
    ws, _ = _make_verified_workspace()
    de_renderer = AudioToSymbolicDeRenderer()
    sensory_de = SensoryToSymbolicDeRenderer()
    grounder = CausalCrossModalGrounder(max_causal_lag_s=0.20)
    blobs = AudioEvidenceBlobStore()

    wav_pulse = bytes(
        hbllm_perception_rs.synthesize_audio_primitives(
            [{"kind": "pulse", "start_s": 0.08, "duration_s": 0.06, "f0_hz": 180.0, "gain": 0.85}],
            sample_rate=16000,
            total_duration_s=0.35,
        )
    )

    # Scene A: physical impact (pulse + tactile spike at t=0.08s)
    res_imp = de_renderer.commit_to_workspace(
        ws, wav_pulse, tenant_id="t_c", scene_id="impact", evidence_store=blobs
    )
    sig = [0.05] * 35
    sig[8] = 9.0
    sig[9] = 4.0
    sensory_de.commit_to_workspace(
        ws,
        SensoryPacket(
            signals_1d={"tactile": sig},
            channels={"tactile": SensoryChannelSpec("tactile", ModalitySource.TACTILE, "N", 100.0)},
            timestamp_s=0.08,
        ),
        tenant_id="t_c",
        scene_id="impact",
    )
    g_imp = grounder.commit_grounding(ws, tenant_id="t_c", scene_id="impact")
    assert g_imp.assessments[0].grounding_status == "physically_grounded"
    assert g_imp.assessments[0].grounding_uncertainty < 0.70
    assert g_imp.predicted_semantic_labels[res_imp.event_ids[0]] == "physical_impact"
    assert any(e.edge_type == HCIREdgeType.CAUSES for e in ws.graph.edges_to(res_imp.event_ids[0]))

    # Scene B: identical audio waveform, NO physical evidence -> NO fabricated CAUSES edge.
    res_iso = de_renderer.commit_to_workspace(
        ws, wav_pulse, tenant_id="t_c", scene_id="isolated", evidence_store=blobs
    )
    g_iso = grounder.commit_grounding(ws, tenant_id="t_c", scene_id="isolated")
    assert g_iso.assessments[0].grounding_status == "ungrounded_acoustic_only"
    assert g_iso.assessments[0].grounding_uncertainty == pytest.approx(1.0)
    assert not any(
        e.edge_type == HCIREdgeType.CAUSES for e in ws.graph.edges_to(res_iso.event_ids[0])
    )


def test_stage3_predictive_acoustic_reasoning_detects_expectation_violation() -> None:
    ws, _ = _make_verified_workspace()
    tenant = "t_pred"
    scope = Scope(tenant_id=tenant)
    prov = Provenance(created_by="test", source_node="test")
    env = EnvelopeADSR(attack_s=0.01, decay_s=0.02, sustain=0.88, release_s=0.02)

    ast_a = SoundNode(
        op=SoundOp.TONE, f0_hz=330.0, envelope=env, placement=AudioPlacement(0.05, 0.22, 0.7)
    )
    ast_b = SoundNode(
        op=SoundOp.CHIRP,
        f0_hz=360.0,
        f1_hz=900.0,
        envelope=env,
        placement=AudioPlacement(0.05, 0.22, 0.7),
    )

    ops = [
        TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node=AcousticConceptNode(
                id="sym_a",
                scope=scope,
                provenance=prov,
                semantic_label=None,
                properties={"sound_ast": ast_a.to_dict()},
            ),
        ),
        TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node=AcousticConceptNode(
                id="sym_b",
                scope=scope,
                provenance=prov,
                semantic_label=None,
                properties={"sound_ast": ast_b.to_dict()},
            ),
        ),
    ]
    for k in range(3):
        ea = EventNode(
            id=f"ea_{k}",
            scope=scope,
            provenance=prov,
            event_kind="acoustic_tone",
            event_data={"placement": [0.05, 0.22, 0.7, 0.0, 0.0]},
            event_timestamp=0.05,
        )
        eb = EventNode(
            id=f"eb_{k}",
            scope=scope,
            provenance=prov,
            event_kind="acoustic_chirp",
            event_data={"placement": [0.32, 0.22, 0.7, 0.0, 0.0]},
            event_timestamp=0.32,
        )
        ops.extend(
            [
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ea),
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node=eb),
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"i_a_{k}",
                        edge_type=HCIREdgeType.INSTANCE_OF,
                        sources=[ea.id],
                        targets=["sym_a"],
                        provenance=prov,
                    ),
                ),
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"i_b_{k}",
                        edge_type=HCIREdgeType.INSTANCE_OF,
                        sources=[eb.id],
                        targets=["sym_b"],
                        provenance=prov,
                    ),
                ),
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"bef_{k}",
                        edge_type=HCIREdgeType.BEFORE,
                        sources=[ea.id],
                        targets=[eb.id],
                        provenance=prov,
                    ),
                ),
            ]
        )
    ws.commit_operations(ops, author="test", tenant_id=tenant)

    predictor = AcousticTransitionPredictor()
    predictor.commit_transition_model(ws, tenant_id=tenant)

    pred = predictor.predict_next(ws.graph, "sym_a", tenant_id=tenant)
    assert pred is not None
    assert pred.predicted_concept_id == "sym_b"
    assert pred.probability == pytest.approx(1.0)

    expected_wav = pred.expected_wav_bytes
    unexpected_wav = bytes(
        hbllm_perception_rs.synthesize_audio_primitives(
            [
                {
                    "kind": "noise",
                    "start_s": 0.05,
                    "duration_s": 0.22,
                    "spectral_centroid_hz": 2600.0,
                    "bandwidth_hz": 900.0,
                    "gain": 0.7,
                }
            ],
            sample_rate=16000,
            total_duration_s=0.35,
        )
    )

    ok_res = predictor.verify_prediction(pred, expected_wav, tenant_id=tenant, scene_id="s_ok")
    bad_res = predictor.verify_prediction(pred, unexpected_wav, tenant_id=tenant, scene_id="s_bad")
    assert ok_res.surprised is False
    assert ok_res.prediction_error_op is None
    assert bad_res.surprised is True
    assert bad_res.predictive_surprise > ok_res.predictive_surprise + 0.30
    assert bad_res.prediction_error_op is not None
    assert isinstance(bad_res.prediction_error_op.node_data, dict)
    assert bad_res.prediction_error_op.node_data.get("node_type") == "prediction_error"
    assert (
        bad_res.prediction_error_op.node_data.get("suspected_cause")
        == "acoustic_predictive_expectation_violated"
    )
    assert bad_res.prediction_error_op.node_id is not None
    ws.commit_operations([bad_res.prediction_error_op], author="test", tenant_id=tenant)
    assert isinstance(ws.graph.get_node(bad_res.prediction_error_op.node_id), PredictionErrorNode)


def test_stage3_experiment_c_causal_grounding_and_prediction() -> None:
    report = run_experiment_c(seed=42, use_native=True)
    assert report.total_contrastive_trials == 12
    assert report.mean_pairwise_acoustic_distance < 0.01
    assert report.semantic_grounding_accuracy >= 0.90
    assert report.mean_semantic_grounding_error <= 0.10
    assert report.mean_impact_grounding_uncertainty < report.mean_isolated_grounding_uncertainty
    assert report.impact_causes_edge_rate >= 0.90
    assert report.isolated_false_causes_rate == pytest.approx(0.0)
    assert report.next_symbol_prediction_accuracy >= 0.90
    assert report.mean_violation_surprise > report.mean_expected_surprise + 0.25
    assert report.surprise_detection_rate == pytest.approx(1.0)
