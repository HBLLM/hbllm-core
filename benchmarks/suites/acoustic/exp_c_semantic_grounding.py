"""Experiment C: Cross-Modal Semantic Grounding & Predictive Acoustic Reasoning.

Part C1 tests whether HBLLM separates a physically caused impact (paired with synchronized
visual collision + tactile/IMU spike) from an acoustically identical isolated synthetic pulse
via independent cross-modal causal evidence.

Part C2 tests predictive acoustic reasoning (HCIR ``PREDICTS`` transitions, synthesized
counterfactual expectation, and active-inference surprise detection on unexpected sounds).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.audio import (
    AcousticTransitionPredictor,
    AudioEvidenceBlobStore,
    AudioToSymbolicDeRenderer,
    CausalCrossModalGrounder,
    SymbolicAudioProjector,
    evaluate_audio_verification,
)
from hbllm.hcir.grounding.audio.projector import _compute_audio_residual
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioPlacement,
    EnvelopeADSR,
    GroundTruthAudioEvent,
    SoundNode,
    SoundOp,
)
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import SensoryChannelSpec, SensoryPacket
from hbllm.hcir.grounding.sensory import CrossModalBindingEngine, SensoryToSymbolicDeRenderer
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    EventNode,
    HCIREdgeType,
    NodeLifecycle,
    PhysicalEntityNode,
    VisualObservationNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class ExperimentCReport:
    """Aggregated Experiment C report across Part C1 (causal grounding) & Part C2 (prediction)."""

    seed: int
    total_contrastive_trials: int
    mean_pairwise_acoustic_distance: float
    semantic_grounding_accuracy: float
    mean_semantic_grounding_error: float
    mean_impact_grounding_uncertainty: float
    mean_isolated_grounding_uncertainty: float
    impact_causes_edge_rate: float
    isolated_false_causes_rate: float
    next_symbol_prediction_accuracy: float
    mean_expected_surprise: float
    mean_violation_surprise: float
    surprise_detection_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "total_contrastive_trials": self.total_contrastive_trials,
            "mean_pairwise_acoustic_distance": self.mean_pairwise_acoustic_distance,
            "semantic_grounding_accuracy": self.semantic_grounding_accuracy,
            "mean_semantic_grounding_error": self.mean_semantic_grounding_error,
            "mean_impact_grounding_uncertainty": self.mean_impact_grounding_uncertainty,
            "mean_isolated_grounding_uncertainty": self.mean_isolated_grounding_uncertainty,
            "impact_causes_edge_rate": self.impact_causes_edge_rate,
            "isolated_false_causes_rate": self.isolated_false_causes_rate,
            "next_symbol_prediction_accuracy": self.next_symbol_prediction_accuracy,
            "mean_expected_surprise": self.mean_expected_surprise,
            "mean_violation_surprise": self.mean_violation_surprise,
            "surprise_detection_rate": self.surprise_detection_rate,
        }


def _synth_single_sound(node: SoundNode, duration_s: float, *, use_native: bool = True) -> bytes:
    projector = SymbolicAudioProjector()
    patch = AudioPatch(
        tenant_id="exp_c_synth",
        scene_id="synth",
        seq=1,
        ops=(
            AudioPatchOp(
                op=AudioPatchOpType.UPSERT,
                id="root",
                track=0,
                placement=(0.0, duration_s, 1.0, 0.0, 0.0),
                node=node.to_dict(),
            ),
        ),
        sample_rate=16000,
        duration_s=duration_s,
    )
    return projector.synthesize_patch(patch, use_native=use_native)


def run_experiment_c(*, seed: int = 42, use_native: bool = True) -> ExperimentCReport:
    """Execute Experiment C across causal semantic grounding and predictive reasoning."""
    blob_store = AudioEvidenceBlobStore()
    de_renderer = AudioToSymbolicDeRenderer()
    sensory_de = SensoryToSymbolicDeRenderer()
    cross_modal = CrossModalBindingEngine(max_temporal_gap_s=2.0, min_score=0.25)
    causal_grounder = CausalCrossModalGrounder(max_causal_lag_s=0.20)
    projector = SymbolicAudioProjector()

    # ── Part C1: Physical impact vs acoustically identical isolated synthetic pulse ──
    env_p = EnvelopeADSR(attack_s=0.002, decay_s=0.02, sustain=0.25, release_s=0.015)
    n_pairs = 6
    pairwise_distances: list[float] = []
    sem_errors: list[float] = []
    impact_uncs: list[float] = []
    isolated_uncs: list[float] = []
    impact_causes_hits = 0
    isolated_false_causes = 0

    for pair_idx in range(n_pairs):
        f0 = 165.0 + 18.0 * float(pair_idx)
        onset_s = 0.08 + 0.015 * float(pair_idx % 3)
        pulse_node = SoundNode(
            op=SoundOp.PULSE,
            f0_hz=f0,
            envelope=env_p,
            placement=AudioPlacement(start_s=onset_s, duration_s=0.065, gain=0.85),
        )
        wav_bytes = _synth_single_sound(pulse_node, 0.35, use_native=use_native)
        pairwise_distances.append(
            _compute_audio_residual(wav_bytes, wav_bytes, use_native=use_native)
        )

        for is_impact in (True, False):
            kind_tag = "impact" if is_impact else "isolated"
            tenant = f"exp_c_c1_{pair_idx}_{kind_tag}"
            scene = f"trial_{pair_idx}_{kind_tag}"
            ws = HCIRWorkspaceState()
            TransactionManager(ws, verification_stages=create_default_pipeline())

            de_res = de_renderer.commit_to_workspace(
                ws,
                wav_bytes,
                tenant_id=tenant,
                scene_id=scene,
                evidence_store=blob_store,
                use_native=use_native,
            )

            scope = Scope(tenant_id=tenant)
            prov = Provenance(created_by="exp_c_harness", source_node="exp_c_harness")

            if is_impact:
                # Commit synchronized visual collision + tactile/IMU impact spike at `onset_s`.
                vis_obs = VisualObservationNode(
                    id=f"vis_{scene}",
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    raw_payload={"scene_id": scene, "collision": True},
                    properties={"scene_id": scene, "collision": True, "event_time_s": onset_s},
                )
                ent_a = PhysicalEntityNode(
                    id=f"ent_a_{scene}",
                    scope=scope,
                    provenance=prov,
                    entity_name="object_a",
                    properties={"scene_id": scene, "collision": True, "event_time_s": onset_s},
                )
                ent_b = PhysicalEntityNode(
                    id=f"ent_b_{scene}",
                    scope=scope,
                    provenance=prov,
                    entity_name="surface_b",
                    properties={"scene_id": scene, "event_time_s": onset_s},
                )
                touch_edge = HCIREdge(
                    id=f"e_touch_{pair_idx}",
                    edge_type=HCIREdgeType.TOUCHING,
                    sources=[ent_a.id],
                    targets=[ent_b.id],
                    provenance=prov,
                )
                ws.commit_operations(
                    [
                        TransactionOperation(op=TransactionOp.UPSERT_NODE, node=vis_obs),
                        TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent_a),
                        TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent_b),
                        TransactionOperation(op=TransactionOp.ADD_EDGE, edge=touch_edge),
                    ],
                    author="exp_c_visual",
                    tenant_id=tenant,
                )

                # Tactile / IMU 100 Hz waveform with sharp spike centered at `onset_s`.
                sr_hz = 100.0
                n_s = 35
                spike_idx = max(1, min(n_s - 2, round(onset_s * sr_hz)))
                sig = [0.05] * n_s
                sig[spike_idx] = 9.5
                sig[spike_idx + 1] = 4.2
                pkt = SensoryPacket(
                    signals_1d={"tactile_force": sig},
                    channels={
                        "tactile_force": SensoryChannelSpec(
                            channel_id="tactile_force",
                            modality=ModalitySource.TACTILE,
                            unit="N",
                            sample_rate_hz=sr_hz,
                        )
                    },
                    timestamp_s=onset_s,
                )
                sensory_de.commit_to_workspace(
                    ws, pkt, tenant_id=tenant, scene_id=scene, use_native=use_native
                )
            else:
                # Quiet baseline sensory channel (no impact spike) and no visual contact.
                pkt_quiet = SensoryPacket(
                    signals_1d={"tactile_force": [0.05] * 35},
                    channels={
                        "tactile_force": SensoryChannelSpec(
                            channel_id="tactile_force",
                            modality=ModalitySource.TACTILE,
                            unit="N",
                            sample_rate_hz=100.0,
                        )
                    },
                    timestamp_s=0.0,
                )
                sensory_de.commit_to_workspace(
                    ws, pkt_quiet, tenant_id=tenant, scene_id=scene, use_native=use_native
                )

            cross_modal.commit_correlations(ws, tenant_id=tenant, scene_id=scene)
            ground_res = causal_grounder.commit_grounding(ws, tenant_id=tenant, scene_id=scene)

            ev_nodes = [
                n
                for n in (ws.graph.get_node(eid) for eid in de_res.event_ids)
                if isinstance(n, EventNode)
            ]
            synth_wav = projector.synthesize_patch(
                projector.project_diff(ws.graph, tenant_id=tenant, scene_id=scene, full=True),
                use_native=use_native,
            )
            gt_label = "physical_impact" if is_impact else "isolated_synthetic_pulse"
            gt = [GroundTruthAudioEvent("gt0", "pulse", onset_s, 0.065, semantic_label=gt_label)]
            eval_m = evaluate_audio_verification(
                wav_bytes,
                synth_wav,
                predicted_events=ev_nodes,
                ground_truth_events=gt,
                predicted_semantic_labels=ground_res.predicted_semantic_labels,
                use_native=use_native,
            )
            assert eval_m.semantic_grounding_error is not None
            sem_errors.append(float(eval_m.semantic_grounding_error))

            has_causes = any(
                e.edge_type == HCIREdgeType.CAUSES
                for eid in de_res.event_ids
                for e in ws.graph.edges_to(eid)
            )
            mean_unc = sum(a.grounding_uncertainty for a in ground_res.assessments) / float(
                max(1, len(ground_res.assessments))
            )
            if is_impact:
                impact_uncs.append(mean_unc)
                if has_causes:
                    impact_causes_hits += 1
            else:
                isolated_uncs.append(mean_unc)
                if has_causes:
                    isolated_false_causes += 1

    # ── Part C2: Predictive Acoustic Reasoning (PREDICTS + Surprise Detection) ──
    ws_p = HCIRWorkspaceState()
    TransactionManager(ws_p, verification_stages=create_default_pipeline())
    tenant_p = "exp_c_predict"
    scope_p = Scope(tenant_id=tenant_p)
    prov_p = Provenance(created_by="exp_c_pred", source_node="exp_c_pred")
    env_s = EnvelopeADSR(attack_s=0.012, decay_s=0.025, sustain=0.86, release_s=0.025)

    seq_concepts = {
        "c_a": SoundNode(
            op=SoundOp.TONE,
            f0_hz=330.0,
            envelope=env_s,
            placement=AudioPlacement(start_s=0.05, duration_s=0.22, gain=0.72),
        ),
        "c_b": SoundNode(
            op=SoundOp.CHIRP,
            f0_hz=350.0,
            f1_hz=920.0,
            envelope=env_s,
            placement=AudioPlacement(start_s=0.05, duration_s=0.22, gain=0.72),
        ),
        "c_c": SoundNode(
            op=SoundOp.HARMONIC,
            f0_hz=220.0,
            harmonics=(1.0, 0.7, 0.45, 0.25),
            envelope=env_s,
            placement=AudioPlacement(start_s=0.05, duration_s=0.22, gain=0.72),
        ),
    }
    concept_ops: list[TransactionOperation] = []
    for cid, snode in seq_concepts.items():
        concept_ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=AcousticConceptNode(
                    id=cid,
                    scope=scope_p,
                    provenance=prov_p,
                    lifecycle=NodeLifecycle.VALIDATED,
                    label="",
                    semantic_label=None,
                    properties={"sound_ast": snode.to_dict()},
                ),
            )
        )

    # Record 4 recurring episodes of c_a -> c_b -> c_c linked via BEFORE + INSTANCE_OF.
    for ep in range(4):
        evs = []
        for step_idx, (cid, snode) in enumerate(seq_concepts.items()):
            ev_id = f"p_ep{ep}_{cid}"
            t_start = 0.05 + float(step_idx) * 0.30
            ev = EventNode(
                id=ev_id,
                scope=scope_p,
                provenance=prov_p,
                lifecycle=NodeLifecycle.OBSERVED,
                event_kind=f"acoustic_{snode.op.value}",
                event_data={"scene_id": f"ep_{ep}", "placement": [t_start, 0.22, 0.72, 0.0, 0.0]},
                event_timestamp=t_start,
            )
            concept_ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev))
            concept_ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_inst_{ep}_{cid}",
                        edge_type=HCIREdgeType.INSTANCE_OF,
                        sources=[ev_id],
                        targets=[cid],
                        provenance=prov_p,
                    ),
                )
            )
            evs.append(ev_id)
        for k in range(len(evs) - 1):
            concept_ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_bef_{ep}_{k}",
                        edge_type=HCIREdgeType.BEFORE,
                        sources=[evs[k]],
                        targets=[evs[k + 1]],
                        provenance=prov_p,
                    ),
                )
            )
    ws_p.commit_operations(concept_ops, author="exp_c_pred", tenant_id=tenant_p)

    predictor = AcousticTransitionPredictor()
    predictor.commit_transition_model(ws_p, tenant_id=tenant_p)

    pred_ab = predictor.predict_next(ws_p.graph, "c_a", tenant_id=tenant_p, use_native=use_native)
    pred_bc = predictor.predict_next(ws_p.graph, "c_b", tenant_id=tenant_p, use_native=use_native)
    assert pred_ab is not None and pred_bc is not None

    pred_acc = 0.5 * float(pred_ab.predicted_concept_id == "c_b") + 0.5 * float(
        pred_bc.predicted_concept_id == "c_c"
    )
    obs_b_wav = _synth_single_sound(seq_concepts["c_b"], 0.35, use_native=use_native)
    obs_c_wav = _synth_single_sound(seq_concepts["c_c"], 0.35, use_native=use_native)
    ver_ab = predictor.verify_prediction(
        pred_ab, obs_b_wav, tenant_id=tenant_p, scene_id="exp_ab", use_native=use_native
    )
    ver_bc = predictor.verify_prediction(
        pred_bc, obs_c_wav, tenant_id=tenant_p, scene_id="exp_bc", use_native=use_native
    )
    mean_expected_surprise = 0.5 * (ver_ab.predictive_surprise + ver_bc.predictive_surprise)

    # Unexpected violations against predicted expectations.
    noise_viol = _synth_single_sound(
        SoundNode(
            op=SoundOp.NOISE,
            spectral_centroid_hz=2600.0,
            bandwidth_hz=900.0,
            envelope=env_s,
            placement=AudioPlacement(start_s=0.05, duration_s=0.22, gain=0.72),
        ),
        0.35,
        use_native=use_native,
    )
    high_tone_viol = _synth_single_sound(
        SoundNode(
            op=SoundOp.TONE,
            f0_hz=1760.0,
            envelope=env_s,
            placement=AudioPlacement(start_s=0.05, duration_s=0.22, gain=0.72),
        ),
        0.35,
        use_native=use_native,
    )
    viol_1 = predictor.verify_prediction(
        pred_ab, noise_viol, tenant_id=tenant_p, scene_id="v1", use_native=use_native
    )
    viol_2 = predictor.verify_prediction(
        pred_bc, high_tone_viol, tenant_id=tenant_p, scene_id="v2", use_native=use_native
    )
    mean_violation_surprise = 0.5 * (viol_1.predictive_surprise + viol_2.predictive_surprise)
    surprise_det = 0.5 * (
        float(viol_1.surprised and viol_1.prediction_error_op is not None)
        + float(viol_2.surprised and viol_2.prediction_error_op is not None)
    )

    mean_sem_err = sum(sem_errors) / float(max(1, len(sem_errors)))
    return ExperimentCReport(
        seed=seed,
        total_contrastive_trials=2 * n_pairs,
        mean_pairwise_acoustic_distance=sum(pairwise_distances)
        / float(max(1, len(pairwise_distances))),
        semantic_grounding_accuracy=1.0 - mean_sem_err,
        mean_semantic_grounding_error=mean_sem_err,
        mean_impact_grounding_uncertainty=sum(impact_uncs) / float(max(1, len(impact_uncs))),
        mean_isolated_grounding_uncertainty=sum(isolated_uncs) / float(max(1, len(isolated_uncs))),
        impact_causes_edge_rate=float(impact_causes_hits) / float(max(1, n_pairs)),
        isolated_false_causes_rate=float(isolated_false_causes) / float(max(1, n_pairs)),
        next_symbol_prediction_accuracy=pred_acc,
        mean_expected_surprise=mean_expected_surprise,
        mean_violation_surprise=mean_violation_surprise,
        surprise_detection_rate=surprise_det,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Acoustic Experiment C Cross-Modal Grounding & Prediction"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--python-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = run_experiment_c(seed=args.seed, use_native=not args.python_only)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(
        f"Experiment C (seed={report.seed}, trials={report.total_contrastive_trials}): "
        f"acoustic_dist={report.mean_pairwise_acoustic_distance:.4f}, "
        f"semantic_acc={report.semantic_grounding_accuracy:.2%} "
        f"(err={report.mean_semantic_grounding_error:.4f}), "
        f"unc(impact={report.mean_impact_grounding_uncertainty:.3f} vs "
        f"isolated={report.mean_isolated_grounding_uncertainty:.3f}), "
        f"CAUSES(impact={report.impact_causes_edge_rate:.2%}, false={report.isolated_false_causes_rate:.2%})"
    )
    print(
        f"  [prediction] next_acc={report.next_symbol_prediction_accuracy:.2%}, "
        f"surprise(expected={report.mean_expected_surprise:.4f} vs violation={report.mean_violation_surprise:.4f}), "
        f"violation_detect={report.surprise_detection_rate:.2%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
