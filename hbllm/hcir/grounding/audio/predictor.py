"""Predictive Acoustic Reasoning via HCIR ``PREDICTS`` Transitions & Synthesis Verification.

Learns transition probabilities between sequential ``AcousticConceptNode``s inside HCIR,
projects predicted successor soundscapes into expected WAV buffers, and measures
active-inference predictive surprise against subsequent observations.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.grounding.audio.metrics import evaluate_audio_verification
from hbllm.hcir.grounding.audio.projector import (
    SymbolicAudioProjector,
    _extract_placement,
)
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    AudioVerificationMetrics,
    SoundNode,
)
from hbllm.hcir.nodes import (
    AcousticConceptNode,
    EventNode,
    HCIREdgeType,
    NodeLifecycle,
    PredictionErrorNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class AcousticPrediction:
    """Counterfactual sensory expectation generated from an HCIR ``PREDICTS`` edge."""

    prediction_id: str
    source_concept_id: str
    predicted_concept_id: str
    probability: float
    expected_gap_s: float
    expected_duration_s: float
    expected_wav_bytes: bytes
    expected_sound_ast: dict[str, Any]


@dataclass(frozen=True)
class PredictiveVerificationResult:
    """Surprise measurement comparing an ``AcousticPrediction`` against observed audio."""

    prediction_id: str
    predicted_concept_id: str
    predictive_surprise: float
    acoustic_error: float
    temporal_error: float
    surprised: bool
    metrics: AudioVerificationMetrics
    prediction_error_op: TransactionOperation | None = None


def _resolve_event_concept_id(graph: CognitiveGraph, event_id: str) -> str | None:
    for edge in graph.edges_from(event_id):
        if edge.edge_type not in (HCIREdgeType.INSTANCE_OF, HCIREdgeType.EXEMPLAR_OF):
            continue
        for tgt_id in edge.targets:
            node = graph.get_node(tgt_id)
            if isinstance(node, AcousticConceptNode) and node.lifecycle != NodeLifecycle.FORGOTTEN:
                return node.id
    return None


class AcousticTransitionPredictor:
    """Learns symbolic ``PREDICTS`` transitions and verifies synthesized acoustic expectations."""

    def learn_transitions(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_ids: Sequence[str] | None = None,
    ) -> list[TransactionOperation]:
        """Extract sequential ``BEFORE`` concept pairs into ``PREDICTS`` edges."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        allowed_scenes = set(scene_ids) if scene_ids is not None else None

        counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        gaps: dict[tuple[str, str], list[float]] = defaultdict(list)

        for edge in graph.edges.values():
            if edge.edge_type != HCIREdgeType.BEFORE or not edge.sources or not edge.targets:
                continue
            src_ev = graph.get_node(edge.sources[0])
            tgt_ev = graph.get_node(edge.targets[0])
            if not isinstance(src_ev, EventNode) or not isinstance(tgt_ev, EventNode):
                continue
            if src_ev.scope.tenant_id != tenant_id or tgt_ev.scope.tenant_id != tenant_id:
                continue
            if allowed_scenes is not None:
                s_sc = str(
                    src_ev.event_data.get("scene_id") or src_ev.properties.get("scene_id") or ""
                )
                t_sc = str(
                    tgt_ev.event_data.get("scene_id") or tgt_ev.properties.get("scene_id") or ""
                )
                if s_sc not in allowed_scenes and t_sc not in allowed_scenes:
                    continue

            c_src = _resolve_event_concept_id(graph, src_ev.id)
            c_tgt = _resolve_event_concept_id(graph, tgt_ev.id)
            if c_src is None or c_tgt is None:
                continue

            counts[c_src][c_tgt] += 1
            pl_a = _extract_placement(src_ev)
            pl_b = _extract_placement(tgt_ev)
            gap_s = max(0.0, float(pl_b[0]) - (float(pl_a[0]) + float(pl_a[1])))
            gaps[(c_src, c_tgt)].append(gap_s)

        prov = Provenance(
            created_by="acoustic_transition_predictor",
            source_node="acoustic_transition_predictor",
        )
        ops: list[TransactionOperation] = []

        # Remove existing PREDICTS edges between acoustic concepts before committing updated counts.
        for c_src in counts:
            for edge in graph.edges_from(c_src):
                if edge.edge_type == HCIREdgeType.PREDICTS:
                    ops.append(TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=edge.id))

        for c_src, dest_map in counts.items():
            total = sum(dest_map.values())
            for c_tgt, cnt in dest_map.items():
                prob = float(cnt) / float(max(1, total))
                g_list = gaps[(c_src, c_tgt)]
                mean_gap = sum(g_list) / float(len(g_list)) if g_list else 0.05
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_apred_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.PREDICTS,
                            sources=[c_src],
                            targets=[c_tgt],
                            weight=prob,
                            properties={
                                "count": cnt,
                                "total_from_source": total,
                                "mean_gap_s": mean_gap,
                            },
                            provenance=prov,
                        ),
                    )
                )
        return ops

    def commit_transition_model(
        self,
        workspace: Any,
        *,
        tenant_id: str,
        scene_ids: Sequence[str] | None = None,
    ) -> list[TransactionOperation]:
        """Learn ``PREDICTS`` transitions from HCIR and commit them transactionally."""
        ops = self.learn_transitions(workspace.graph, tenant_id=tenant_id, scene_ids=scene_ids)
        if ops:
            workspace.commit_operations(
                ops,
                author="acoustic_transition_predictor",
                tenant_id=tenant_id,
            )
        return ops

    def predict_next(
        self,
        graph: CognitiveGraph,
        current_concept_id: str,
        *,
        tenant_id: str,
        sample_rate: int = 16000,
        use_native: bool = True,
    ) -> AcousticPrediction | None:
        """Synthesize the highest-probability expected next acoustic concept."""
        best_edge: HCIREdge | None = None
        for edge in graph.edges_from(current_concept_id):
            if edge.edge_type != HCIREdgeType.PREDICTS or not edge.targets:
                continue
            tgt = graph.get_node(edge.targets[0])
            if not isinstance(tgt, AcousticConceptNode) or tgt.scope.tenant_id != tenant_id:
                continue
            if best_edge is None or float(edge.weight) > float(best_edge.weight):
                best_edge = edge

        if best_edge is None:
            return None

        tgt_concept = graph.get_node(best_edge.targets[0])
        if not isinstance(tgt_concept, AcousticConceptNode):
            return None

        raw_ast = tgt_concept.properties.get("sound_ast")
        if not isinstance(raw_ast, dict) or "op" not in raw_ast:
            return None

        snode = SoundNode.from_dict(raw_ast)
        dur_s = snode.placement.duration_s if snode.placement is not None else 0.28
        start_s = snode.placement.start_s if snode.placement is not None else 0.05
        total_dur = max(0.10, start_s + dur_s + 0.08)

        projector = SymbolicAudioProjector()
        patch = AudioPatch(
            tenant_id=tenant_id,
            scene_id="prediction",
            seq=1,
            ops=(
                AudioPatchOp(
                    op=AudioPatchOpType.UPSERT,
                    id="pred_next",
                    track=0,
                    placement=(0.0, total_dur, 1.0, 0.0, 0.0),
                    node=snode.to_dict(),
                ),
            ),
            sample_rate=sample_rate,
            duration_s=total_dur,
        )
        expected_wav = projector.synthesize_patch(patch, use_native=use_native)
        return AcousticPrediction(
            prediction_id=f"pred_{current_concept_id}_{tgt_concept.id}_{uuid.uuid4().hex[:6]}",
            source_concept_id=current_concept_id,
            predicted_concept_id=tgt_concept.id,
            probability=float(best_edge.weight),
            expected_gap_s=float(best_edge.properties.get("mean_gap_s", 0.05)),
            expected_duration_s=dur_s,
            expected_wav_bytes=expected_wav,
            expected_sound_ast=raw_ast,
        )

    def verify_prediction(
        self,
        prediction: AcousticPrediction,
        observed_wav_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        surprise_threshold: float = 0.35,
        use_native: bool = True,
    ) -> PredictiveVerificationResult:
        """Compare predicted acoustic expectation against observed audio and emit surprise if violated."""
        metrics = evaluate_audio_verification(
            observed_wav_bytes,
            prediction.expected_wav_bytes,
            use_native=use_native,
        )
        surprise = 0.70 * float(metrics.acoustic_reconstruction_error) + 0.30 * float(
            metrics.temporal_reconstruction_error
        )
        surprised = surprise > float(surprise_threshold)

        pred_op: TransactionOperation | None = None
        if surprised:
            err = PredictionErrorNode(
                id=f"pe_pred_aud_{scene_id}_{uuid.uuid4().hex[:8]}",
                scope=Scope(tenant_id=tenant_id),
                provenance=Provenance(
                    created_by="acoustic_transition_predictor",
                    source_node="acoustic_transition_predictor",
                ),
                prediction_id=prediction.prediction_id,
                predicted_value={
                    "predicted_concept_id": prediction.predicted_concept_id,
                    "probability": prediction.probability,
                },
                observed_value={"scene_id": scene_id},
                delta=surprise,
                error_magnitude=min(1.0, surprise),
                suspected_cause="acoustic_predictive_expectation_violated",
                properties={
                    "scene_id": scene_id,
                    "source_concept_id": prediction.source_concept_id,
                    "predicted_concept_id": prediction.predicted_concept_id,
                    "acoustic_error": metrics.acoustic_reconstruction_error,
                    "temporal_error": metrics.temporal_reconstruction_error,
                },
            )
            pred_op = TransactionOperation(op=TransactionOp.UPSERT_NODE, node=err)

        return PredictiveVerificationResult(
            prediction_id=prediction.prediction_id,
            predicted_concept_id=prediction.predicted_concept_id,
            predictive_surprise=surprise,
            acoustic_error=metrics.acoustic_reconstruction_error,
            temporal_error=metrics.temporal_reconstruction_error,
            surprised=surprised,
            metrics=metrics,
            prediction_error_op=pred_op,
        )


__all__ = [
    "AcousticPrediction",
    "AcousticTransitionPredictor",
    "PredictiveVerificationResult",
]
