"""Four-channel sensory verification separating signal, temporal, structural, and semantic error."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.contracts.sensory_scene import (
    GroundTruthSensoryEvent,
    SensoryVerificationMetrics,
)
from hbllm.hcir.nodes import EventNode, NodeLifecycle


def evaluate_sensory_verification(
    original_values: Sequence[float],
    reconstructed_values: Sequence[float],
    graph: CognitiveGraph,
    *,
    tenant_id: str,
    channel_id: str,
    scene_id: str = "default",
    sample_rate_hz: float = 100.0,
    ground_truth_events: Sequence[GroundTruthSensoryEvent | Mapping[str, Any]] | None = None,
    predicted_semantic_labels: Mapping[str, str] | None = None,
    use_native: bool = True,
) -> SensoryVerificationMetrics:
    """Compute 4 independent sensory channels; ``semantic_error`` stays ``None`` when unlabeled."""
    from hbllm.hcir.grounding.sensory.projector import _compute_vec_residual

    orig = [float(x) for x in original_values]
    recon = [float(x) for x in reconstructed_values]
    if len(recon) != len(orig):
        recon = (recon + [0.0] * len(orig))[: len(orig)]

    signal_error = float(_compute_vec_residual(orig, recon, use_native=use_native))

    # Channel events belonging to this tenant/scene/channel
    ch_events: list[EventNode] = []
    for node in graph.all_nodes():
        if not isinstance(node, EventNode):
            continue
        if node.lifecycle == NodeLifecycle.FORGOTTEN:
            continue
        if node.scope.tenant_id != tenant_id:
            continue
        if not node.event_kind.startswith("sensory_"):
            continue
        n_scene = str(
            node.event_data.get("scene_id") or node.properties.get("scene_id") or "default"
        )
        if n_scene != scene_id:
            continue
        if str(node.event_data.get("channel_id") or "") == channel_id:
            ch_events.append(node)
    ch_events.sort(key=lambda e: (float(e.event_timestamp), e.id))

    gt_items: list[GroundTruthSensoryEvent] = [
        g if isinstance(g, GroundTruthSensoryEvent) else GroundTruthSensoryEvent.from_dict(g)
        for g in (ground_truth_events or ())
    ]
    gt_items = [g for g in gt_items if not g.channel_id or g.channel_id == channel_id]

    matched_pairs: list[tuple[int, int]] = []
    if gt_items:
        total_dur = max(1e-3, float(len(orig)) / max(1.0, sample_rate_hz))
        used_pred: set[int] = set()
        dt_sum = 0.0
        for gi, g in enumerate(gt_items):
            best_pi = -1
            best_dt = 1e9
            for pi, ev in enumerate(ch_events):
                if pi in used_pred:
                    continue
                kind = ev.event_kind.removeprefix("sensory_")
                dt = abs(float(ev.event_timestamp) - float(g.start_s))
                penalty = 0.0 if kind == g.kind else total_dur * 0.25
                if dt + penalty < best_dt:
                    best_dt = dt + penalty
                    best_pi = pi
            if best_pi >= 0:
                used_pred.add(best_pi)
                matched_pairs.append((best_pi, gi))
                dt_sum += abs(float(ch_events[best_pi].event_timestamp) - float(g.start_s))

        tp = len(matched_pairs)
        prec = float(tp) / float(max(1, len(ch_events))) if ch_events else 0.0
        rec = float(tp) / float(max(1, len(gt_items)))
        prim_f1: float | None = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        structural_error = max(0.0, min(1.0, 1.0 - prim_f1))
        temporal_error = max(0.0, min(1.0, (dt_sum / float(tp)) / total_dur)) if tp > 0 else 1.0
    else:
        prim_f1 = None
        # Structural check from envelope alignment & discrete events presence
        if not orig:
            temporal_error = 0.0 if not ch_events else 1.0
            structural_error = 0.0 if not ch_events else 1.0
        else:
            # Temporal centroid discrepancy between original energy & reconstructed energy
            abs_o = [abs(v) for v in orig]
            abs_r = [abs(v) for v in recon]
            so = sum(abs_o) + 1e-9
            sr_w = sum(abs_r) + 1e-9
            c_o = sum(i * w for i, w in enumerate(abs_o)) / so
            c_r = sum(i * w for i, w in enumerate(abs_r)) / sr_w
            temporal_error = max(0.0, min(1.0, abs(c_o - c_r) / float(max(1, len(orig)))))
            structural_error = 0.0 if ch_events else 1.0

    labeled_gt = [g for g in gt_items if g.semantic_label is not None]
    if not labeled_gt:
        semantic_error: float | None = None
    else:
        sem_map = predicted_semantic_labels or {}
        by_gi = {gi: pi for pi, gi in matched_pairs}
        correct = 0
        for gi, g in enumerate(gt_items):
            if g.semantic_label is None:
                continue
            pi_opt = by_gi.get(gi)
            if pi_opt is None:
                continue
            ev = ch_events[pi_opt]
            pred_lbl = sem_map.get(ev.id) or ev.properties.get("semantic_label")
            if pred_lbl == g.semantic_label:
                correct += 1
        semantic_error = 1.0 - float(correct) / float(len(labeled_gt))

    return SensoryVerificationMetrics(
        signal_error=signal_error,
        temporal_error=temporal_error,
        structural_error=structural_error,
        semantic_error=semantic_error,
        primitive_f1=prim_f1,
        channel_id=channel_id,
    )


__all__ = ["evaluate_sensory_verification"]
