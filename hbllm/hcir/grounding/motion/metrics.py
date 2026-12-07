"""Four-channel motion verification: trajectory, kinematic, event-topology, and semantic error."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.contracts.motion_scene import (
    GroundTruthMotionEvent,
    MotionTrackInput,
    MotionVerificationMetrics,
    TrajectoryKeyframe,
)
from hbllm.hcir.nodes import EventNode, NodeLifecycle


def _finite_vel(kfs: Sequence[TrajectoryKeyframe]) -> list[tuple[float, float, float]]:
    n = len(kfs)
    out: list[tuple[float, float, float]] = []
    for i in range(n):
        if n <= 1:
            out.append((0.0, 0.0, 0.0))
        elif i == 0:
            dt = max(1e-4, kfs[1].t_s - kfs[0].t_s)
            out.append(
                ((kfs[1].x - kfs[0].x) / dt, (kfs[1].y - kfs[0].y) / dt, (kfs[1].z - kfs[0].z) / dt)
            )
        elif i == n - 1:
            dt = max(1e-4, kfs[n - 1].t_s - kfs[n - 2].t_s)
            out.append(
                (
                    (kfs[n - 1].x - kfs[n - 2].x) / dt,
                    (kfs[n - 1].y - kfs[n - 2].y) / dt,
                    (kfs[n - 1].z - kfs[n - 2].z) / dt,
                )
            )
        else:
            dt = max(1e-4, kfs[i + 1].t_s - kfs[i - 1].t_s)
            out.append(
                (
                    (kfs[i + 1].x - kfs[i - 1].x) / dt,
                    (kfs[i + 1].y - kfs[i - 1].y) / dt,
                    (kfs[i + 1].z - kfs[i - 1].z) / dt,
                )
            )
    return out


def evaluate_motion_verification(
    original_tracks: Sequence[MotionTrackInput],
    reconstructed_by_entity: Mapping[str, Sequence[TrajectoryKeyframe]],
    graph: CognitiveGraph,
    *,
    tenant_id: str,
    scene_id: str = "default",
    spatial_scale: float = 200.0,
    ground_truth_events: Sequence[GroundTruthMotionEvent | Mapping[str, Any]] | None = None,
    predicted_semantic_labels: Mapping[str, str] | None = None,
    use_native: bool = True,
) -> MotionVerificationMetrics:
    """Evaluate symbolic motion reconstruction across 4 independent channels."""
    scale = max(1.0, float(spatial_scale))
    pos_errs: list[float] = []
    vel_errs: list[float] = []

    for trk in original_tracks:
        recon = list(reconstructed_by_entity.get(trk.entity_id, ()))
        orig = list(trk.keyframes)
        if not orig or not recon:
            pos_errs.append(1.0)
            vel_errs.append(1.0)
            continue

        if use_native:
            try:
                import hbllm_perception_rs  # type: ignore[import-not-found]

                te, ke = hbllm_perception_rs.compute_trajectory_residual(
                    [(k.t_s, k.x, k.y, k.z) for k in orig],
                    [(k.t_s, k.x, k.y, k.z) for k in recon],
                    spatial_scale=scale,
                )
                pos_errs.append(float(te))
                vel_errs.append(float(ke))
                continue
            except ImportError:
                pass

        orig_v = _finite_vel(orig)
        recon_v = _finite_vel(recon)
        all_speeds = [math.sqrt(vx**2 + vy**2 + vz**2) for vx, vy, vz in orig_v]
        v_scale = max(10.0, max(all_speeds) if all_speeds else 10.0)

        for idx, ko in enumerate(orig):
            nearest_idx = min(range(len(recon)), key=lambda ri: abs(recon[ri].t_s - ko.t_s))
            kr = recon[nearest_idx]
            dp = math.sqrt((ko.x - kr.x) ** 2 + (ko.y - kr.y) ** 2 + (ko.z - kr.z) ** 2)
            pos_errs.append(min(1.0, dp / scale))
            ovx, ovy, ovz = orig_v[idx]
            rvx, rvy, rvz = recon_v[nearest_idx]
            dv = math.sqrt((ovx - rvx) ** 2 + (ovy - rvy) ** 2 + (ovz - rvz) ** 2)
            vel_errs.append(min(1.0, dv / v_scale))

    trajectory_error = sum(pos_errs) / float(max(1, len(pos_errs))) if pos_errs else 0.0
    kinematic_error = sum(vel_errs) / float(max(1, len(vel_errs))) if vel_errs else 0.0

    pred_events: list[EventNode] = [
        n
        for n in graph.all_nodes()
        if isinstance(n, EventNode)
        and n.scope.tenant_id == tenant_id
        and n.lifecycle != NodeLifecycle.FORGOTTEN
        and n.event_kind.startswith("motion_")
        and str(n.event_data.get("scene_id") or n.properties.get("scene_id") or "default")
        == scene_id
    ]
    pred_events.sort(key=lambda e: (float(e.event_timestamp), e.id))

    gt_items: list[GroundTruthMotionEvent] = [
        g if isinstance(g, GroundTruthMotionEvent) else GroundTruthMotionEvent.from_dict(g)
        for g in (ground_truth_events or ())
    ]
    matched: list[tuple[int, int]] = []
    if gt_items:
        used_p: set[int] = set()
        for gi, g in enumerate(gt_items):
            best_pi = -1
            best_score = -1.0
            for pi, ev in enumerate(pred_events):
                if pi in used_p:
                    continue
                kind = ev.event_kind.removeprefix("motion_")
                ent_id = str(ev.event_data.get("entity_id") or "")
                score = 0.0
                if ent_id == g.entity_id:
                    score += 0.5
                if kind == g.kind:
                    score += 0.5
                if score > best_score and score > 0.0:
                    best_score = score
                    best_pi = pi
            if best_pi >= 0:
                used_p.add(best_pi)
                matched.append((best_pi, gi))
        tp = len(matched)
        prec = float(tp) / float(max(1, len(pred_events))) if pred_events else 0.0
        rec = float(tp) / float(max(1, len(gt_items)))
        ev_f1: float | None = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        event_topology_error = max(0.0, min(1.0, 1.0 - ev_f1))
    else:
        ev_f1 = None
        event_topology_error = 0.0 if len(pred_events) >= len(original_tracks) else 1.0

    labeled_gt = [g for g in gt_items if g.semantic_label is not None]
    if not labeled_gt:
        semantic_error: float | None = None
    else:
        sem_map = predicted_semantic_labels or {}
        by_gi = {gi: pi for pi, gi in matched}
        correct = 0
        for gi, g in enumerate(gt_items):
            if g.semantic_label is None:
                continue
            pi_opt = by_gi.get(gi)
            if pi_opt is None:
                continue
            ev = pred_events[pi_opt]
            if (sem_map.get(ev.id) or ev.properties.get("semantic_label")) == g.semantic_label:
                correct += 1
        semantic_error = 1.0 - float(correct) / float(len(labeled_gt))

    return MotionVerificationMetrics(
        trajectory_error=trajectory_error,
        kinematic_error=kinematic_error,
        event_topology_error=event_topology_error,
        semantic_error=semantic_error,
        event_f1=ev_f1,
    )


__all__ = ["evaluate_motion_verification"]
