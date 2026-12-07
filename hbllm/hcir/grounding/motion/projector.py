"""Symbolic Motion Graph -> Synthesized Trajectories, ScenePatches & Verification (M2)."""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.contracts.motion_scene import (
    GroundTruthMotionEvent,
    MotionEventOrigin,
    MotionNode,
    MotionOp,
    MotionPatch,
    MotionPatchOp,
    MotionPatchOpType,
    MotionTrackInput,
    MotionVerificationMetrics,
    TrajectoryKeyframe,
)
from hbllm.hcir.grounding.contracts.scene import (
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
    SceneViewport,
)
from hbllm.hcir.grounding.motion.metrics import evaluate_motion_verification
from hbllm.hcir.nodes import EventNode, NodeLifecycle, PredictionErrorNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class MotionSynthesisVerificationResult:
    """Result of evaluating synthesized trajectories against original video/track data."""

    residual: float
    passed: bool
    threshold: float
    reconstructed_by_entity: dict[str, tuple[TrajectoryKeyframe, ...]]
    prediction_error_op: TransactionOperation | None = None
    metrics: MotionVerificationMetrics | None = None


def _evaluate_motion_at_time(node: MotionNode, t_s: float) -> TrajectoryKeyframe:
    dt = max(0.0, float(t_s) - float(node.start_s))
    if node.op == MotionOp.REST:
        return TrajectoryKeyframe(t_s=t_s, x=node.x0, y=node.y0, z=node.z0, rot=node.rot0)
    if node.op == MotionOp.ROTATE:
        rot = node.rot0 + node.omega * dt
        return TrajectoryKeyframe(t_s=t_s, x=node.x0, y=node.y0, z=node.z0, rot=rot)
    if node.op == MotionOp.ORBIT:
        ang = float(node.omega) * dt + float(node.phase_rad)
        return TrajectoryKeyframe(
            t_s=t_s,
            x=node.x0 + float(node.radius) * math.cos(ang),
            y=node.y0 + float(node.radius) * math.sin(ang),
            z=node.z0,
            rot=node.rot0,
            vx=-float(node.radius) * float(node.omega) * math.sin(ang),
            vy=float(node.radius) * float(node.omega) * math.cos(ang),
        )
    if node.op == MotionOp.OSCILLATE:
        ang = 2.0 * math.pi * float(node.freq_hz) * dt + float(node.phase_rad)
        disp = float(node.amplitude) * math.sin(ang)
        vel = float(node.amplitude) * 2.0 * math.pi * float(node.freq_hz) * math.cos(ang)
        ax_n = math.hypot(node.axis_x, node.axis_y) or 1.0
        ux, uy = node.axis_x / ax_n, node.axis_y / ax_n
        return TrajectoryKeyframe(
            t_s=t_s,
            x=node.x0 + disp * ux,
            y=node.y0 + disp * uy,
            z=node.z0,
            vx=vel * ux,
            vy=vel * uy,
        )
    if node.op in (MotionOp.TRANSLATE, MotionOp.IMPULSE):
        if node.keyframes and node.op == MotionOp.IMPULSE:
            kfs = node.keyframes
            if t_s <= kfs[0].t_s:
                return kfs[0]
            if t_s >= kfs[-1].t_s:
                return kfs[-1]
            for i in range(len(kfs) - 1):
                a, b = kfs[i], kfs[i + 1]
                if a.t_s <= t_s <= b.t_s:
                    span = max(1e-6, b.t_s - a.t_s)
                    alpha = (t_s - a.t_s) / span
                    return TrajectoryKeyframe(
                        t_s=t_s,
                        x=a.x + (b.x - a.x) * alpha,
                        y=a.y + (b.y - a.y) * alpha,
                        z=a.z + (b.z - a.z) * alpha,
                        rot=a.rot + (b.rot - a.rot) * alpha,
                    )
        return TrajectoryKeyframe(
            t_s=t_s,
            x=node.x0 + node.vx * dt + 0.5 * node.ax * dt * dt,
            y=node.y0 + node.vy * dt + 0.5 * node.ay * dt * dt,
            z=node.z0 + node.vz * dt + 0.5 * node.az * dt * dt,
            rot=node.rot0 + node.omega * dt,
            vx=node.vx + node.ax * dt,
            vy=node.vy + node.ay * dt,
            vz=node.vz + node.az * dt,
        )
    if node.keyframes:
        nearest = min(node.keyframes, key=lambda k: abs(k.t_s - t_s))
        return TrajectoryKeyframe(t_s=t_s, x=nearest.x, y=nearest.y, z=nearest.z, rot=nearest.rot)
    return TrajectoryKeyframe(t_s=t_s, x=node.x0, y=node.y0, z=node.z0, rot=node.rot0)


class SymbolicMotionProjector:
    """Projects HCIR ``motion_*`` events into ``MotionPatch`` diffs, tracks & ``ScenePatch`` frames."""

    def __init__(self) -> None:
        self._seq_by_scene: dict[tuple[str, str], int] = {}
        self._rev_by_scene: dict[tuple[str, str], int] = {}
        self._state_by_scene: dict[tuple[str, str], dict[str, str]] = {}

    def reset_scene(self, tenant_id: str, scene_id: str = "default") -> None:
        key = (tenant_id, scene_id)
        self._state_by_scene.pop(key, None)
        self._rev_by_scene.pop(key, None)

    def project_diff(
        self,
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        sim_branch: str = "main",
        full: bool = False,
        correlation_id: str = "",
    ) -> MotionPatch:
        key = (tenant_id, scene_id)
        seq = self._seq_by_scene.get(key, 0) + 1
        self._seq_by_scene[key] = seq
        base_rev = 0 if full else self._rev_by_scene.get(key, 0)
        prev_state = {} if full else dict(self._state_by_scene.get(key, {}))

        active_events: list[EventNode] = []
        for node in graph.all_nodes():
            if not isinstance(node, EventNode):
                continue
            if node.lifecycle == NodeLifecycle.FORGOTTEN:
                continue
            if node.scope.tenant_id != tenant_id:
                continue
            if not node.event_kind.startswith("motion_"):
                continue
            n_scene = str(
                node.event_data.get("scene_id") or node.properties.get("scene_id") or "default"
            )
            if n_scene != scene_id:
                continue
            active_events.append(node)

        active_events.sort(key=lambda e: (float(e.event_timestamp), e.id))
        ops: list[MotionPatchOp] = []
        if full:
            ops.append(MotionPatchOp(op=MotionPatchOpType.CLEAR))

        new_state: dict[str, str] = {}
        for ev in active_events:
            raw_form = ev.event_data.get("motion_form")
            if not isinstance(raw_form, Mapping):
                continue
            mnode = MotionNode.from_dict(raw_form)
            chash = mnode.content_hash()
            ent_id = str(ev.event_data.get("entity_id") or mnode.entity_id)
            new_state[ev.id] = chash
            prev_hash = prev_state.get(ev.id)
            if full or prev_hash is None or prev_hash != chash:
                ops.append(
                    MotionPatchOp(
                        op=MotionPatchOpType.UPSERT,
                        id=ev.id,
                        entity_id=ent_id,
                        node=mnode.to_dict(),
                    )
                )

        if not full:
            for old_id in sorted(prev_state):
                if old_id not in new_state:
                    ops.append(MotionPatchOp(op=MotionPatchOpType.REMOVE, id=old_id))

        self._state_by_scene[key] = new_state
        if ops or full:
            target_rev = base_rev + 1
            self._rev_by_scene[key] = target_rev
        else:
            target_rev = base_rev

        corr_id = correlation_id or f"mot_proj_{scene_id}_{target_rev}"
        return MotionPatch(
            tenant_id=tenant_id,
            scene_id=scene_id,
            seq=seq,
            ops=tuple(ops),
            sim_branch=sim_branch,
            base_revision=base_rev,
            target_revision=target_rev,
            patch_id=f"sp_mot_{scene_id}_{target_rev}_{seq}",
            schema_version=2,
            event_origin=MotionEventOrigin.HCIR_PROJECTION,
            correlation_id=corr_id,
        )

    def synthesize_track(
        self,
        patch: MotionPatch,
        entity_id: str,
        timestamps: Sequence[float],
        *,
        use_native: bool = True,
    ) -> tuple[TrajectoryKeyframe, ...]:
        """Reconstruct timestamped keyframes for ``entity_id`` from symbolic motion nodes."""
        unary_ops: list[MotionNode] = []
        for op in patch.ops:
            if op.op == MotionPatchOpType.UPSERT and op.entity_id == entity_id and op.node:
                mn = MotionNode.from_dict(op.node)
                if mn.secondary_entity_id is None and mn.op not in (
                    MotionOp.APPROACH,
                    MotionOp.RECEDE,
                    MotionOp.FOLLOW,
                    MotionOp.COLLIDE,
                ):
                    unary_ops.append(mn)
        if not unary_ops or not timestamps:
            return ()
        unary_ops.sort(key=lambda m: (m.start_s, m.id))
        ts_sorted = [float(t) for t in sorted(float(t) for t in timestamps)]
        has_impulse_kfs = any(m.op == MotionOp.IMPULSE and m.keyframes for m in unary_ops)
        if use_native and not has_impulse_kfs:
            try:
                import hbllm_perception_rs  # type: ignore[import-not-found]

                seg_dicts = [m.to_dict() for m in unary_ops]
                pts = hbllm_perception_rs.synthesize_motion_track(seg_dicts, ts_sorted)
                return tuple(
                    TrajectoryKeyframe(
                        t_s=float(p[0]),
                        x=float(p[1]),
                        y=float(p[2]),
                        z=float(p[3]),
                        rot=float(p[4]),
                    )
                    for p in pts
                )
            except ImportError:
                pass
        out: list[TrajectoryKeyframe] = []
        for ts in ts_sorted:
            active = unary_ops[-1]
            for mn in unary_ops:
                if mn.start_s <= ts <= mn.start_s + mn.duration_s + 1e-9 or ts < mn.start_s:
                    active = mn
                    break
            out.append(_evaluate_motion_at_time(active, ts))
        return tuple(out)

    def project_to_scene_keyframes(
        self,
        patch: MotionPatch,
        timestamps: Sequence[float],
        *,
        viewport: SceneViewport | None = None,
    ) -> list[ScenePatch]:
        """Convert symbolic trajectories into animatable canvas ``ScenePatch`` TRANSFORM frames."""
        entity_ids = sorted(
            {
                op.entity_id
                for op in patch.ops
                if op.op == MotionPatchOpType.UPSERT and op.entity_id and op.node
            }
        )
        vp = viewport or SceneViewport()
        frames: list[ScenePatch] = []
        for idx, ts in enumerate(sorted(float(t) for t in timestamps)):
            tf_ops: list[ScenePatchOp] = []
            for eid in entity_ids:
                kfs = self.synthesize_track(patch, eid, [ts])
                if not kfs:
                    continue
                k = kfs[0]
                tf_ops.append(
                    ScenePatchOp(
                        op=ScenePatchOpType.TRANSFORM,
                        id=eid,
                        pose=(k.x, k.y, k.rot, 1.0, 1.0),
                    )
                )
            frames.append(
                ScenePatch(
                    tenant_id=patch.tenant_id,
                    scene_id=patch.scene_id,
                    seq=idx + 1,
                    ops=tuple(tf_ops),
                    viewport=vp,
                    sim_branch=patch.sim_branch,
                    timestamp=ts,
                    base_revision=idx,
                    target_revision=idx + 1,
                )
            )
        return frames

    def verify_analysis_by_synthesis(
        self,
        original_tracks: Sequence[MotionTrackInput],
        graph: CognitiveGraph,
        *,
        tenant_id: str,
        scene_id: str = "default",
        spatial_scale: float = 200.0,
        threshold: float = 0.20,
        ground_truth_events: Sequence[GroundTruthMotionEvent | Mapping[str, Any]] | None = None,
        predicted_semantic_labels: Mapping[str, str] | None = None,
        use_native: bool = True,
    ) -> MotionSynthesisVerificationResult:
        helper = SymbolicMotionProjector()
        patch = helper.project_diff(graph, tenant_id=tenant_id, scene_id=scene_id, full=True)
        recon_map: dict[str, tuple[TrajectoryKeyframe, ...]] = {}
        for trk in original_tracks:
            ts_list = [k.t_s for k in trk.keyframes]
            recon_map[trk.entity_id] = helper.synthesize_track(
                patch, trk.entity_id, ts_list, use_native=use_native
            )

        metrics = evaluate_motion_verification(
            original_tracks,
            recon_map,
            graph,
            tenant_id=tenant_id,
            scene_id=scene_id,
            spatial_scale=spatial_scale,
            ground_truth_events=ground_truth_events,
            predicted_semantic_labels=predicted_semantic_labels,
            use_native=use_native,
        )
        residual = metrics.trajectory_error
        passed = residual <= float(threshold)
        pred_op: TransactionOperation | None = None
        if not passed:
            err_node = PredictionErrorNode(
                id=f"pe_mot_{scene_id}_{uuid.uuid4().hex[:8]}",
                scope=Scope(tenant_id=tenant_id),
                provenance=Provenance(
                    created_by="motion_analysis_by_synthesis",
                    source_node="motion_analysis_by_synthesis",
                ),
                prediction_id=f"motion:{scene_id}",
                predicted_value={"scene_id": scene_id, "tracks_count": len(original_tracks)},
                observed_value={"trajectory_error": residual},
                delta=residual,
                error_magnitude=min(1.0, residual),
                suspected_cause="symbolic_motion_reconstruction_residual_exceeded",
                properties={
                    "scene_id": scene_id,
                    "threshold": float(threshold),
                    "trajectory_error": metrics.trajectory_error,
                    "kinematic_error": metrics.kinematic_error,
                    "event_topology_error": metrics.event_topology_error,
                    "semantic_error": metrics.semantic_error,
                },
            )
            pred_op = TransactionOperation(op=TransactionOp.UPSERT_NODE, node=err_node)

        return MotionSynthesisVerificationResult(
            residual=residual,
            passed=passed,
            threshold=float(threshold),
            reconstructed_by_entity=recon_map,
            prediction_error_op=pred_op,
            metrics=metrics,
        )


__all__ = ["MotionSynthesisVerificationResult", "SymbolicMotionProjector"]
