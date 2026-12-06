"""Video Frame Sequences & Trajectory Tracks -> Symbolic Motion Graph de-renderer (M2).

Extracts persistent entity tracks from raw multi-frame PNG sequences (via layer-0
visual primitives + Hungarian-style greedy nearest-cost association) or direct
kinematic keyframe tracks, fits domain-agnostic mathematical motion primitives
(``REST``, ``TRANSLATE``, ``ROTATE``, ``OSCILLATE``, ``IMPULSE``) plus dyadic
interactions (``APPROACH``, ``RECEDE``, ``FOLLOW``, ``COLLIDE``), and emits 3-stage
HCIR ``TransactionOperation``s without ever mutating graphs directly.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.contracts.motion_scene import (
    MotionAlternative,
    MotionClipPacket,
    MotionNode,
    MotionOp,
    MotionPrimitiveHypothesis,
    MotionProvenance,
    MotionTrackInput,
    TrajectoryKeyframe,
)
from hbllm.hcir.grounding.motion.evidence_store import MotionEvidenceBlobStore
from hbllm.hcir.grounding.relations.dyads import KinematicDyadHistory, SpatialDyad
from hbllm.hcir.grounding.scene.de_renderer import RawPrimitive, _extract_primitives, _rgba_to_hex
from hbllm.hcir.nodes import (
    EntityLifecycle,
    EventNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
    ObservationNode,
    PhysicalEntityNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class MotionDeRenderResult:
    """Pure result returned by ``VideoMotionToSymbolicDeRenderer.de_render``."""

    observation_node_id: str
    entity_ids: list[str]
    event_ids: list[str]
    operations: list[TransactionOperation]
    tracks_count: int
    unary_events_count: int
    dyadic_events_count: int
    hypothesis_ids: list[str] = field(default_factory=list)
    hypotheses: tuple[MotionPrimitiveHypothesis, ...] = ()
    evidence_ref: str = ""


def _enrich_kinematics(kfs: Sequence[TrajectoryKeyframe]) -> tuple[TrajectoryKeyframe, ...]:
    ordered = sorted(kfs, key=lambda k: k.t_s)
    if not ordered:
        return ()
    n = len(ordered)
    v_list: list[tuple[float, float, float]] = []
    for i in range(n):
        if ordered[i].vx != 0.0 or ordered[i].vy != 0.0 or ordered[i].vz != 0.0:
            v_list.append((ordered[i].vx, ordered[i].vy, ordered[i].vz))
            continue
        if n == 1:
            v_list.append((0.0, 0.0, 0.0))
        elif i == 0:
            dt = max(1e-4, ordered[1].t_s - ordered[0].t_s)
            v_list.append(
                (
                    (ordered[1].x - ordered[0].x) / dt,
                    (ordered[1].y - ordered[0].y) / dt,
                    (ordered[1].z - ordered[0].z) / dt,
                )
            )
        elif i == n - 1:
            dt = max(1e-4, ordered[n - 1].t_s - ordered[n - 2].t_s)
            v_list.append(
                (
                    (ordered[n - 1].x - ordered[n - 2].x) / dt,
                    (ordered[n - 1].y - ordered[n - 2].y) / dt,
                    (ordered[n - 1].z - ordered[n - 2].z) / dt,
                )
            )
        else:
            dt = max(1e-4, ordered[i + 1].t_s - ordered[i - 1].t_s)
            v_list.append(
                (
                    (ordered[i + 1].x - ordered[i - 1].x) / dt,
                    (ordered[i + 1].y - ordered[i - 1].y) / dt,
                    (ordered[i + 1].z - ordered[i - 1].z) / dt,
                )
            )

    out: list[TrajectoryKeyframe] = []
    for i, k in enumerate(ordered):
        vx, vy, vz = v_list[i]
        if k.ax != 0.0 or k.ay != 0.0 or k.az != 0.0:
            ax, ay, az = k.ax, k.ay, k.az
        elif n < 2:
            ax, ay, az = 0.0, 0.0, 0.0
        elif i == 0:
            dt = max(1e-4, ordered[1].t_s - ordered[0].t_s)
            ax = (v_list[1][0] - vx) / dt
            ay = (v_list[1][1] - vy) / dt
            az = (v_list[1][2] - vz) / dt
        elif i == n - 1:
            dt = max(1e-4, ordered[n - 1].t_s - ordered[n - 2].t_s)
            ax = (vx - v_list[n - 2][0]) / dt
            ay = (vy - v_list[n - 2][1]) / dt
            az = (vz - v_list[n - 2][2]) / dt
        else:
            dt = max(1e-4, ordered[i + 1].t_s - ordered[i - 1].t_s)
            ax = (v_list[i + 1][0] - v_list[i - 1][0]) / dt
            ay = (v_list[i + 1][1] - v_list[i - 1][1]) / dt
            az = (v_list[i + 1][2] - v_list[i - 1][2]) / dt
        out.append(
            TrajectoryKeyframe(
                t_s=k.t_s,
                x=k.x,
                y=k.y,
                z=k.z,
                rot=k.rot,
                vx=vx,
                vy=vy,
                vz=vz,
                ax=ax,
                ay=ay,
                az=az,
            )
        )
    return tuple(out)


def _extract_tracks_from_frames(
    frames_png: Sequence[tuple[float, bytes]],
    *,
    scene_id: str,
    use_native: bool,
) -> list[MotionTrackInput]:
    ordered = sorted(frames_png, key=lambda item: float(item[0]))
    if not ordered:
        return []

    _, first_png = ordered[0]
    img_w, img_h = Image.open(io.BytesIO(first_png)).size
    diag = math.hypot(float(img_w), float(img_h))
    max_dist = max(48.0, diag * 0.25)

    active_tracks: list[dict[str, Any]] = []
    for frame_idx, (ts, png_bytes) in enumerate(ordered):
        prims: list[RawPrimitive] = _extract_primitives(
            png_bytes,
            color_tolerance=24,
            min_area=16,
            max_regions=64,
            use_native=use_native,
        )
        prims_sorted = sorted(prims, key=lambda p: (-p.area, p.cx, p.cy))

        if frame_idx == 0:
            for tidx, p in enumerate(prims_sorted):
                active_tracks.append(
                    {
                        "track_id": f"trk_{tidx}",
                        "entity_id": f"ent_{scene_id}_mot_{tidx}",
                        "color_rgba": p.rgba,
                        "color_hex": _rgba_to_hex(p.rgba),
                        "shape_kind": p.kind,
                        "w": p.w,
                        "h": p.h,
                        "last_cx": p.cx,
                        "last_cy": p.cy,
                        "keyframes": [TrajectoryKeyframe(t_s=float(ts), x=p.cx, y=p.cy)],
                    }
                )
            continue

        # Greedy minimum-cost track-to-primitive association
        pairs: list[tuple[float, int, int]] = []
        for ti, trk in enumerate(active_tracks):
            for pi, p in enumerate(prims_sorted):
                dist = math.hypot(p.cx - float(trk["last_cx"]), p.cy - float(trk["last_cy"]))
                if dist > max_dist:
                    continue
                r0, g0, b0, _ = trk["color_rgba"]
                r1, g1, b1, _ = p.rgba
                color_diff = (abs(r1 - r0) + abs(g1 - g0) + abs(b1 - b0)) / 3.0
                size_diff = abs(p.w - float(trk["w"])) + abs(p.h - float(trk["h"]))
                cost = dist + 0.35 * color_diff + 0.4 * size_diff
                pairs.append((cost, ti, pi))

        pairs.sort(key=lambda item: item[0])
        matched_t: set[int] = set()
        matched_p: set[int] = set()
        for _, ti, pi in pairs:
            if ti in matched_t or pi in matched_p:
                continue
            matched_t.add(ti)
            matched_p.add(pi)
            trk = active_tracks[ti]
            p = prims_sorted[pi]
            trk["last_cx"] = p.cx
            trk["last_cy"] = p.cy
            trk["w"] = 0.5 * float(trk["w"]) + 0.5 * p.w
            trk["h"] = 0.5 * float(trk["h"]) + 0.5 * p.h
            trk["keyframes"].append(TrajectoryKeyframe(t_s=float(ts), x=p.cx, y=p.cy))

        for pi, p in enumerate(prims_sorted):
            if pi not in matched_p:
                tidx = len(active_tracks)
                active_tracks.append(
                    {
                        "track_id": f"trk_{tidx}",
                        "entity_id": f"ent_{scene_id}_mot_{tidx}",
                        "color_rgba": p.rgba,
                        "color_hex": _rgba_to_hex(p.rgba),
                        "shape_kind": p.kind,
                        "w": p.w,
                        "h": p.h,
                        "last_cx": p.cx,
                        "last_cy": p.cy,
                        "keyframes": [TrajectoryKeyframe(t_s=float(ts), x=p.cx, y=p.cy)],
                    }
                )

    return [
        MotionTrackInput(
            track_id=str(t["track_id"]),
            entity_id=str(t["entity_id"]),
            keyframes=tuple(t["keyframes"]),
            bbox_wh=(float(t["w"]), float(t["h"])),
            color_hex=str(t["color_hex"]),
            shape_kind=str(t["shape_kind"]),
        )
        for t in active_tracks
        if len(t["keyframes"]) >= 1
    ]


def _classify_track_motion(
    track: MotionTrackInput, *, motion_id: str
) -> tuple[MotionNode, float, tuple[MotionAlternative, ...]]:
    kfs = _enrich_kinematics(track.keyframes)
    if not kfs:
        node = MotionNode(op=MotionOp.REST, id=motion_id, entity_id=track.entity_id)
        return node, 0.5, ()

    t0 = kfs[0].t_s
    t1 = kfs[-1].t_s
    dur = max(0.0, t1 - t0)
    x0, y0, z0 = kfs[0].x, kfs[0].y, kfs[0].z
    x1, y1, z1 = kfs[-1].x, kfs[-1].y, kfs[-1].z
    disp = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
    speeds = [math.sqrt(k.vx**2 + k.vy**2 + k.vz**2) for k in kfs]
    accs = [math.sqrt(k.ax**2 + k.ay**2 + k.az**2) for k in kfs]
    mean_spd = sum(speeds) / float(len(speeds))
    max_spd = max(speeds)
    max_acc = max(accs) if accs else 0.0
    rot_delta = kfs[-1].rot - kfs[0].rot

    # Linear OLS velocity + initial point
    if len(kfs) >= 2 and dur > 1e-6:
        ts = [k.t_s - t0 for k in kfs]
        mt = sum(ts) / float(len(ts))
        den = sum((t - mt) ** 2 for t in ts)
        mx = sum(k.x for k in kfs) / float(len(kfs))
        my = sum(k.y for k in kfs) / float(len(kfs))
        mz = sum(k.z for k in kfs) / float(len(kfs))
        vx_fit = (
            sum((ts[i] - mt) * (kfs[i].x - mx) for i in range(len(kfs))) / den
            if den > 1e-9
            else 0.0
        )
        vy_fit = (
            sum((ts[i] - mt) * (kfs[i].y - my) for i in range(len(kfs))) / den
            if den > 1e-9
            else 0.0
        )
        vz_fit = (
            sum((ts[i] - mt) * (kfs[i].z - mz) for i in range(len(kfs))) / den
            if den > 1e-9
            else 0.0
        )
        x0_fit = mx - vx_fit * mt
        y0_fit = my - vy_fit * mt
        z0_fit = mz - vz_fit * mt
    else:
        vx_fit, vy_fit, vz_fit = 0.0, 0.0, 0.0
        x0_fit, y0_fit, z0_fit = x0, y0, z0

    # Check oscillation on dominant axis (x or y)
    xs = [k.x for k in kfs]
    ys = [k.y for k in kfs]
    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    dom_vals = xs if span_x >= span_y else ys
    dom_mean = sum(dom_vals) / float(len(dom_vals))
    centered = [v - dom_mean for v in dom_vals]
    zero_crossings = sum(1 for i in range(1, len(centered)) if centered[i - 1] * centered[i] < 0.0)
    span_dom = max(span_x, span_y)

    trans_alt = MotionNode(
        op=MotionOp.TRANSLATE,
        id=f"{motion_id}_alt_tr",
        entity_id=track.entity_id,
        start_s=t0,
        duration_s=dur,
        x0=x0_fit,
        y0=y0_fit,
        z0=z0_fit,
        vx=vx_fit,
        vy=vy_fit,
        vz=vz_fit,
    )
    rest_alt = MotionNode(
        op=MotionOp.REST,
        id=f"{motion_id}_alt_rest",
        entity_id=track.entity_id,
        start_s=t0,
        duration_s=dur,
        x0=sum(xs) / float(len(xs)),
        y0=sum(ys) / float(len(ys)),
        z0=sum(k.z for k in kfs) / float(len(kfs)),
    )

    if len(kfs) >= 6 and zero_crossings >= 3 and span_dom >= 3.0 and disp < span_dom * 0.85:
        amp = span_dom * 0.5
        # Half-periods observed ~= zero_crossings
        est_freq = max(0.1, (zero_crossings * 0.5) / max(1e-4, dur))
        ax_u, ay_u = (1.0, 0.0) if span_x >= span_y else (0.0, 1.0)
        # Estimate phase from first sample deviation vs amp
        ratio = max(-1.0, min(1.0, centered[0] / max(1e-6, amp)))
        phase = math.asin(ratio)
        if len(centered) >= 2 and centered[1] < centered[0] and centered[0] >= 0.0:
            phase = math.pi - phase
        mnode = MotionNode(
            op=MotionOp.OSCILLATE,
            id=motion_id,
            entity_id=track.entity_id,
            start_s=t0,
            duration_s=dur,
            x0=sum(xs) / float(len(xs)),
            y0=sum(ys) / float(len(ys)),
            z0=sum(k.z for k in kfs) / float(len(kfs)),
            amplitude=amp,
            freq_hz=est_freq,
            phase_rad=phase,
            axis_x=ax_u,
            axis_y=ay_u,
            keyframes=kfs,
        )
        return (
            mnode,
            0.90,
            (MotionAlternative(kind=MotionOp.TRANSLATE.value, confidence=0.38, node=trans_alt),),
        )

    if abs(rot_delta) >= 0.25 and disp < 8.0 and dur > 1e-6:
        mnode = MotionNode(
            op=MotionOp.ROTATE,
            id=motion_id,
            entity_id=track.entity_id,
            start_s=t0,
            duration_s=dur,
            x0=x0,
            y0=y0,
            z0=z0,
            rot0=kfs[0].rot,
            omega=rot_delta / dur,
            keyframes=kfs,
        )
        return (
            mnode,
            0.90,
            (MotionAlternative(kind=MotionOp.REST.value, confidence=0.35, node=rest_alt),),
        )

    if len(kfs) >= 4 and max_acc > 3.0 * max(1.0, mean_spd) and max_spd >= 4.0:
        peak_idx = accs.index(max_acc)
        mnode = MotionNode(
            op=MotionOp.IMPULSE,
            id=motion_id,
            entity_id=track.entity_id,
            start_s=t0,
            duration_s=dur,
            x0=x0,
            y0=y0,
            z0=z0,
            vx=kfs[peak_idx].vx,
            vy=kfs[peak_idx].vy,
            vz=kfs[peak_idx].vz,
            ax=kfs[peak_idx].ax,
            ay=kfs[peak_idx].ay,
            az=kfs[peak_idx].az,
            keyframes=kfs,
        )
        return (
            mnode,
            0.84,
            (MotionAlternative(kind=MotionOp.TRANSLATE.value, confidence=0.58, node=trans_alt),),
        )

    if disp >= 2.0 or mean_spd >= 1.5:
        mnode = MotionNode(
            op=MotionOp.TRANSLATE,
            id=motion_id,
            entity_id=track.entity_id,
            start_s=t0,
            duration_s=dur,
            x0=x0_fit,
            y0=y0_fit,
            z0=z0_fit,
            vx=vx_fit,
            vy=vy_fit,
            vz=vz_fit,
            rot0=kfs[0].rot,
            omega=(rot_delta / dur) if dur > 1e-6 else 0.0,
            keyframes=kfs,
        )
        return (
            mnode,
            0.92,
            (MotionAlternative(kind=MotionOp.REST.value, confidence=0.28, node=rest_alt),),
        )

    return (
        MotionNode(
            op=MotionOp.REST,
            id=motion_id,
            entity_id=track.entity_id,
            start_s=t0,
            duration_s=dur,
            x0=x0,
            y0=y0,
            z0=z0,
            rot0=kfs[0].rot,
            keyframes=kfs,
        ),
        0.91,
        (MotionAlternative(kind=MotionOp.TRANSLATE.value, confidence=0.25, node=trans_alt),),
    )


class VideoMotionToSymbolicDeRenderer:
    """De-renders video frame sequences & kinematic tracks into HCIR motion graphs."""

    def de_render(
        self,
        packet: MotionClipPacket | Mapping[str, Any],
        *,
        tenant_id: str,
        scene_id: str | None = None,
        commit_mode: str = "governed",
        evidence_store: MotionEvidenceBlobStore | None = None,
        use_native: bool = True,
    ) -> MotionDeRenderResult:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        if commit_mode not in ("governed", "hypothesis_only"):
            raise ValueError(f"Unsupported commit_mode {commit_mode!r}")

        if isinstance(packet, MotionClipPacket):
            clip = packet
        else:
            raw_tracks = tuple(
                t if isinstance(t, MotionTrackInput) else MotionTrackInput.from_dict(t)
                for t in (packet.get("tracks") or ())
            )
            clip = MotionClipPacket(
                tracks=raw_tracks,
                frames_png=tuple(packet.get("frames_png") or ()),
                fps=float(packet.get("fps", 10.0)),
                scene_id=str(packet.get("scene_id", "default")),
                timestamp_s=float(packet.get("timestamp_s", 0.0)),
                frame_id=str(packet.get("frame_id", "world_2d")),
            )

        resolved_scene = scene_id or clip.scene_id or "default"
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="video_motion_de_renderer",
            source_node="video_motion_de_renderer",
        )
        extracted_tracks: list[MotionTrackInput] = list(clip.tracks)
        if clip.frames_png:
            extracted_tracks.extend(
                _extract_tracks_from_frames(
                    clip.frames_png, scene_id=resolved_scene, use_native=use_native
                )
            )

        clip_hash = hashlib.sha256(
            json.dumps(
                {
                    "summary": clip.summary_dict(),
                    "tracks": [t.to_dict() for t in extracted_tracks],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        obs_id = f"mot_obs_{resolved_scene}_{clip_hash[:12]}"
        base_ref = (
            evidence_store.put_clip(tenant_id, clip)
            if evidence_store is not None
            else f"motion_hash://{clip_hash[:24]}"
        )

        obs_node = ObservationNode(
            id=obs_id,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.OBSERVED,
            modality="motion",
            description=f"Motion clip {resolved_scene} ({len(extracted_tracks)} tracks, {len(clip.frames_png)} frames)",
            raw_payload={
                "scene_id": resolved_scene,
                "evidence_ref": base_ref,
                "frame_id": clip.frame_id,
                "tracks_count": len(extracted_tracks),
                "frames_count": len(clip.frames_png),
                "schema_version": 2,
            },
            properties={
                "scene_id": resolved_scene,
                "evidence_ref": base_ref,
                "coordinate_frame_id": clip.frame_id,
                "schema_version": 2,
            },
            temporal_span={"start_time": clip.timestamp_s, "end_time": clip.timestamp_s},
            sensor_source="video_motion_de_renderer",
        )

        ops: list[TransactionOperation] = [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=obs_node)
        ]
        entity_ids: list[str] = []
        event_ids: list[str] = []
        hypothesis_ids: list[str] = []
        hypotheses: list[MotionPrimitiveHypothesis] = []
        enriched_tracks: list[tuple[MotionTrackInput, tuple[TrajectoryKeyframe, ...]]] = []
        unary_count = 0
        dyadic_count = 0

        for idx, trk in enumerate(extracted_tracks):
            kfs = _enrich_kinematics(trk.keyframes)
            enriched_tracks.append((trk, kfs))
            ent_id = trk.entity_id or f"ent_{resolved_scene}_mot_{idx}"
            hyp_id = f"hyp_mot_{resolved_scene}_{idx}"
            ev_id = f"mot_{resolved_scene}_{idx}"
            mnode, conf, alts = _classify_track_motion(
                MotionTrackInput(
                    track_id=trk.track_id,
                    entity_id=ent_id,
                    keyframes=kfs,
                    bbox_wh=trk.bbox_wh,
                    color_hex=trk.color_hex,
                    shape_kind=trk.shape_kind,
                ),
                motion_id=ev_id,
            )
            unary_count += 1
            trk_ref = MotionEvidenceBlobStore.make_track_ref(base_ref, trk.track_id)
            mprov = MotionProvenance(
                source_id=obs_id,
                source_hash=clip_hash,
                extractor_id="hbllm.motion.de_renderer",
                extractor_version="2.0.0",
                track_id=trk.track_id,
                coordinate_frame_id=clip.frame_id,
                confidence=conf,
                derived_from=(obs_id,),
                observed_at=clip.timestamp_s,
                schema_version=2,
            )
            prim_hyp = MotionPrimitiveHypothesis(
                primitive_id=hyp_id,
                entity_id=ent_id,
                primary_kind=mnode.op.value,
                motion=mnode,
                confidence=conf,
                source_evidence_ref=trk_ref,
                coordinate_frame_id=clip.frame_id,
                alternatives=alts,
                provenance=mprov,
            )
            hypotheses.append(prim_hyp)
            hypothesis_ids.append(hyp_id)

            last_kf = kfs[-1] if kfs else TrajectoryKeyframe(t_s=0.0, x=0.0, y=0.0)
            bw, bh = trk.bbox_wh
            ent_props = {
                "scene_id": resolved_scene,
                "coordinate_frame_id": clip.frame_id,
                "bbox": [last_kf.x - bw * 0.5, last_kf.y - bh * 0.5, bw, bh],
                "world_pose": [last_kf.x, last_kf.y, last_kf.rot, 1.0, 1.0],
                "velocity": [last_kf.vx, last_kf.vy, last_kf.vz],
                "color": trk.color_hex,
                "kind": trk.shape_kind,
                "track_id": trk.track_id,
                "evidence_ref": trk_ref,
                "motion_provenance": mprov.to_dict(),
                "hypothesis_id": hyp_id,
            }
            ev_data = {
                "scene_id": resolved_scene,
                "entity_id": ent_id,
                "track_id": trk.track_id,
                "coordinate_frame_id": clip.frame_id,
                "duration_s": mnode.duration_s,
                "motion_form": mnode.to_dict(),
                "evidence_ref": trk_ref,
                "motion_provenance": mprov.to_dict(),
                "hypothesis_id": hyp_id,
            }
            hyp_node = HypothesisNode(
                id=hyp_id,
                scope=scope,
                provenance=prov,
                lifecycle=(
                    NodeLifecycle.VALIDATED if commit_mode == "governed" else NodeLifecycle.OBSERVED
                ),
                claim=f"Entity {ent_id} undergoes {mnode.op.value} over {mnode.duration_s:.2f}s",
                confidence=conf,
                properties={
                    "scene_id": resolved_scene,
                    "role": "motion_primitive_hypothesis",
                    "target_entity_id": ent_id,
                    "target_event_id": ev_id,
                    "event_kind": f"motion_{mnode.op.value}",
                    "event_timestamp": mnode.start_s,
                    "entity_properties": ent_props,
                    "event_data": ev_data,
                    "primitive_hypothesis": prim_hyp.to_dict(),
                    "motion_provenance": mprov.to_dict(),
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp_node))

            if commit_mode == "governed":
                ent_node = PhysicalEntityNode(
                    id=ent_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    entity_lifecycle=EntityLifecycle.TRACKED,
                    entity_type=f"moving_{trk.shape_kind}",
                    name=ent_id,
                    properties=ent_props,
                )
                ev_node = EventNode(
                    id=ev_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    event_kind=f"motion_{mnode.op.value}",
                    event_timestamp=mnode.start_s,
                    confidence=conf,
                    event_data=ev_data,
                    properties={
                        "scene_id": resolved_scene,
                        "coordinate_frame_id": clip.frame_id,
                        "evidence_ref": trk_ref,
                        "motion_provenance": mprov.to_dict(),
                    },
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent_node))
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev_node))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_mid_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[ev_id],
                            provenance=prov,
                        ),
                    )
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_ment_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.CHANGES_STATE_OF,
                            sources=[ev_id],
                            targets=[ent_id],
                            provenance=prov,
                        ),
                    )
                )
                entity_ids.append(ent_id)
                event_ids.append(ev_id)

        # Dyadic pairwise motion interactions (APPROACH / RECEDE / FOLLOW / COLLIDE)
        for i in range(len(enriched_tracks)):
            ta, kfs_a = enriched_tracks[i]
            if not kfs_a:
                continue
            ent_a = ta.entity_id or f"ent_{resolved_scene}_mot_{i}"
            for j in range(i + 1, len(enriched_tracks)):
                tb, kfs_b = enriched_tracks[j]
                if not kfs_b:
                    continue
                ent_b = tb.entity_id or f"ent_{resolved_scene}_mot_{j}"
                hist = KinematicDyadHistory(
                    ent_a, ent_b, max_history=max(8, len(kfs_a) + len(kfs_b))
                )
                contact_radius = 0.55 * (
                    max(ta.bbox_wh[0], ta.bbox_wh[1]) + max(tb.bbox_wh[0], tb.bbox_wh[1])
                )
                min_dist = 1e9
                for ka in kfs_a:
                    kb = min(kfs_b, key=lambda b: abs(b.t_s - ka.t_s))
                    dx = kb.x - ka.x
                    dy = kb.y - ka.y
                    dz = kb.z - ka.z
                    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                    min_dist = min(min_dist, dist)
                    rel_spd = math.sqrt(
                        (kb.vx - ka.vx) ** 2 + (kb.vy - ka.vy) ** 2 + (kb.vz - ka.vz) ** 2
                    )
                    c_spd = math.sqrt(
                        ((ka.vx + kb.vx) * 0.5) ** 2
                        + ((ka.vy + kb.vy) * 0.5) ** 2
                        + ((ka.vz + kb.vz) * 0.5) ** 2
                    )
                    hist.add_sample(
                        SpatialDyad(
                            subject_id=ent_a,
                            object_id=ent_b,
                            distance=dist,
                            dx=dx,
                            dy=dy,
                            dz=dz,
                            relative_speed=rel_spd,
                            centroid_speed=c_spd,
                            contact=(dist <= contact_radius),
                            timestamp=ka.t_s,
                        )
                    )

                if hist.sample_count() < 2:
                    continue
                d_start = hist._samples[0].distance
                d_end = hist._samples[-1].distance
                dd = d_end - d_start
                va0 = kfs_a[-1].vx, kfs_a[-1].vy
                vb0 = kfs_b[-1].vx, kfs_b[-1].vy
                sp_a = math.hypot(*va0)
                sp_b = math.hypot(*vb0)
                vel_cos = (
                    (va0[0] * vb0[0] + va0[1] * vb0[1]) / max(1e-6, sp_a * sp_b)
                    if sp_a >= 1.5 and sp_b >= 1.5
                    else 0.0
                )

                dyad_op: MotionOp | None = None
                if min_dist <= contact_radius and d_start > contact_radius:
                    dyad_op = MotionOp.COLLIDE
                elif dd <= -4.0:
                    dyad_op = MotionOp.APPROACH
                elif dd >= 4.0:
                    dyad_op = MotionOp.RECEDE
                elif vel_cos >= 0.70 and hist.distance_variance() < max(
                    9.0, 0.08 * hist.mean_distance() ** 2
                ):
                    dyad_op = MotionOp.FOLLOW

                if dyad_op is None:
                    continue
                dyadic_count += 1
                dyad_id = f"mot_{resolved_scene}_dyad_{i}_{j}_{dyad_op.value}"
                dyad_hyp_id = f"hyp_mot_{resolved_scene}_dyad_{i}_{j}_{dyad_op.value}"
                m_dyad = MotionNode(
                    op=dyad_op,
                    id=dyad_id,
                    entity_id=ent_a,
                    secondary_entity_id=ent_b,
                    start_s=kfs_a[0].t_s,
                    duration_s=max(0.0, kfs_a[-1].t_s - kfs_a[0].t_s),
                )
                dyad_prov = MotionProvenance(
                    source_id=obs_id,
                    source_hash=clip_hash,
                    extractor_id="hbllm.motion.dyadic",
                    extractor_version="2.0.0",
                    track_id=f"{ta.track_id}<->{tb.track_id}",
                    coordinate_frame_id=clip.frame_id,
                    confidence=0.88,
                    derived_from=(obs_id,),
                    observed_at=clip.timestamp_s,
                    schema_version=2,
                )
                dyad_hyp = MotionPrimitiveHypothesis(
                    primitive_id=dyad_hyp_id,
                    entity_id=ent_a,
                    primary_kind=dyad_op.value,
                    motion=m_dyad,
                    confidence=0.88,
                    source_evidence_ref=base_ref,
                    coordinate_frame_id=clip.frame_id,
                    alternatives=(),
                    provenance=dyad_prov,
                )
                hypotheses.append(dyad_hyp)
                hypothesis_ids.append(dyad_hyp_id)

                dyad_ev_data = {
                    "scene_id": resolved_scene,
                    "entity_id": ent_a,
                    "secondary_entity_id": ent_b,
                    "coordinate_frame_id": clip.frame_id,
                    "duration_s": m_dyad.duration_s,
                    "motion_form": m_dyad.to_dict(),
                    "evidence_ref": base_ref,
                    "motion_provenance": dyad_prov.to_dict(),
                    "hypothesis_id": dyad_hyp_id,
                }
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node=HypothesisNode(
                            id=dyad_hyp_id,
                            scope=scope,
                            provenance=prov,
                            lifecycle=(
                                NodeLifecycle.VALIDATED
                                if commit_mode == "governed"
                                else NodeLifecycle.OBSERVED
                            ),
                            claim=f"Dyad ({ent_a}, {ent_b}) exhibits {dyad_op.value}",
                            confidence=0.88,
                            properties={
                                "scene_id": resolved_scene,
                                "role": "motion_primitive_hypothesis",
                                "target_entity_id": ent_a,
                                "secondary_entity_id": ent_b,
                                "target_event_id": dyad_id,
                                "event_kind": f"motion_{dyad_op.value}",
                                "event_timestamp": m_dyad.start_s,
                                "event_data": dyad_ev_data,
                                "primitive_hypothesis": dyad_hyp.to_dict(),
                                "motion_provenance": dyad_prov.to_dict(),
                            },
                        ),
                    )
                )

                if commit_mode == "governed":
                    dyad_ev = EventNode(
                        id=dyad_id,
                        scope=scope,
                        provenance=prov,
                        lifecycle=NodeLifecycle.OBSERVED,
                        event_kind=f"motion_{dyad_op.value}",
                        event_timestamp=m_dyad.start_s,
                        confidence=0.88,
                        event_data=dyad_ev_data,
                        properties={
                            "scene_id": resolved_scene,
                            "evidence_ref": base_ref,
                            "motion_provenance": dyad_prov.to_dict(),
                        },
                    )
                    ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=dyad_ev))
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_did_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.IDENTIFIES,
                                sources=[obs_id],
                                targets=[dyad_id],
                                provenance=prov,
                            ),
                        )
                    )
                    event_ids.append(dyad_id)

        return MotionDeRenderResult(
            observation_node_id=obs_id,
            entity_ids=entity_ids,
            event_ids=event_ids,
            operations=ops,
            tracks_count=len(extracted_tracks),
            unary_events_count=unary_count,
            dyadic_events_count=dyadic_count,
            hypothesis_ids=hypothesis_ids,
            hypotheses=tuple(hypotheses),
            evidence_ref=base_ref,
        )


__all__ = ["MotionDeRenderResult", "VideoMotionToSymbolicDeRenderer"]
