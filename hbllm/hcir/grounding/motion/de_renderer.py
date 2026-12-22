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
import json
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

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
from hbllm.hcir.grounding.scene.de_renderer import (
    RawPrimitive,
    _drop_antialias_border_shells,
    _extract_primitives,
    _normalize_illumination_rgba,
    _rgba_to_hex,
)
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
from hbllm.perception.safe_image import safe_open_image_bytes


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


def _single_patch_phase_corr(prev_p: np.ndarray, curr_p: np.ndarray) -> tuple[float, float] | None:
    if prev_p.shape != curr_p.shape or prev_p.ndim != 2:
        return None
    h_raw, w_raw = prev_p.shape
    if h_raw < 18 or w_raw < 18:
        return None
    pf = prev_p.astype(np.float64)
    cf = curr_p.astype(np.float64)
    pg = (pf[:-1, 1:] - pf[:-1, :-1]) + 1j * (pf[1:, :-1] - pf[:-1, :-1])
    cg = (cf[:-1, 1:] - cf[:-1, :-1]) + 1j * (cf[1:, :-1] - cf[:-1, :-1])
    h, w = pg.shape
    win = np.outer(np.hanning(h).astype(np.float64), np.hanning(w).astype(np.float64))
    p = pg * win
    c = cg * win
    if float(np.std(np.abs(p))) < 1e-3 or float(np.std(np.abs(c))) < 1e-3:
        return None
    fp = np.fft.fft2(p)
    fc = np.fft.fft2(c)
    cross = fc * np.conj(fp)
    r_mat = cross / np.maximum(np.abs(cross), 1e-9)
    corr = np.fft.ifft2(r_mat).real
    max_idx = int(np.argmax(corr))
    py, px = divmod(max_idx, w)
    peak = float(corr[py, px])
    if peak < 0.05:
        return None

    xm = (px - 1) % w
    xp = (px + 1) % w
    ym = (py - 1) % h
    yp = (py + 1) % h
    denom_x = float(corr[py, xm]) - 2.0 * peak + float(corr[py, xp])
    denom_y = float(corr[ym, px]) - 2.0 * peak + float(corr[yp, px])
    sub_x = 0.5 * (float(corr[py, xm]) - float(corr[py, xp])) / denom_x if denom_x < -1e-9 else 0.0
    sub_y = 0.5 * (float(corr[ym, px]) - float(corr[yp, px])) / denom_y if denom_y < -1e-9 else 0.0
    sub_x = max(-0.5, min(0.5, sub_x))
    sub_y = max(-0.5, min(0.5, sub_y))

    fx = float(px) + sub_x
    fy = float(py) + sub_y
    dx = fx - float(w) if fx > w * 0.5 else fx
    dy = fy - float(h) if fy > h * 0.5 else fy
    max_shift = 0.25 * float(min(h, w))
    if abs(dx) > max_shift or abs(dy) > max_shift:
        return None
    return (dx, dy)


def _estimate_frame_shift_phase_corr(
    prev_gray: np.ndarray, curr_gray: np.ndarray
) -> tuple[float, float]:
    """Estimate global 2D camera translation (dx, dy) robustly via 2x3 tile median phase corr."""
    if prev_gray.shape != curr_gray.shape or prev_gray.ndim != 2:
        return (0.0, 0.0)
    h, w = prev_gray.shape
    if h < 48 or w < 48:
        return _single_patch_phase_corr(prev_gray, curr_gray) or (0.0, 0.0)

    dxs: list[float] = []
    dys: list[float] = []
    rows, cols = 2, 3
    th, tw = h // rows, w // cols
    for ry in range(rows):
        for cx in range(cols):
            y0, y1 = ry * th, h if ry == rows - 1 else (ry + 1) * th
            x0, x1 = cx * tw, w if cx == cols - 1 else (cx + 1) * tw
            est = _single_patch_phase_corr(prev_gray[y0:y1, x0:x1], curr_gray[y0:y1, x0:x1])
            if est is not None:
                dxs.append(est[0])
                dys.append(est[1])
    if len(dxs) >= 2:
        return (float(np.median(dxs)), float(np.median(dys)))
    return _single_patch_phase_corr(prev_gray, curr_gray) or (0.0, 0.0)


def _extract_tracks_from_frames(
    frames_png: Sequence[tuple[float, bytes]],
    *,
    scene_id: str,
    use_native: bool,
    max_occlusion_frames: int = 3,
    normalize_illumination: bool = False,
    compensate_camera_motion: bool = False,
) -> list[MotionTrackInput]:
    ordered = sorted(frames_png, key=lambda item: float(item[0]))
    if not ordered:
        return []

    _, first_png = ordered[0]
    img_w, img_h = safe_open_image_bytes(first_png).size
    diag = math.hypot(float(img_w), float(img_h))
    max_dist = max(48.0, diag * 0.25)

    active_tracks: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    cum_dx = 0.0
    cum_dy = 0.0
    color_tol = 55 if normalize_illumination else 24
    min_blob_area = 100 if normalize_illumination else 16

    for frame_idx, (ts, raw_png) in enumerate(ordered):
        t_cur = float(ts)
        if compensate_camera_motion:
            curr_gray = np.asarray(
                safe_open_image_bytes(raw_png, convert_mode="L"), dtype=np.float64
            )
            if prev_gray is not None:
                dx, dy = _estimate_frame_shift_phase_corr(prev_gray, curr_gray)
                cum_dx += dx
                cum_dy += dy
            prev_gray = curr_gray
        png_bytes = _normalize_illumination_rgba(raw_png) if normalize_illumination else raw_png

        prims: list[RawPrimitive] = _extract_primitives(
            png_bytes,
            color_tolerance=color_tol,
            min_area=min_blob_area,
            max_regions=64,
            use_native=use_native,
        )
        if normalize_illumination:
            prims = _drop_antialias_border_shells(prims)
        if compensate_camera_motion and (cum_dx != 0.0 or cum_dy != 0.0):
            prims = [
                RawPrimitive(
                    kind=p.kind,
                    x=p.x - cum_dx,
                    y=p.y - cum_dy,
                    w=p.w,
                    h=p.h,
                    cx=p.cx - cum_dx,
                    cy=p.cy - cum_dy,
                    area=p.area,
                    fill_ratio=p.fill_ratio,
                    rgba=p.rgba,
                    points=tuple((px - cum_dx, py - cum_dy) for px, py in p.points),
                    confidence=p.confidence,
                )
                for p in prims
            ]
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
                        "last_t": t_cur,
                        "vx": 0.0,
                        "vy": 0.0,
                        "missed": 0,
                        "keyframes": [TrajectoryKeyframe(t_s=t_cur, x=p.cx, y=p.cy)],
                    }
                )
            continue

        # Greedy minimum-cost track-to-primitive association using constant-velocity prediction
        pairs: list[tuple[float, int, int]] = []
        for ti, trk in enumerate(active_tracks):
            if int(trk["missed"]) > max_occlusion_frames:
                continue
            dt_gap = max(0.0, t_cur - float(trk["last_t"]))
            pred_x = float(trk["last_cx"]) + float(trk["vx"]) * dt_gap
            pred_y = float(trk["last_cy"]) + float(trk["vy"]) * dt_gap
            tol = max_dist * (1.0 + 0.35 * float(trk["missed"]))
            for pi, p in enumerate(prims_sorted):
                dist = math.hypot(p.cx - pred_x, p.cy - pred_y)
                if dist > tol:
                    continue
                r0, g0, b0, _ = trk["color_rgba"]
                r1, g1, b1, _ = p.rgba
                color_diff = (abs(r1 - r0) + abs(g1 - g0) + abs(b1 - b0)) / 3.0
                size_diff = abs(p.w - float(trk["w"])) + abs(p.h - float(trk["h"]))
                cost = dist + 0.45 * color_diff + 0.35 * size_diff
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
            dt = max(1e-4, t_cur - float(trk["last_t"]))
            inst_vx = (p.cx - float(trk["last_cx"])) / dt
            inst_vy = (p.cy - float(trk["last_cy"])) / dt
            if len(trk["keyframes"]) == 1:
                trk["vx"], trk["vy"] = inst_vx, inst_vy
            else:
                trk["vx"] = 0.4 * float(trk["vx"]) + 0.6 * inst_vx
                trk["vy"] = 0.4 * float(trk["vy"]) + 0.6 * inst_vy
            trk["last_cx"] = p.cx
            trk["last_cy"] = p.cy
            trk["last_t"] = t_cur
            trk["missed"] = 0
            trk["w"] = 0.5 * float(trk["w"]) + 0.5 * p.w
            trk["h"] = 0.5 * float(trk["h"]) + 0.5 * p.h
            trk["keyframes"].append(TrajectoryKeyframe(t_s=t_cur, x=p.cx, y=p.cy))

        for ti, trk in enumerate(active_tracks):
            if ti not in matched_t:
                trk["missed"] = int(trk["missed"]) + 1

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
                        "last_t": t_cur,
                        "vx": 0.0,
                        "vy": 0.0,
                        "missed": 0,
                        "keyframes": [TrajectoryKeyframe(t_s=t_cur, x=p.cx, y=p.cy)],
                    }
                )

    confirmed = (
        [t for t in active_tracks if len(t["keyframes"]) >= 3]
        if normalize_illumination and len(ordered) >= 4
        else active_tracks
    )
    if not confirmed:
        confirmed = active_tracks

    return [
        MotionTrackInput(
            track_id=str(t["track_id"]),
            entity_id=str(t["entity_id"]),
            keyframes=tuple(t["keyframes"]),
            bbox_wh=(float(t["w"]), float(t["h"])),
            color_hex=str(t["color_hex"]),
            shape_kind=str(t["shape_kind"]),
        )
        for t in confirmed
        if len(t["keyframes"]) >= 1
    ]


def _solve_3x3_py(a: list[list[float]], b: list[float]) -> list[float] | None:
    mat = [row[:] for row in a]
    vec = b[:]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-12:
            return None
        if piv != col:
            mat[piv], mat[col] = mat[col], mat[piv]
            vec[piv], vec[col] = vec[col], vec[piv]
        div = mat[col][col]
        for j in range(col, 3):
            mat[col][j] /= div
        vec[col] /= div
        for row in range(3):
            if row == col:
                continue
            factor = mat[row][col]
            for j in range(col, 3):
                mat[row][j] -= factor * mat[col][j]
            vec[row] -= factor * vec[col]
    return vec


def _fit_linear_1d_py(ts: Sequence[float], vs: Sequence[float]) -> tuple[float, float, float]:
    n = len(ts)
    if n == 0:
        return (0.0, 0.0, 0.0)
    if n == 1:
        return (vs[0], 0.0, 0.0)
    mt = sum(ts) / float(n)
    mv = sum(vs) / float(n)
    den = sum((t - mt) ** 2 for t in ts)
    num = sum((ts[i] - mt) * (vs[i] - mv) for i in range(n))
    v = num / den if den > 1e-12 else 0.0
    x0 = mv - v * mt
    mse = sum((vs[i] - (x0 + v * ts[i])) ** 2 for i in range(n)) / float(n)
    return (x0, v, math.sqrt(mse))


def _fit_quad_1d_py(
    ts: Sequence[float], vs: Sequence[float]
) -> tuple[float, float, float, float] | None:
    n = len(ts)
    if n < 4:
        return None
    s0 = float(n)
    s1 = sum(ts)
    s2 = sum(t * t for t in ts)
    s3 = sum(t * t * t for t in ts)
    s4 = sum(t * t * t * t for t in ts)
    b0 = sum(vs)
    b1 = sum(ts[i] * vs[i] for i in range(n))
    b2 = sum(ts[i] * ts[i] * vs[i] for i in range(n))
    coef = _solve_3x3_py([[s0, s1, s2], [s1, s2, s3], [s2, s3, s4]], [b0, b1, b2])
    if coef is None:
        return None
    c0, c1, a_val = coef[0], coef[1], coef[2] * 2.0
    mse = sum((vs[i] - (c0 + c1 * ts[i] + 0.5 * a_val * ts[i] * ts[i])) ** 2 for i in range(n)) / s0
    return (c0, c1, a_val, math.sqrt(mse))


def _try_fit_orbit_py(
    kfs: Sequence[TrajectoryKeyframe],
    *,
    motion_id: str,
    entity_id: str,
) -> tuple[MotionNode, float, tuple[MotionAlternative, ...]] | None:
    n = len(kfs)
    if n < 8:
        return None
    dur = max(0.0, kfs[-1].t_s - kfs[0].t_s)
    if dur <= 1e-6:
        return None
    nf = float(n)
    sx = sum(k.x for k in kfs)
    sy = sum(k.y for k in kfs)
    sxx = sum(k.x * k.x for k in kfs)
    syy = sum(k.y * k.y for k in kfs)
    sxy = sum(k.x * k.y for k in kfs)
    sxr = sum(k.x * (k.x * k.x + k.y * k.y) for k in kfs)
    syr = sum(k.y * (k.x * k.x + k.y * k.y) for k in kfs)
    sr = sum(k.x * k.x + k.y * k.y for k in kfs)
    coef = _solve_3x3_py([[sxx, sxy, sx], [sxy, syy, sy], [sx, sy, nf]], [sxr, syr, sr])
    if coef is None:
        return None
    cx, cy = 0.5 * coef[0], 0.5 * coef[1]
    radii = [math.hypot(k.x - cx, k.y - cy) for k in kfs]
    mean_r = sum(radii) / nf
    if mean_r < 4.0 or not math.isfinite(mean_r):
        return None
    r_cv = math.sqrt(sum((r - mean_r) ** 2 for r in radii) / nf) / mean_r
    if r_cv > 0.14:
        return None
    angles = [math.atan2(kfs[0].y - cy, kfs[0].x - cx)]
    for k in kfs[1:]:
        raw = math.atan2(k.y - cy, k.x - cx)
        prev = angles[-1]
        diff = raw - prev
        while diff > math.pi:
            diff -= 2.0 * math.pi
        while diff < -math.pi:
            diff += 2.0 * math.pi
        angles.append(prev + diff)
    if abs(angles[-1] - angles[0]) < 1.2:
        return None
    dt_arr = [k.t_s - kfs[0].t_s for k in kfs]
    phase_fit, omega_fit, ang_rmse = _fit_linear_1d_py(dt_arr, angles)
    if ang_rmse > 0.25:
        return None
    node = MotionNode(
        op=MotionOp.ORBIT,
        id=motion_id,
        entity_id=entity_id,
        start_s=kfs[0].t_s,
        duration_s=dur,
        x0=cx,
        y0=cy,
        z0=kfs[0].z,
        omega=omega_fit,
        freq_hz=abs(omega_fit) / (2.0 * math.pi),
        phase_rad=phase_fit,
        radius=mean_r,
        keyframes=tuple(kfs),
    )
    return (node, max(0.7, min(0.98, 0.95 - r_cv)), ())


def _segment_alt(
    mnode: MotionNode, kfs: Sequence[TrajectoryKeyframe], entity_id: str
) -> tuple[MotionAlternative, ...]:
    if not kfs:
        return ()
    xs = [k.x for k in kfs]
    ys = [k.y for k in kfs]
    zs = [k.z for k in kfs]
    t0 = kfs[0].t_s
    dur = max(0.0, kfs[-1].t_s - t0)
    dt_arr = [k.t_s - t0 for k in kfs]
    x0_l, vx_l, _ = _fit_linear_1d_py(dt_arr, xs)
    y0_l, vy_l, _ = _fit_linear_1d_py(dt_arr, ys)
    z0_l, vz_l, _ = _fit_linear_1d_py(dt_arr, zs)
    trans_alt = MotionNode(
        op=MotionOp.TRANSLATE,
        id=f"{mnode.id}_alt_tr",
        entity_id=entity_id,
        start_s=t0,
        duration_s=dur,
        x0=x0_l,
        y0=y0_l,
        z0=z0_l,
        vx=vx_l,
        vy=vy_l,
        vz=vz_l,
    )
    rest_alt = MotionNode(
        op=MotionOp.REST,
        id=f"{mnode.id}_alt_rest",
        entity_id=entity_id,
        start_s=t0,
        duration_s=dur,
        x0=sum(xs) / float(len(xs)),
        y0=sum(ys) / float(len(ys)),
        z0=sum(zs) / float(len(zs)),
    )
    if mnode.op == MotionOp.TRANSLATE:
        return (MotionAlternative(kind=MotionOp.REST.value, confidence=0.28, node=rest_alt),)
    if mnode.op == MotionOp.IMPULSE:
        return (MotionAlternative(kind=MotionOp.TRANSLATE.value, confidence=0.58, node=trans_alt),)
    if mnode.op in (MotionOp.ROTATE, MotionOp.ORBIT):
        return (MotionAlternative(kind=MotionOp.REST.value, confidence=0.35, node=rest_alt),)
    return (MotionAlternative(kind=MotionOp.TRANSLATE.value, confidence=0.35, node=trans_alt),)


def _classify_single_segment_py(
    kfs: Sequence[TrajectoryKeyframe],
    *,
    motion_id: str,
    entity_id: str,
    speed_threshold: float = 1.5,
    accel_threshold: float = 5.0,
) -> tuple[MotionNode, float, tuple[MotionAlternative, ...]]:
    if not kfs:
        node = MotionNode(op=MotionOp.REST, id=motion_id, entity_id=entity_id)
        return node, 0.5, ()

    orb = _try_fit_orbit_py(kfs, motion_id=motion_id, entity_id=entity_id)
    if orb is not None:
        return orb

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

    xs = [k.x for k in kfs]
    ys = [k.y for k in kfs]
    zs = [k.z for k in kfs]
    dt_arr = [k.t_s - t0 for k in kfs]
    x0_fit, vx_fit, ex_l = _fit_linear_1d_py(dt_arr, xs)
    y0_fit, vy_fit, ey_l = _fit_linear_1d_py(dt_arr, ys)
    z0_fit, vz_fit, ez_l = _fit_linear_1d_py(dt_arr, zs)
    lin_rmse = math.sqrt(ex_l * ex_l + ey_l * ey_l + ez_l * ez_l)

    span_x = max(xs) - min(xs)
    span_y = max(ys) - min(ys)
    dom_vals = xs if span_x >= span_y else ys
    dom_mean = sum(dom_vals) / float(len(dom_vals))
    centered = [v - dom_mean for v in dom_vals]
    nz_centered = [v for v in centered if abs(v) > 1e-6]
    zero_crossings = sum(
        1 for a, b in zip(nz_centered, nz_centered[1:], strict=False) if a * b < 0.0
    )
    span_dom = max(span_x, span_y)

    if len(kfs) >= 6 and zero_crossings >= 3 and span_dom >= 3.0 and disp < span_dom * 0.85:
        amp = span_dom * 0.5
        est_freq = max(0.1, (zero_crossings * 0.5) / max(1e-4, dur))
        ax_u, ay_u = (1.0, 0.0) if span_x >= span_y else (0.0, 1.0)
        ratio = max(-1.0, min(1.0, centered[0] / max(1e-6, amp)))
        phase = math.asin(ratio)
        if len(centered) >= 2 and centered[1] < centered[0] and centered[0] >= 0.0:
            phase = math.pi - phase
        mnode = MotionNode(
            op=MotionOp.OSCILLATE,
            id=motion_id,
            entity_id=entity_id,
            start_s=t0,
            duration_s=dur,
            x0=sum(xs) / float(len(xs)),
            y0=sum(ys) / float(len(ys)),
            z0=sum(zs) / float(len(zs)),
            amplitude=amp,
            freq_hz=est_freq,
            phase_rad=phase,
            axis_x=ax_u,
            axis_y=ay_u,
            keyframes=tuple(kfs),
        )
        return (mnode, 0.90, _segment_alt(mnode, kfs, entity_id))

    if abs(rot_delta) >= 0.25 and disp < 8.0 and dur > 1e-6:
        mnode = MotionNode(
            op=MotionOp.ROTATE,
            id=motion_id,
            entity_id=entity_id,
            start_s=t0,
            duration_s=dur,
            x0=x0,
            y0=y0,
            z0=z0,
            rot0=kfs[0].rot,
            omega=rot_delta / dur,
            keyframes=tuple(kfs),
        )
        return (mnode, 0.90, _segment_alt(mnode, kfs, entity_id))

    qx, qy, qz = (
        _fit_quad_1d_py(dt_arr, xs),
        _fit_quad_1d_py(dt_arr, ys),
        _fit_quad_1d_py(dt_arr, zs),
    )
    if qx is not None and qy is not None and qz is not None:
        quad_rmse = math.sqrt(qx[3] ** 2 + qy[3] ** 2 + qz[3] ** 2)
        a_mag = math.sqrt(qx[2] ** 2 + qy[2] ** 2 + qz[2] ** 2)
        if a_mag >= accel_threshold and quad_rmse < lin_rmse * 0.65 and quad_rmse < 3.0:
            mnode = MotionNode(
                op=MotionOp.TRANSLATE,
                id=motion_id,
                entity_id=entity_id,
                start_s=t0,
                duration_s=dur,
                x0=qx[0],
                y0=qy[0],
                z0=qz[0],
                vx=qx[1],
                vy=qy[1],
                vz=qz[1],
                ax=qx[2],
                ay=qy[2],
                az=qz[2],
                rot0=kfs[0].rot,
                omega=(rot_delta / dur) if dur > 1e-6 else 0.0,
                keyframes=tuple(kfs),
            )
            return (mnode, 0.92, _segment_alt(mnode, kfs, entity_id))

    if len(kfs) >= 4 and max_acc > 3.0 * max(1.0, mean_spd) and max_spd >= 4.0 and lin_rmse > 1.5:
        peak_idx = accs.index(max_acc)
        mnode = MotionNode(
            op=MotionOp.IMPULSE,
            id=motion_id,
            entity_id=entity_id,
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
            keyframes=tuple(kfs),
        )
        return (mnode, 0.84, _segment_alt(mnode, kfs, entity_id))

    if disp >= 2.0 or mean_spd >= speed_threshold:
        mnode = MotionNode(
            op=MotionOp.TRANSLATE,
            id=motion_id,
            entity_id=entity_id,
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
            keyframes=tuple(kfs),
        )
        return (mnode, 0.92, _segment_alt(mnode, kfs, entity_id))

    mnode = MotionNode(
        op=MotionOp.REST,
        id=motion_id,
        entity_id=entity_id,
        start_s=t0,
        duration_s=dur,
        x0=x0,
        y0=y0,
        z0=z0,
        rot0=kfs[0].rot,
        keyframes=tuple(kfs),
    )
    return (mnode, 0.91, _segment_alt(mnode, kfs, entity_id))


def _extract_motion_segments_python(
    kfs: Sequence[TrajectoryKeyframe],
    *,
    entity_id: str,
    speed_threshold: float = 1.5,
    accel_threshold: float = 5.0,
) -> list[tuple[MotionNode, float, tuple[MotionAlternative, ...]]]:
    n = len(kfs)
    if n <= 1:
        return [
            _classify_single_segment_py(
                kfs,
                motion_id="tmp",
                entity_id=entity_id,
                speed_threshold=speed_threshold,
                accel_threshold=accel_threshold,
            )
        ]

    # Check smooth global models before piecewise change-point segmentation
    orb = _try_fit_orbit_py(kfs, motion_id="tmp", entity_id=entity_id)
    if orb is not None:
        return [orb]

    seg_global = _classify_single_segment_py(
        kfs,
        motion_id="tmp",
        entity_id=entity_id,
        speed_threshold=speed_threshold,
        accel_threshold=accel_threshold,
    )
    if seg_global[0].op == MotionOp.OSCILLATE:
        return [seg_global]
    if n >= 5:
        dt_arr = [k.t_s - kfs[0].t_s for k in kfs]
        xs = [k.x for k in kfs]
        ys = [k.y for k in kfs]
        zs = [k.z for k in kfs]
        _, _, ex_l = _fit_linear_1d_py(dt_arr, xs)
        _, _, ey_l = _fit_linear_1d_py(dt_arr, ys)
        _, _, ez_l = _fit_linear_1d_py(dt_arr, zs)
        lin_rmse = math.sqrt(ex_l * ex_l + ey_l * ey_l + ez_l * ez_l)
        qx = _fit_quad_1d_py(dt_arr, xs)
        qy = _fit_quad_1d_py(dt_arr, ys)
        qz = _fit_quad_1d_py(dt_arr, zs)
        if qx is not None and qy is not None and qz is not None:
            quad_rmse = math.sqrt(qx[3] ** 2 + qy[3] ** 2 + qz[3] ** 2)
            a_mag = math.sqrt(qx[2] ** 2 + qy[2] ** 2 + qz[2] ** 2)
            if a_mag >= accel_threshold and quad_rmse < lin_rmse * 0.55 and quad_rmse < 2.0:
                return [seg_global]

    speeds = [math.sqrt(k.vx**2 + k.vy**2 + k.vz**2) for k in kfs]
    split_pts = [0]
    if n >= 7:
        last_split = 0
        moving = [s >= speed_threshold for s in speeds]
        for i in range(3, n - 2):
            if i - last_split < 3:
                continue
            regime_change = (
                moving[i] != moving[i - 1]
                and moving[i + 1] == moving[i]
                and moving[i + 2] == moving[i]
            )
            sharp_turn = False
            if (
                moving[i - 1]
                and moving[i]
                and speeds[i - 1] >= speed_threshold * 1.5
                and speeds[i] >= speed_threshold * 1.5
            ):
                dot = (
                    kfs[i - 1].vx * kfs[i].vx
                    + kfs[i - 1].vy * kfs[i].vy
                    + kfs[i - 1].vz * kfs[i].vz
                )
                if dot / max(1e-9, speeds[i - 1] * speeds[i]) < 0.35:
                    sharp_turn = True
            if regime_change or sharp_turn:
                split_pts.append(i)
                last_split = i
    split_pts.append(n)

    out: list[tuple[MotionNode, float, tuple[MotionAlternative, ...]]] = []
    for a, b in zip(split_pts, split_pts[1:], strict=False):
        if b > a:
            out.append(
                _classify_single_segment_py(
                    kfs[a:b],
                    motion_id="tmp",
                    entity_id=entity_id,
                    speed_threshold=speed_threshold,
                    accel_threshold=accel_threshold,
                )
            )
    return out or [seg_global]


def _segment_track_motion(
    track: MotionTrackInput,
    *,
    motion_id_prefix: str,
    use_native: bool = True,
    speed_threshold: float = 1.5,
) -> list[tuple[MotionNode, float, tuple[MotionAlternative, ...], tuple[TrajectoryKeyframe, ...]]]:
    kfs = _enrich_kinematics(track.keyframes)
    if not kfs:
        node = MotionNode(op=MotionOp.REST, id=motion_id_prefix, entity_id=track.entity_id)
        return [(node, 0.5, (), ())]

    raw_segs: list[tuple[MotionNode, float, tuple[MotionAlternative, ...]]] = []
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            segs_rs = hbllm_perception_rs.extract_motion_segments(
                [k.t_s for k in kfs],
                [k.x for k in kfs],
                [k.y for k in kfs],
                [k.z for k in kfs],
                [k.rot for k in kfs],
                speed_threshold=speed_threshold,
                accel_threshold=5.0,
            )
            for s in segs_rs:
                seg_kfs = (
                    tuple(
                        k
                        for k in kfs
                        if float(s.start_s) - 1e-6
                        <= k.t_s
                        <= float(s.start_s) + float(s.duration_s) + 1e-6
                    )
                    or kfs
                )
                mn = MotionNode(
                    op=MotionOp(str(s.kind)),
                    id="tmp",
                    entity_id=track.entity_id,
                    start_s=float(s.start_s),
                    duration_s=float(s.duration_s),
                    x0=float(s.x0),
                    y0=float(s.y0),
                    z0=float(s.z0),
                    vx=float(s.vx),
                    vy=float(s.vy),
                    vz=float(s.vz),
                    ax=float(s.ax),
                    ay=float(s.ay),
                    az=float(s.az),
                    rot0=float(s.rot0),
                    omega=float(s.omega),
                    amplitude=float(s.amplitude),
                    freq_hz=float(s.freq_hz),
                    phase_rad=float(s.phase_rad),
                    axis_x=float(s.axis_x),
                    axis_y=float(s.axis_y),
                    radius=float(s.radius),
                    keyframes=seg_kfs,
                )
                raw_segs.append(
                    (mn, float(s.confidence), _segment_alt(mn, seg_kfs, track.entity_id))
                )
        except ImportError:
            raw_segs = []

    if not raw_segs:
        raw_segs = _extract_motion_segments_python(
            kfs, entity_id=track.entity_id, speed_threshold=speed_threshold
        )

    multi = len(raw_segs) > 1
    out: list[
        tuple[MotionNode, float, tuple[MotionAlternative, ...], tuple[TrajectoryKeyframe, ...]]
    ] = []
    for sidx, (mn, conf, alts) in enumerate(raw_segs):
        ev_id = f"{motion_id_prefix}_seg_{sidx}" if multi else motion_id_prefix
        final_mn = MotionNode(
            op=mn.op,
            id=ev_id,
            entity_id=mn.entity_id,
            secondary_entity_id=mn.secondary_entity_id,
            start_s=mn.start_s,
            duration_s=mn.duration_s,
            x0=mn.x0,
            y0=mn.y0,
            z0=mn.z0,
            vx=mn.vx,
            vy=mn.vy,
            vz=mn.vz,
            ax=mn.ax,
            ay=mn.ay,
            az=mn.az,
            rot0=mn.rot0,
            omega=mn.omega,
            amplitude=mn.amplitude,
            freq_hz=mn.freq_hz,
            phase_rad=mn.phase_rad,
            axis_x=mn.axis_x,
            axis_y=mn.axis_y,
            radius=mn.radius,
            keyframes=mn.keyframes,
            metadata=dict(mn.metadata),
        )
        out.append((final_mn, conf, alts, mn.keyframes or kfs))
    return out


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
        normalize_illumination: bool = False,
        compensate_camera_motion: bool = False,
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
                    clip.frames_png,
                    scene_id=resolved_scene,
                    use_native=use_native,
                    normalize_illumination=normalize_illumination,
                    compensate_camera_motion=compensate_camera_motion,
                )
            )
        if len(extracted_tracks) > 24:
            extracted_tracks = tuple(
                sorted(
                    extracted_tracks,
                    key=lambda t: (len(t.keyframes), t.bbox_wh[0] * t.bbox_wh[1]),
                    reverse=True,
                )[:24]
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

        eff_speed_thresh = 7.5 if (normalize_illumination or compensate_camera_motion) else 1.5
        for idx, trk in enumerate(extracted_tracks):
            kfs = _enrich_kinematics(trk.keyframes)
            enriched_tracks.append((trk, kfs))
            ent_id = trk.entity_id or f"ent_{resolved_scene}_mot_{idx}"
            base_ev_id = f"mot_{resolved_scene}_{idx}"
            segs = _segment_track_motion(
                MotionTrackInput(
                    track_id=trk.track_id,
                    entity_id=ent_id,
                    keyframes=kfs,
                    bbox_wh=trk.bbox_wh,
                    color_hex=trk.color_hex,
                    shape_kind=trk.shape_kind,
                ),
                motion_id_prefix=base_ev_id,
                use_native=use_native,
                speed_threshold=eff_speed_thresh,
            )
            trk_ref = MotionEvidenceBlobStore.make_track_ref(base_ref, trk.track_id)
            last_kf = kfs[-1] if kfs else TrajectoryKeyframe(t_s=0.0, x=0.0, y=0.0)
            bw, bh = trk.bbox_wh

            if commit_mode == "governed":
                first_hyp_id = f"hyp_{segs[0][0].id}"
                first_mprov = MotionProvenance(
                    source_id=obs_id,
                    source_hash=clip_hash,
                    extractor_id=(
                        "hbllm_perception_rs.motion" if use_native else "hbllm.motion.de_renderer"
                    ),
                    extractor_version="2.0.0",
                    track_id=trk.track_id,
                    coordinate_frame_id=clip.frame_id,
                    confidence=segs[0][1],
                    derived_from=(obs_id,),
                    observed_at=clip.timestamp_s,
                    schema_version=2,
                )
                ent_node = PhysicalEntityNode(
                    id=ent_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    entity_lifecycle=EntityLifecycle.TRACKED,
                    entity_type=f"moving_{trk.shape_kind}",
                    name=ent_id,
                    properties={
                        "scene_id": resolved_scene,
                        "coordinate_frame_id": clip.frame_id,
                        "bbox": [last_kf.x - bw * 0.5, last_kf.y - bh * 0.5, bw, bh],
                        "world_pose": [last_kf.x, last_kf.y, last_kf.rot, 1.0, 1.0],
                        "velocity": [last_kf.vx, last_kf.vy, last_kf.vz],
                        "color": trk.color_hex,
                        "kind": trk.shape_kind,
                        "track_id": trk.track_id,
                        "evidence_ref": trk_ref,
                        "motion_provenance": first_mprov.to_dict(),
                        "hypothesis_id": first_hyp_id,
                    },
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent_node))
                entity_ids.append(ent_id)

            prev_seg_ev_id: str | None = None
            for mnode, conf, alts, _ in segs:
                unary_count += 1
                ev_id = mnode.id
                hyp_id = f"hyp_{ev_id}"
                mprov = MotionProvenance(
                    source_id=obs_id,
                    source_hash=clip_hash,
                    extractor_id=(
                        "hbllm_perception_rs.motion" if use_native else "hbllm.motion.de_renderer"
                    ),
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
                        NodeLifecycle.VALIDATED
                        if commit_mode == "governed"
                        else NodeLifecycle.OBSERVED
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
                    if prev_seg_ev_id is not None:
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge=HCIREdge(
                                    id=f"e_mbef_{uuid.uuid4().hex[:10]}",
                                    edge_type=HCIREdgeType.BEFORE,
                                    sources=[prev_seg_ev_id],
                                    targets=[ev_id],
                                    provenance=prov,
                                ),
                            )
                        )
                    prev_seg_ev_id = ev_id
                    event_ids.append(ev_id)

        # Dyadic pairwise motion interactions (APPROACH / RECEDE / FOLLOW / COLLIDE)
        dyadic_indices = (
            set(
                sorted(
                    range(len(enriched_tracks)),
                    key=lambda idx: (
                        len(enriched_tracks[idx][1]),
                        enriched_tracks[idx][0].bbox_wh[0] * enriched_tracks[idx][0].bbox_wh[1],
                    ),
                    reverse=True,
                )[:12]
            )
            if len(enriched_tracks) > 12
            else set(range(len(enriched_tracks)))
        )
        for i in range(len(enriched_tracks)):
            if i not in dyadic_indices:
                continue
            ta, kfs_a = enriched_tracks[i]
            if not kfs_a:
                continue
            ent_a = ta.entity_id or f"ent_{resolved_scene}_mot_{i}"
            for j in range(i + 1, len(enriched_tracks)):
                if j not in dyadic_indices:
                    continue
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
