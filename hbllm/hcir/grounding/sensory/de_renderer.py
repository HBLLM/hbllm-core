"""Universal Sensory Inputs -> Symbolic Sensory Graph de-renderer.

Converts multi-channel 1D time-series, 2D spatial fields (tactile, thermal,
depth, chemical), 3D point clouds (LiDAR), and discrete switch/state events
into HCIR ``ObservationNode``s, ``WorldVariableNode``s, ``EventNode``s
(``SensoryNode`` ASTs), and typed temporal/state edges (``IDENTIFIES``,
``BEFORE``, ``OVERLAPPING``, ``CHANGES_STATE_OF``) via ``TransactionOperation``s.
"""

from __future__ import annotations

import hashlib
import json
import math
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    SensoryAlternative,
    SensoryChannelSpec,
    SensoryNode,
    SensoryOp,
    SensoryPacket,
    SensoryPrimitiveHypothesis,
    SensoryProvenance,
)
from hbllm.hcir.grounding.sensory.evidence_store import SensoryEvidenceBlobStore
from hbllm.hcir.nodes import (
    EventNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
    ObservationNode,
    WorldVariableNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class RawSignalPrimitive:
    kind: str
    channel: str
    start_s: float
    duration_s: float
    v0: float
    v1: float
    mean: float
    std_dev: float
    amplitude: float
    freq_hz: float
    slope: float
    confidence: float


@dataclass(frozen=True)
class RawFieldPrimitive:
    kind: str
    cx: float
    cy: float
    w: float
    h: float
    area: int
    peak_value: float
    mean_value: float
    gx: float
    gy: float
    baseline: float
    confidence: float


@dataclass(frozen=True)
class RawPointCluster:
    cx: float
    cy: float
    cz: float
    sx: float
    sy: float
    sz: float
    count: int
    confidence: float


@dataclass(frozen=True)
class SensoryDeRenderResult:
    """Pure result returned by ``SensoryToSymbolicDeRenderer.de_render``."""

    observation_node_id: str
    variable_ids: list[str]
    event_ids: list[str]
    operations: list[TransactionOperation]
    signal_primitives_count: int
    field_primitives_count: int
    cluster_count: int
    discrete_count: int
    hypothesis_ids: list[str] = field(default_factory=list)
    hypotheses: tuple[SensoryPrimitiveHypothesis, ...] = ()
    evidence_ref: str = ""


def _build_sensory_alternatives(
    snode: SensoryNode, primary_kind: str, primary_conf: float
) -> tuple[SensoryAlternative, ...]:
    alt_conf = round(max(0.15, min(0.75, 1.0 - primary_conf * 0.5)), 4)
    if primary_kind == SensoryOp.RAMP.value:
        alt_node = SensoryNode(
            op=SensoryOp.CONSTANT,
            id=f"{snode.id}_alt",
            channel_id=snode.channel_id,
            modality=snode.modality,
            start_s=snode.start_s,
            duration_s=snode.duration_s,
            mean=snode.mean,
            unit=snode.unit,
        )
        return (
            SensoryAlternative(kind=SensoryOp.CONSTANT.value, confidence=alt_conf, node=alt_node),
        )
    if primary_kind == SensoryOp.OSCILLATION.value:
        alt_node = SensoryNode(
            op=SensoryOp.NOISY_BAND,
            id=f"{snode.id}_alt",
            channel_id=snode.channel_id,
            modality=snode.modality,
            start_s=snode.start_s,
            duration_s=snode.duration_s,
            mean=snode.mean,
            std_dev=snode.std_dev,
            unit=snode.unit,
        )
        return (
            SensoryAlternative(kind=SensoryOp.NOISY_BAND.value, confidence=alt_conf, node=alt_node),
        )
    if primary_kind in (SensoryOp.CONSTANT.value, SensoryOp.STEP.value, SensoryOp.SPIKE.value):
        alt_op = SensoryOp.RAMP if primary_kind == SensoryOp.STEP.value else SensoryOp.CONSTANT
        alt_node = SensoryNode(
            op=alt_op,
            id=f"{snode.id}_alt",
            channel_id=snode.channel_id,
            modality=snode.modality,
            start_s=snode.start_s,
            duration_s=snode.duration_s,
            v0=snode.v0,
            v1=snode.v1,
            mean=snode.mean,
            unit=snode.unit,
        )
        return (SensoryAlternative(kind=alt_op.value, confidence=alt_conf, node=alt_node),)
    if primary_kind == SensoryOp.CONTACT_PATCH.value:
        alt_node = SensoryNode(
            op=SensoryOp.GRADIENT,
            id=f"{snode.id}_alt",
            channel_id=snode.channel_id,
            modality=snode.modality,
            cx=snode.cx,
            cy=snode.cy,
            w=snode.w,
            h=snode.h,
            mean=snode.mean,
            unit=snode.unit,
        )
        return (
            SensoryAlternative(kind=SensoryOp.GRADIENT.value, confidence=alt_conf, node=alt_node),
        )
    return ()


def _ols_line_py(vals: np.ndarray, dt: float) -> tuple[float, float, float, float]:
    n = int(vals.size)
    if n < 2:
        v = float(vals[0]) if n == 1 else 0.0
        return v, 0.0, 0.0, 0.0
    t = np.arange(n, dtype=np.float64) * dt
    mt = float(np.mean(t))
    my = float(np.mean(vals))
    tc = t - mt
    den = float(np.dot(tc, tc))
    slope = float(np.dot(tc, vals - my) / den) if den > 1e-9 else 0.0
    intercept = my - slope * mt
    pred = intercept + slope * t
    ss_res = float(np.sum((vals - pred) ** 2))
    ss_tot = float(np.sum((vals - my) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-9 else 0.0
    res_std = math.sqrt(ss_res / float(n))
    return intercept, slope, r2, res_std


def _detect_oscillation_py(
    vals: np.ndarray, sample_rate_hz: float
) -> tuple[float, float, float] | None:
    n = int(vals.size)
    if n < 8:
        return None
    dt = 1.0 / sample_rate_hz
    intercept, slope, _, _ = _ols_line_py(vals, dt)
    t = np.arange(n, dtype=np.float64) * dt
    det = vals - (intercept + slope * t)
    std_dev = float(np.std(det))
    if std_dev <= 1e-4 or float(np.dot(det, det)) <= 1e-8:
        return None
    lag_min = 2
    lag_max = max(lag_min, n // 2)
    if lag_max <= lag_min:
        return None
    acf = np.zeros(lag_max + 1, dtype=np.float64)
    for lag in range(lag_min, lag_max + 1):
        a = det[: n - lag]
        b = det[lag:]
        denom = math.sqrt(float(np.dot(a, a) * np.dot(b, b)))
        acf[lag] = float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0
    best_acf = float(np.max(acf[lag_min : lag_max + 1]))
    if best_acf < 0.55:
        return None
    thresh = best_acf * 0.85
    chosen = int(lag_min + int(np.argmax(acf[lag_min : lag_max + 1])))
    for lag in range(lag_min + 1, lag_max):
        if acf[lag] >= thresh and acf[lag] >= acf[lag - 1] and acf[lag] >= acf[lag + 1]:
            chosen = lag
            break
    if float(n) / float(chosen) < 1.5:
        return None
    return sample_rate_hz / float(chosen), std_dev * math.sqrt(2.0), max(0.55, min(0.99, best_acf))


def _extract_signal_primitives_python(
    samples: list[float],
    sample_rate_hz: float,
    channel: str,
    spike_sigma: float = 4.0,
    min_segment_samples: int = 8,
    max_events: int = 64,
) -> list[RawSignalPrimitive]:
    if sample_rate_hz <= 0.0 or not samples or spike_sigma <= 0.0 or min_segment_samples < 2:
        raise ValueError("Invalid 1D signal extraction arguments")
    arr = np.asarray(samples, dtype=np.float64)
    n = int(arr.size)
    dt = 1.0 / sample_rate_hz
    global_range = max(1e-3, float(np.max(arr) - np.min(arr)))
    global_med = float(np.median(arr))
    global_scale = max(1.0, global_range, abs(global_med))

    half_win = max(6, min_segment_samples * 2)
    max_spike_len = max(2, min(5, min_segment_samples))
    local_meds = np.zeros(n, dtype=np.float64)
    local_devs = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half_win)
        hi = min(n, i + half_win + 1)
        med = float(np.median(arr[lo:hi]))
        local_meds[i] = med
        local_devs[i] = abs(float(arr[i]) - med)
    global_mad = max(1e-3, float(np.median(local_devs)) * 1.4826)

    is_spike = [False] * n
    spike_prims: list[RawSignalPrimitive] = []
    idx = 0
    while idx < n:
        lo = max(0, idx - half_win)
        hi = min(n, idx + half_win + 1)
        local_mad = max(global_mad, float(np.median(local_devs[lo:hi])) * 1.4826)
        thresh = max(spike_sigma * local_mad, 0.15 * global_range)
        if local_devs[idx] > thresh:
            end = idx
            while (
                end + 1 < n
                and local_devs[end + 1] > thresh * 0.6
                and (end + 1 - idx) < max_spike_len + 2
            ):
                end += 1
            spike_len = end - idx + 1
            pre_lo = max(0, idx - half_win // 2)
            post_hi = min(n, end + 1 + half_win // 2)
            if idx > 0 and end + 1 < n:
                pre_med = float(np.median(arr[pre_lo:idx]))
                post_med = float(np.median(arr[end + 1 : post_hi]))
                returns = abs(post_med - pre_med) < thresh * 0.6
                base = 0.5 * (pre_med + post_med)
            else:
                returns = spike_len <= max_spike_len
                base = float(local_meds[idx])
            if spike_len <= max_spike_len and returns:
                seg = arr[idx : end + 1]
                peak_val = float(seg[int(np.argmax(np.abs(seg - base)))])
                for j in range(idx, end + 1):
                    is_spike[j] = True
                spike_prims.append(
                    RawSignalPrimitive(
                        kind="spike",
                        channel=channel,
                        start_s=float(idx) * dt,
                        duration_s=float(spike_len) * dt,
                        v0=base,
                        v1=peak_val,
                        mean=base,
                        std_dev=abs(peak_val - base),
                        amplitude=peak_val - base,
                        freq_hz=0.0,
                        slope=0.0,
                        confidence=0.92,
                    )
                )
                idx = end + 1
                continue
        idx += 1

    base_spans: list[tuple[int, int]] = []
    cur_s: int | None = None
    for i, sp in enumerate(is_spike):
        if not sp and cur_s is None:
            cur_s = i
        elif sp and cur_s is not None:
            base_spans.append((cur_s, i - 1))
            cur_s = None
    if cur_s is not None:
        base_spans.append((cur_s, n - 1))

    win = max(8, min_segment_samples)
    step_prims: list[RawSignalPrimitive] = []
    split_points: list[tuple[int, bool, float, float]] = []

    for s, e in base_spans:
        length = e - s + 1
        if length < win * 2:
            continue
        step_scores = [0.0] * length
        regime_scores = [0.0] * length
        left_means = [0.0] * length
        right_means = [0.0] * length
        for k in range(win, length - win + 1):
            left = arr[s + k - win : s + k]
            right = arr[s + k : s + k + win]
            both = arr[s + k - win : s + k + win]
            lm, ls = float(np.mean(left)), float(np.std(left))
            rm, rs = float(np.mean(right)), float(np.std(right))
            left_means[k] = lm
            right_means[k] = rm
            jump = abs(rm - lm)
            pooled = max(1e-3, 0.5 * (ls + rs))
            if (
                jump >= max(3.5 * pooled, 0.12 * global_range)
                and ls <= 0.35 * jump
                and rs <= 0.35 * jump
            ):
                step_scores[k] = jump / pooled
            _, _, _, l_lin_std = _ols_line_py(left, dt)
            _, _, _, r_lin_std = _ols_line_py(right, dt)
            _, _, _, b_lin_std = _ols_line_py(both, dt)
            sse_2lin = (l_lin_std**2 + r_lin_std**2) * float(win)
            sse_1lin = (b_lin_std**2) * float(win * 2)
            std_ratio = max(ls, rs) / max(min(ls, rs), 0.05 * global_range)
            if (sse_1lin > (0.04 * global_range) ** 2 and sse_2lin < 0.25 * sse_1lin) or (
                std_ratio >= 3.0 and max(ls, rs) >= 0.04 * global_range
            ):
                regime_scores[k] = max(sse_1lin / max(sse_2lin, 1e-6), std_ratio)

        candidates: list[tuple[float, int, bool]] = []
        for k in range(win, length - win + 1):
            if step_scores[k] > 0.0:
                candidates.append((step_scores[k] + 1000.0, k, True))
            elif regime_scores[k] > 0.0:
                candidates.append((regime_scores[k], k, False))
        candidates.sort(key=lambda item: -item[0])
        chosen_k: list[int] = []
        for _, k, is_step in candidates:
            if (
                all(abs(prev - k) >= min_segment_samples for prev in chosen_k)
                and k >= min_segment_samples
                and length - k >= min_segment_samples
            ):
                chosen_k.append(k)
                split_points.append((s + k, is_step, left_means[k], right_means[k]))

    final_spans: list[tuple[int, int]] = []
    for s, e in base_spans:
        span_splits = sorted({ak for ak, _, _, _ in split_points if s < ak <= e})
        cur = s
        for sp in span_splits:
            if sp > cur:
                final_spans.append((cur, sp - 1))
                cur = sp
        if cur <= e:
            final_spans.append((cur, e))

    for abs_k, is_step, lm, rm in split_points:
        if is_step:
            step_prims.append(
                RawSignalPrimitive(
                    kind="step",
                    channel=channel,
                    start_s=float(abs_k) * dt,
                    duration_s=dt,
                    v0=lm,
                    v1=rm,
                    mean=0.5 * (lm + rm),
                    std_dev=abs(rm - lm),
                    amplitude=rm - lm,
                    freq_hz=0.0,
                    slope=0.0,
                    confidence=0.92,
                )
            )

    all_prims: list[RawSignalPrimitive] = []
    for s, e in final_spans:
        seg = arr[s : e + 1]
        start_s = float(s) * dt
        dur_s = float(seg.size) * dt
        mean_v, std_v = float(np.mean(seg)), float(np.std(seg))
        intercept, slope, r2, res_std = _ols_line_py(seg, dt)
        v1_fit = intercept + slope * float(max(0, seg.size - 1)) * dt
        osc = _detect_oscillation_py(seg, sample_rate_hz)
        if osc is not None:
            all_prims.append(
                RawSignalPrimitive(
                    kind="oscillation",
                    channel=channel,
                    start_s=start_s,
                    duration_s=dur_s,
                    v0=mean_v,
                    v1=mean_v,
                    mean=mean_v,
                    std_dev=std_v,
                    amplitude=osc[1],
                    freq_hz=osc[0],
                    slope=0.0,
                    confidence=osc[2],
                )
            )
        elif seg.size >= 4 and r2 >= 0.85 and abs(v1_fit - intercept) >= max(1e-3, 3.0 * res_std):
            delta = abs(v1_fit - intercept)
            all_prims.append(
                RawSignalPrimitive(
                    kind="ramp",
                    channel=channel,
                    start_s=start_s,
                    duration_s=dur_s,
                    v0=intercept,
                    v1=v1_fit,
                    mean=mean_v,
                    std_dev=std_v,
                    amplitude=0.5 * delta,
                    freq_hz=0.0,
                    slope=slope,
                    confidence=max(0.6, min(0.99, r2)),
                )
            )
        elif std_v <= max(1e-3, 0.04 * global_scale):
            all_prims.append(
                RawSignalPrimitive(
                    kind="constant",
                    channel=channel,
                    start_s=start_s,
                    duration_s=dur_s,
                    v0=mean_v,
                    v1=mean_v,
                    mean=mean_v,
                    std_dev=std_v,
                    amplitude=0.0,
                    freq_hz=0.0,
                    slope=0.0,
                    confidence=0.95,
                )
            )
        else:
            all_prims.append(
                RawSignalPrimitive(
                    kind="noisy_band",
                    channel=channel,
                    start_s=start_s,
                    duration_s=dur_s,
                    v0=float(seg[0]),
                    v1=float(seg[-1]),
                    mean=mean_v,
                    std_dev=std_v,
                    amplitude=std_v * 1.732,
                    freq_hz=0.0,
                    slope=0.0,
                    confidence=0.80,
                )
            )

    all_prims.extend(step_prims)
    all_prims.extend(spike_prims)
    all_prims.sort(key=lambda p: (p.start_s, p.kind))
    return all_prims[:max_events]


def _extract_field_primitives_python(
    values: list[float],
    width: int,
    height: int,
    threshold_sigma: float = 2.0,
    min_cells: int = 4,
    max_patches: int = 32,
) -> list[RawFieldPrimitive]:
    arr = np.asarray(values, dtype=np.float64).reshape((height, width))
    xs, ys = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    design = np.column_stack([np.ones(arr.size), xs.ravel(), ys.ravel()])
    coeffs, _, _, _ = np.linalg.lstsq(design, arr.ravel(), rcond=None)
    b1, gx1, gy1 = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
    pred1 = (b1 + gx1 * xs + gy1 * ys).reshape((height, width))
    res1 = np.abs(arr - pred1)
    mad1 = max(1e-3, float(np.median(res1)) * 1.4826)
    inlier_mask = (res1 <= 2.5 * mad1).ravel()
    if int(np.sum(inlier_mask)) >= max(4, arr.size // 3):
        c2, _, _, _ = np.linalg.lstsq(design[inlier_mask], arr.ravel()[inlier_mask], rcond=None)
        b, gx, gy = float(c2[0]), float(c2[1]), float(c2[2])
    else:
        b, gx, gy = b1, gx1, gy1
        inlier_mask = np.ones(arr.size, dtype=bool)
    pred = (b + gx * xs + gy * ys).reshape((height, width))
    arr_in = arr.ravel()[inlier_mask]
    pred_in = pred.ravel()[inlier_mask]
    ss_res = float(np.sum((arr_in - pred_in) ** 2))
    ss_tot = float(np.sum((arr_in - float(np.mean(arr_in))) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-9 else 0.0

    out: list[RawFieldPrimitive] = []
    if math.hypot(gx, gy) > 1e-3 and r2 >= 0.55:
        out.append(
            RawFieldPrimitive(
                kind="gradient",
                cx=width * 0.5,
                cy=height * 0.5,
                w=float(width),
                h=float(height),
                area=width * height,
                peak_value=float(np.max(arr)),
                mean_value=float(np.mean(arr)),
                gx=gx,
                gy=gy,
                baseline=b,
                confidence=max(0.55, min(0.99, r2)),
            )
        )
        base = pred
    else:
        base = np.full((height, width), float(np.median(arr)), dtype=np.float64)

    res = arr - base
    mad = float(np.median(np.abs(res))) * 1.4826
    spread = max(1e-4, mad, float(np.std(res)) * 0.5)
    thresh = max(1e-3, threshold_sigma * spread)

    visited = np.zeros((height, width), dtype=bool)
    patches: list[tuple[float, RawFieldPrimitive]] = []
    for sy in range(height):
        for sx in range(width):
            if visited[sy, sx] or abs(res[sy, sx]) <= thresh:
                continue
            sign_pos = res[sy, sx] > 0.0
            visited[sy, sx] = True
            q: deque[tuple[int, int]] = deque([(sx, sy)])
            cells: list[tuple[int, int]] = []
            while q:
                px, py = q.popleft()
                cells.append((px, py))
                for nx, ny in ((px - 1, py), (px + 1, py), (px, py - 1), (px, py + 1)):
                    if (
                        0 <= nx < width
                        and 0 <= ny < height
                        and not visited[ny, nx]
                        and abs(res[ny, nx]) > thresh
                        and (res[ny, nx] > 0.0) == sign_pos
                    ):
                        visited[ny, nx] = True
                        q.append((nx, ny))
            if len(cells) < min_cells:
                continue
            cxs = [c[0] for c in cells]
            cys = [c[1] for c in cells]
            ws = [abs(float(res[c[1], c[0]])) for c in cells]
            sum_w = sum(ws)
            cx = sum((c[0] + 0.5) * w for c, w in zip(cells, ws)) / sum_w
            cy = sum((c[1] + 0.5) * w for c, w in zip(cells, ws)) / sum_w
            peak_cell = max(cells, key=lambda c: abs(float(res[c[1], c[0]])))
            max_diff = abs(float(res[peak_cell[1], peak_cell[0]]))
            patches.append(
                (
                    max_diff * len(cells),
                    RawFieldPrimitive(
                        kind="contact_patch",
                        cx=cx,
                        cy=cy,
                        w=float(max(cxs) - min(cxs) + 1),
                        h=float(max(cys) - min(cys) + 1),
                        area=len(cells),
                        peak_value=float(arr[peak_cell[1], peak_cell[0]]),
                        mean_value=float(np.mean([arr[c[1], c[0]] for c in cells])),
                        gx=0.0,
                        gy=0.0,
                        baseline=float(np.mean([base[c[1], c[0]] for c in cells])),
                        confidence=min(0.99, 0.75 + 0.25 * (max_diff / (max_diff + spread))),
                    ),
                )
            )
    patches.sort(key=lambda item: -item[0])
    out.extend(p for _, p in patches[:max_patches])
    return out


def _extract_point_clusters_python(
    points: list[tuple[float, float, float]],
    eps: float = 0.5,
    min_points: int = 3,
    max_clusters: int = 32,
) -> list[RawPointCluster]:
    if not points:
        return []
    n = len(points)
    eps2 = eps * eps
    visited = [False] * n
    clusters: list[RawPointCluster] = []
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        q: deque[int] = deque([i])
        members: list[int] = []
        while q:
            cur = q.popleft()
            members.append(cur)
            p = points[cur]
            for j, cand in enumerate(points):
                if visited[j]:
                    continue
                d2 = (cand[0] - p[0]) ** 2 + (cand[1] - p[1]) ** 2 + (cand[2] - p[2]) ** 2
                if d2 <= eps2:
                    visited[j] = True
                    q.append(j)
        if len(members) < min_points:
            continue
        xs = [points[m][0] for m in members]
        ys = [points[m][1] for m in members]
        zs = [points[m][2] for m in members]
        c = float(len(members))
        clusters.append(
            RawPointCluster(
                cx=sum(xs) / c,
                cy=sum(ys) / c,
                cz=sum(zs) / c,
                sx=max(0.01, max(xs) - min(xs)),
                sy=max(0.01, max(ys) - min(ys)),
                sz=max(0.01, max(zs) - min(zs)),
                count=len(members),
                confidence=min(0.99, 0.7 + 0.3 * min(1.0, c / (min_points + 4.0))),
            )
        )
    clusters.sort(key=lambda cl: -cl.count)
    return clusters[:max_clusters]


def _extract_signals(
    samples: list[float],
    sample_rate_hz: float,
    channel: str,
    *,
    use_native: bool,
) -> list[RawSignalPrimitive]:
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            res = hbllm_perception_rs.extract_sensory_signals(
                samples, sample_rate_hz=sample_rate_hz, channel=channel
            )
            return [
                RawSignalPrimitive(
                    kind=str(p.kind),
                    channel=str(p.channel),
                    start_s=float(p.start_s),
                    duration_s=float(p.duration_s),
                    v0=float(p.v0),
                    v1=float(p.v1),
                    mean=float(p.mean),
                    std_dev=float(p.std_dev),
                    amplitude=float(p.amplitude),
                    freq_hz=float(p.freq_hz),
                    slope=float(p.slope),
                    confidence=float(p.confidence),
                )
                for p in res
            ]
        except ImportError:
            pass
    return _extract_signal_primitives_python(samples, sample_rate_hz, channel)


def _extract_field(
    flat_values: list[float], width: int, height: int, *, use_native: bool
) -> list[RawFieldPrimitive]:
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            res = hbllm_perception_rs.extract_sensory_field(flat_values, width, height)
            return [
                RawFieldPrimitive(
                    kind=str(p.kind),
                    cx=float(p.cx),
                    cy=float(p.cy),
                    w=float(p.w),
                    h=float(p.h),
                    area=int(p.area),
                    peak_value=float(p.peak_value),
                    mean_value=float(p.mean_value),
                    gx=float(p.gx),
                    gy=float(p.gy),
                    baseline=float(p.baseline),
                    confidence=float(p.confidence),
                )
                for p in res
            ]
        except ImportError:
            pass
    return _extract_field_primitives_python(flat_values, width, height)


def _extract_clusters(
    points: list[tuple[float, float, float]], *, use_native: bool
) -> list[RawPointCluster]:
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            res = hbllm_perception_rs.extract_point_clusters(points)
            return [
                RawPointCluster(
                    cx=float(p.cx),
                    cy=float(p.cy),
                    cz=float(p.cz),
                    sx=float(p.sx),
                    sy=float(p.sy),
                    sz=float(p.sz),
                    count=int(p.count),
                    confidence=float(p.confidence),
                )
                for p in res
            ]
        except ImportError:
            pass
    return _extract_point_clusters_python(points)


def _sanitize_signal_samples(samples: Sequence[float]) -> list[float]:
    """Replace NaN/Inf dropout samples via linear interpolation across nearest finite neighbors."""
    raw = [float(x) for x in samples]
    if all(math.isfinite(x) for x in raw):
        return raw
    finite_idx = [i for i, x in enumerate(raw) if math.isfinite(x)]
    if not finite_idx:
        return [0.0 for _ in raw]
    finite_vals = [raw[i] for i in finite_idx]
    interp = np.interp(np.arange(len(raw), dtype=np.float64), finite_idx, finite_vals)
    return [float(v) for v in interp]


class SensoryToSymbolicDeRenderer:
    """De-renders multi-channel 1D/2D/3D/discrete sensor packets into HCIR operations."""

    SUPPORTED_SENSORY_MODES: tuple[str, ...] = (
        "signals_1d",
        "fields_2d",
        "point_clouds_3d",
        "discrete_events",
    )
    ADVERTISED_BOUNDARY: str = "bounded_signal_primitives"

    def de_render(
        self,
        packet: SensoryPacket | dict[str, Any],
        *,
        tenant_id: str,
        scene_id: str = "default",
        commit_mode: str = "governed",
        evidence_store: SensoryEvidenceBlobStore | None = None,
        use_native: bool = True,
        max_channels: int = 64,
        max_samples_per_channel: int = 65_536,
    ) -> SensoryDeRenderResult:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        if commit_mode not in ("governed", "hypothesis_only"):
            raise ValueError(f"Unsupported commit_mode {commit_mode!r}")
        if max_channels < 1 or max_samples_per_channel < 1:
            raise ValueError("max_channels and max_samples_per_channel must be >= 1")

        pkt = packet if isinstance(packet, SensoryPacket) else SensoryPacket.from_dict(packet)
        total_channels = len(pkt.signals_1d) + len(pkt.fields_2d) + len(pkt.point_clouds)
        if total_channels > max_channels:
            raise ValueError(
                f"SensoryPacket exceeds max_channels ({total_channels} > {max_channels})"
            )
        for ch_id, raw_samples in pkt.signals_1d.items():
            if len(raw_samples) > max_samples_per_channel:
                raise ValueError(
                    f"1D channel {ch_id!r} exceeds max_samples_per_channel "
                    f"({len(raw_samples)} > {max_samples_per_channel})"
                )
        for ch_id, mat in pkt.fields_2d.items():
            cell_count = sum(len(row) for row in mat)
            if cell_count > max_samples_per_channel:
                raise ValueError(
                    f"2D channel {ch_id!r} exceeds max_samples_per_channel "
                    f"({cell_count} > {max_samples_per_channel})"
                )
        for ch_id, pts in pkt.point_clouds.items():
            if len(pts) > max_samples_per_channel:
                raise ValueError(
                    f"3D channel {ch_id!r} exceeds max_samples_per_channel "
                    f"({len(pts)} > {max_samples_per_channel})"
                )
        if len(pkt.discrete_events) > max_samples_per_channel:
            raise ValueError(
                f"discrete_events exceeds max_samples_per_channel "
                f"({len(pkt.discrete_events)} > {max_samples_per_channel})"
            )
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="symbolic_sensory_de_renderer",
            source_node="symbolic_sensory_de_renderer",
        )
        pkt_hash = hashlib.sha256(
            json.dumps(pkt.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        obs_id = f"sen_obs_{scene_id}_{pkt_hash[:12]}"
        base_ref = (
            evidence_store.put_packet(tenant_id, pkt)
            if evidence_store is not None
            else f"sensory_hash://{pkt_hash[:24]}"
        )
        extractor_id = "hbllm_perception_rs.sensory" if use_native else "hbllm.sensory.de_renderer"
        extractor_ver = "2.0.0"

        obs_node = ObservationNode(
            id=obs_id,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.OBSERVED,
            modality="sensory",
            description=f"Universal sensory packet for {scene_id}",
            raw_payload={
                "scene_id": scene_id,
                "evidence_ref": base_ref,
                "channels_1d": sorted(pkt.signals_1d.keys()),
                "channels_2d": sorted(pkt.fields_2d.keys()),
                "channels_3d": sorted(pkt.point_clouds.keys()),
                "discrete_count": len(pkt.discrete_events),
                "schema_version": 2,
            },
            properties={
                "scene_id": scene_id,
                "evidence_ref": base_ref,
                "schema_version": 2,
            },
            temporal_span={"start_time": pkt.timestamp_s, "end_time": pkt.timestamp_s},
            sensor_source="symbolic_sensory_de_renderer",
        )

        ops: list[TransactionOperation] = [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=obs_node)
        ]
        variable_ids: list[str] = []
        event_ids: list[str] = []
        hypothesis_ids: list[str] = []
        hypotheses: list[SensoryPrimitiveHypothesis] = []
        created_var_ids: set[str] = set()
        sig_count = 0
        fld_count = 0
        clu_count = 0
        disc_count = 0

        def _spec_for(ch_id: str, default_mod: ModalitySource) -> SensoryChannelSpec:
            return pkt.channels.get(
                ch_id, SensoryChannelSpec(channel_id=ch_id, modality=default_mod)
            )

        def _upsert_var(ch_id: str, spec: SensoryChannelSpec, latest_val: Any) -> str:
            var_id = f"var_{scene_id}_{ch_id}"
            if commit_mode == "governed" and var_id not in created_var_ids:
                var_node = WorldVariableNode(
                    id=var_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    variable_name=ch_id,
                    value=latest_val,
                    unit=spec.unit,
                    min_value=spec.min_value,
                    max_value=spec.max_value,
                    properties={
                        "scene_id": scene_id,
                        "modality": spec.modality.value,
                        "evidence_ref": SensoryEvidenceBlobStore.make_channel_ref(base_ref, ch_id),
                    },
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=var_node))
                created_var_ids.add(var_id)
                variable_ids.append(var_id)
            return var_id

        def _emit_stage2_and_optional_stage3(
            *,
            hyp_id: str,
            ev_id: str,
            var_id: str,
            ch_id: str,
            spec: SensoryChannelSpec,
            latest_val: Any,
            primary_kind: str,
            snode: SensoryNode,
            event_kind: str,
            event_timestamp: float,
            confidence: float,
            event_data: dict[str, Any],
            ch_events: list[dict[str, Any]] | None = None,
            start_s: float = 0.0,
            end_s: float = 0.0,
        ) -> None:
            ch_ref = SensoryEvidenceBlobStore.make_channel_ref(base_ref, ch_id)
            sprov = SensoryProvenance(
                source_id=obs_id,
                source_hash=pkt_hash,
                extractor_id=extractor_id,
                extractor_version=extractor_ver,
                channel_id=ch_id,
                modality=spec.modality.value,
                confidence=confidence,
                derived_from=(obs_id,),
                observed_at=pkt.timestamp_s,
                schema_version=2,
            )
            alts = _build_sensory_alternatives(snode, primary_kind, confidence)
            prim_hyp = SensoryPrimitiveHypothesis(
                primitive_id=hyp_id,
                channel_id=ch_id,
                modality=spec.modality.value,
                primary_kind=primary_kind,
                geometry=snode,
                confidence=confidence,
                source_evidence_ref=ch_ref,
                alternatives=alts,
                provenance=sprov,
            )
            hypotheses.append(prim_hyp)
            hypothesis_ids.append(hyp_id)

            full_ev_data = {
                **event_data,
                "evidence_ref": ch_ref,
                "sensory_provenance": sprov.to_dict(),
                "hypothesis_id": hyp_id,
            }
            var_meta = {
                "var_id": var_id,
                "channel_id": ch_id,
                "modality": spec.modality.value,
                "unit": spec.unit,
                "min_value": spec.min_value,
                "max_value": spec.max_value,
                "latest_value": latest_val,
            }
            hyp_node = HypothesisNode(
                id=hyp_id,
                scope=scope,
                provenance=prov,
                lifecycle=(
                    NodeLifecycle.VALIDATED if commit_mode == "governed" else NodeLifecycle.OBSERVED
                ),
                claim=f"Channel {ch_id} exhibits {primary_kind} (conf={confidence:.2f})",
                confidence=confidence,
                properties={
                    "scene_id": scene_id,
                    "role": "sensory_primitive_hypothesis",
                    "target_event_id": ev_id,
                    "event_kind": event_kind,
                    "event_timestamp": event_timestamp,
                    "event_data": full_ev_data,
                    "variable_spec": var_meta,
                    "primitive_hypothesis": prim_hyp.to_dict(),
                    "sensory_provenance": sprov.to_dict(),
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp_node))

            if commit_mode == "governed":
                ev_node = EventNode(
                    id=ev_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    event_kind=event_kind,
                    event_timestamp=event_timestamp,
                    confidence=confidence,
                    event_data=full_ev_data,
                    properties={
                        "scene_id": scene_id,
                        "evidence_ref": ch_ref,
                        "sensory_provenance": sprov.to_dict(),
                        "hypothesis_id": hyp_id,
                    },
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev_node))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_sid_{uuid.uuid4().hex[:10]}",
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
                            id=f"e_svar_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.CHANGES_STATE_OF,
                            sources=[ev_id],
                            targets=[var_id],
                            provenance=prov,
                        ),
                    )
                )
                event_ids.append(ev_id)
                if ch_events is not None:
                    ch_events.append({"id": ev_id, "start_s": start_s, "end_s": end_s})

        # 1. 1D signals
        for ch_id, raw_samples in pkt.signals_1d.items():
            if not raw_samples:
                continue
            samples = _sanitize_signal_samples(raw_samples)
            spec = _spec_for(ch_id, ModalitySource.ENVIRONMENTAL_SENSOR)
            sr = max(1.0, float(spec.sample_rate_hz))
            latest_v = float(samples[-1])
            var_id = _upsert_var(ch_id, spec, latest_v)
            prims = _extract_signals(samples, sr, ch_id, use_native=use_native)
            sig_count += len(prims)
            total_dur = float(len(samples)) / sr

            ch_events: list[dict[str, Any]] = []
            for idx, p in enumerate(prims):
                ev_id = f"sen_{scene_id}_{ch_id}_sig_{idx}"
                hyp_id = f"hyp_sen_{scene_id}_{ch_id}_sig_{idx}"
                snode = SensoryNode(
                    op=SensoryOp(p.kind),
                    id=f"sig_{ch_id}_{idx}",
                    channel_id=ch_id,
                    modality=spec.modality.value,
                    start_s=p.start_s,
                    duration_s=p.duration_s,
                    v0=p.v0,
                    v1=p.v1,
                    mean=p.mean,
                    std_dev=p.std_dev,
                    amplitude=p.amplitude,
                    freq_hz=p.freq_hz,
                    slope=p.slope,
                    unit=spec.unit,
                )
                _emit_stage2_and_optional_stage3(
                    hyp_id=hyp_id,
                    ev_id=ev_id,
                    var_id=var_id,
                    ch_id=ch_id,
                    spec=spec,
                    latest_val=latest_v,
                    primary_kind=p.kind,
                    snode=snode,
                    event_kind=f"sensory_{p.kind}",
                    event_timestamp=p.start_s,
                    confidence=p.confidence,
                    event_data={
                        "scene_id": scene_id,
                        "channel_id": ch_id,
                        "modality": spec.modality.value,
                        "sample_rate_hz": sr,
                        "total_duration_s": total_dur,
                        "sensory_form": snode.to_dict(),
                        "value": p.mean,
                    },
                    ch_events=ch_events,
                    start_s=p.start_s,
                    end_s=p.start_s + p.duration_s,
                )

            if commit_mode == "governed":
                for i in range(len(ch_events) - 1):
                    a, b = ch_events[i], ch_events[i + 1]
                    overlap = min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"])
                    if overlap > 0.0:
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge=HCIREdge(
                                    id=f"e_sov_{uuid.uuid4().hex[:10]}",
                                    edge_type=HCIREdgeType.OVERLAPPING,
                                    sources=[a["id"]],
                                    targets=[b["id"]],
                                    provenance=prov,
                                ),
                            )
                        )
                    else:
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge=HCIREdge(
                                    id=f"e_sbef_{uuid.uuid4().hex[:10]}",
                                    edge_type=HCIREdgeType.BEFORE,
                                    sources=[a["id"]],
                                    targets=[b["id"]],
                                    provenance=prov,
                                ),
                            )
                        )

        # 2. 2D fields (tactile, thermal, depth, chemical)
        for ch_id, mat in pkt.fields_2d.items():
            if not mat or not mat[0]:
                continue
            height = len(mat)
            width = len(mat[0])
            flat = [float(c) for row in mat for c in row]
            spec = _spec_for(ch_id, ModalitySource.TACTILE)
            latest_v = float(max(flat))
            var_id = _upsert_var(ch_id, spec, latest_v)
            f_prims = _extract_field(flat, width, height, use_native=use_native)
            fld_count += len(f_prims)

            for idx, fp in enumerate(f_prims):
                ev_id = f"sen_{scene_id}_{ch_id}_fld_{idx}"
                hyp_id = f"hyp_sen_{scene_id}_{ch_id}_fld_{idx}"
                snode = SensoryNode(
                    op=SensoryOp(fp.kind),
                    id=f"fld_{ch_id}_{idx}",
                    channel_id=ch_id,
                    modality=spec.modality.value,
                    cx=fp.cx,
                    cy=fp.cy,
                    w=fp.w,
                    h=fp.h,
                    area=fp.area,
                    peak_value=fp.peak_value,
                    mean=fp.mean_value,
                    gx=fp.gx,
                    gy=fp.gy,
                    baseline=fp.baseline,
                    unit=spec.unit,
                )
                _emit_stage2_and_optional_stage3(
                    hyp_id=hyp_id,
                    ev_id=ev_id,
                    var_id=var_id,
                    ch_id=ch_id,
                    spec=spec,
                    latest_val=latest_v,
                    primary_kind=fp.kind,
                    snode=snode,
                    event_kind=f"sensory_{fp.kind}",
                    event_timestamp=pkt.timestamp_s,
                    confidence=fp.confidence,
                    event_data={
                        "scene_id": scene_id,
                        "channel_id": ch_id,
                        "modality": spec.modality.value,
                        "width": width,
                        "height": height,
                        "sensory_form": snode.to_dict(),
                        "value": fp.peak_value,
                    },
                )

        # 3. 3D point clouds / LiDAR
        for ch_id, pts in pkt.point_clouds.items():
            if not pts:
                continue
            spec = _spec_for(ch_id, ModalitySource.LIDAR)
            latest_v = len(pts)
            var_id = _upsert_var(ch_id, spec, latest_v)
            clusters = _extract_clusters(pts, use_native=use_native)
            clu_count += len(clusters)

            for idx, cl in enumerate(clusters):
                ev_id = f"sen_{scene_id}_{ch_id}_clu_{idx}"
                hyp_id = f"hyp_sen_{scene_id}_{ch_id}_clu_{idx}"
                snode = SensoryNode(
                    op=SensoryOp.POINT_CLUSTER,
                    id=f"clu_{ch_id}_{idx}",
                    channel_id=ch_id,
                    modality=spec.modality.value,
                    cx=cl.cx,
                    cy=cl.cy,
                    cz=cl.cz,
                    sx=cl.sx,
                    sy=cl.sy,
                    sz=cl.sz,
                    count=cl.count,
                    unit=spec.unit,
                )
                _emit_stage2_and_optional_stage3(
                    hyp_id=hyp_id,
                    ev_id=ev_id,
                    var_id=var_id,
                    ch_id=ch_id,
                    spec=spec,
                    latest_val=latest_v,
                    primary_kind=SensoryOp.POINT_CLUSTER.value,
                    snode=snode,
                    event_kind="sensory_point_cluster",
                    event_timestamp=pkt.timestamp_s,
                    confidence=cl.confidence,
                    event_data={
                        "scene_id": scene_id,
                        "channel_id": ch_id,
                        "modality": spec.modality.value,
                        "sensory_form": snode.to_dict(),
                        "value": cl.count,
                    },
                )

        # 4. Discrete switch / threshold events
        for idx, disc in enumerate(pkt.discrete_events):
            d_item = (
                disc
                if isinstance(disc, DiscreteSensorReading)
                else DiscreteSensorReading.from_dict(disc)
            )
            spec = _spec_for(d_item.channel_id, d_item.modality)
            var_id = _upsert_var(d_item.channel_id, spec, d_item.state_value)
            disc_count += 1
            ev_id = f"sen_{scene_id}_{d_item.channel_id}_disc_{idx}"
            hyp_id = f"hyp_sen_{scene_id}_{d_item.channel_id}_disc_{idx}"
            snode = SensoryNode(
                op=SensoryOp.DISCRETE_STATE,
                id=f"disc_{d_item.channel_id}_{idx}",
                channel_id=d_item.channel_id,
                modality=d_item.modality.value,
                start_s=d_item.timestamp_s,
                state_value=d_item.state_value,
                prev_value=d_item.prev_value,
                unit=spec.unit,
            )
            _emit_stage2_and_optional_stage3(
                hyp_id=hyp_id,
                ev_id=ev_id,
                var_id=var_id,
                ch_id=d_item.channel_id,
                spec=spec,
                latest_val=d_item.state_value,
                primary_kind=SensoryOp.DISCRETE_STATE.value,
                snode=snode,
                event_kind="sensory_discrete_state",
                event_timestamp=d_item.timestamp_s,
                confidence=d_item.confidence,
                event_data={
                    "scene_id": scene_id,
                    "channel_id": d_item.channel_id,
                    "modality": d_item.modality.value,
                    "sensory_form": snode.to_dict(),
                    "value": d_item.state_value,
                },
            )

        return SensoryDeRenderResult(
            observation_node_id=obs_id,
            variable_ids=variable_ids,
            event_ids=event_ids,
            operations=ops,
            signal_primitives_count=sig_count,
            field_primitives_count=fld_count,
            cluster_count=clu_count,
            discrete_count=disc_count,
            hypothesis_ids=hypothesis_ids,
            hypotheses=tuple(hypotheses),
            evidence_ref=base_ref,
        )

    def commit_to_workspace(
        self,
        workspace: Any,
        packet: SensoryPacket | dict[str, Any],
        *,
        tenant_id: str,
        scene_id: str = "default",
        commit_mode: str = "governed",
        evidence_store: SensoryEvidenceBlobStore | None = None,
        use_native: bool = True,
        max_channels: int = 64,
        max_samples_per_channel: int = 65_536,
    ) -> SensoryDeRenderResult:
        """De-render a sensory packet and commit resulting nodes/edges transactionally."""
        result = self.de_render(
            packet,
            tenant_id=tenant_id,
            scene_id=scene_id,
            commit_mode=commit_mode,
            evidence_store=evidence_store,
            use_native=use_native,
            max_channels=max_channels,
            max_samples_per_channel=max_samples_per_channel,
        )
        workspace.commit_operations(
            result.operations,
            author="symbolic_sensory_de_renderer",
            tenant_id=tenant_id,
        )
        return result
