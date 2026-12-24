"""Open-World Natural Visual Region Proposal & Few-Shot Concept Grounding (Zero LLMs).

Bridges natural textured images into HBLLM's symbolic HCIR graph:
  1. Proposes salient regions & L2-normalized 64-D appearance descriptors via Rust
     ``hbllm_perception_rs`` (or identical pure-Python NumPy fallback).
  2. Learns ``GroundedConceptNode`` visual prototypes transactionally from labeled crops/images.
  3. Recognizes objects via cosine similarity + margin gating without hardcoded class lists,
     committing ``PhysicalEntityNode`` + ``OBSERVED_AS`` edges for recognized concepts and
     explicit ``UnknownVisualStructure`` hypotheses for OOD inputs.
"""

from __future__ import annotations

import hashlib
import io
import math
import uuid
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.nodes import (
    GroundedConceptNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
    PhysicalEntityNode,
    VisualObservationNode,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.perception.safe_image import safe_open_image_bytes


@dataclass(frozen=True)
class NaturalVisualRegion:
    """Extracted salient visual region with L2-normalized 64-D appearance descriptor."""

    x: float
    y: float
    w: float
    h: float
    cx: float
    cy: float
    area: int
    saliency: float
    descriptor: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": float(self.x),
            "y": float(self.y),
            "w": float(self.w),
            "h": float(self.h),
            "cx": float(self.cx),
            "cy": float(self.cy),
            "area": int(self.area),
            "saliency": float(self.saliency),
            "descriptor": [float(v) for v in self.descriptor],
        }


@dataclass(frozen=True)
class VisualPatchDescriptor:
    """Viewpoint-, scale-, and occlusion-invariant local patch + LIF-SNN descriptor (32-D)."""

    x: float
    y: float
    w: float
    h: float
    scale_idx: int
    saliency: float
    descriptor: tuple[float, ...]
    spike_rates: tuple[float, ...]


@dataclass(frozen=True)
class UnknownVisualStructure:
    """Explicit OOD / ambiguous visual structure emitted instead of a hallucinated label."""

    observation_id: str
    structure_id: str
    bbox: tuple[float, float, float, float]
    descriptor: tuple[float, ...]
    novelty_score: float
    membership_uncertainty: float
    candidate_matches: tuple[str, ...]
    discovery_reason: str


@dataclass(frozen=True)
class VisualConceptMatch:
    """Recognition outcome for one salient visual region (or full image)."""

    region_index: int
    bbox: tuple[float, float, float, float]
    concept_id: str | None
    concept_label: str | None
    similarity: float
    membership_uncertainty: float
    is_unknown: bool
    unknown_structure: UnknownVisualStructure | None = None


@dataclass(frozen=True)
class VisualRecognitionResult:
    """Pure result returned by ``VisualConceptGroundingEngine.recognize_and_ground``."""

    observation_id: str
    matches: tuple[VisualConceptMatch, ...]
    entity_ids: tuple[str, ...]
    unknown_structures: tuple[UnknownVisualStructure, ...]
    operations: tuple[TransactionOperation, ...]


def _l2_normalize_np(vec: np.ndarray) -> np.ndarray:
    norm = float(np.sqrt(np.sum(vec.astype(np.float64) ** 2)))
    if norm > 1e-9:
        return (vec / norm).astype(np.float32)
    return vec.astype(np.float32)


def _cosine_similarity(
    a: tuple[float, ...] | list[float], b: tuple[float, ...] | list[float]
) -> float:
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    dot = sum(float(a[i]) * float(b[i]) for i in range(n))
    na = math.sqrt(sum(float(a[i]) * float(a[i]) for i in range(n)))
    nb = math.sqrt(sum(float(b[i]) * float(b[i]) for i in range(n)))
    if na <= 1e-9 or nb <= 1e-9:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _decode_rgba_array(image_bytes: bytes) -> np.ndarray:
    with safe_open_image_bytes(image_bytes, convert_mode="RGBA") as img:
        return np.asarray(img, dtype=np.uint8)


def _extract_visual_descriptor_rgba_python(rgba: np.ndarray) -> tuple[float, ...]:
    """Pure-Python NumPy implementation matching ``rust/perception/src/visual_features.rs``."""
    h, w, _ = rgba.shape
    if w <= 0 or h <= 0:
        raise ValueError("image dimensions must be non-zero")
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]

    luma = 0.299 * r + 0.587 * g + 0.114 * b
    rg = r - g
    yb = 0.5 * (r + g) - b

    max_c = np.max(rgb, axis=2)
    min_c = np.min(rgb, axis=2)
    chroma = max_c - min_c
    # Hue sector weighted by chroma when chroma > 1e-4
    sector = np.zeros((h, w), dtype=np.int32)
    d = np.where(chroma > 1e-4, chroma, 1.0)
    r_dom = (r >= g) & (r >= b)
    g_dom = (~r_dom) & (g >= r) & (g >= b)
    h6 = np.where(
        r_dom,
        np.mod((g - b) / d, 6.0),
        np.where(g_dom, ((b - r) / d) + 2.0, ((r - g) / d) + 4.0),
    )
    sector = np.clip(np.floor(h6).astype(np.int32), 0, 5)
    valid_chroma = np.where(chroma > 1e-4, chroma, 0.0)

    n = float(w * h)
    desc = np.zeros(64, dtype=np.float32)

    mean_l = float(np.mean(luma))
    std_l = float(np.std(luma))
    mean_rg = float(np.mean(rg))
    std_rg = float(np.std(rg))
    mean_yb = float(np.mean(yb))
    std_yb = float(np.std(yb))

    desc[32] = 0.3 * mean_l
    desc[33] = std_l
    desc[34] = mean_rg
    desc[35] = std_rg
    desc[36] = mean_yb
    desc[37] = std_yb
    desc[38] = float(np.sum(chroma) / n)
    for k in range(6):
        desc[39 + k] = float(np.sum(np.where(sector == k, valid_chroma, 0.0)) / n)
    dl = luma - mean_l
    desc[45] = float(np.sum(dl < -0.06) / n)
    desc[46] = float(np.sum((dl >= -0.06) & (dl <= 0.06)) / n)
    desc[47] = float(np.sum(dl > 0.06) / n)

    # Edge-clamped padding for Sobel + Laplacian + LBP
    pad = np.pad(luma, ((1, 1), (1, 1)), mode="edge")
    tl = pad[:-2, :-2]
    tc = pad[:-2, 1:-1]
    tr = pad[:-2, 2:]
    ml = pad[1:-1, :-2]
    mc = pad[1:-1, 1:-1]
    mr = pad[1:-1, 2:]
    bl = pad[2:, :-2]
    bc = pad[2:, 1:-1]
    br = pad[2:, 2:]

    gx = -tl - 2.0 * ml - bl + tr + 2.0 * mr + br
    gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br
    mag = np.sqrt(gx * gx + gy * gy)

    lap = np.abs(4.0 * mc - ml - mr - tc - bc)
    sum_gx = float(np.sum(np.abs(gx)))
    sum_gy = float(np.sum(np.abs(gy)))

    # 2x2 HOG cells
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    cy_idx = np.where((ys * 2) < h, 0, 1)
    cx_idx = np.where((xs * 2) < w, 0, 1)
    cells = cy_idx * 2 + cx_idx

    angles = np.arctan2(gy, gx)
    angles = np.where(angles < 0.0, angles + math.pi, angles)
    angles = np.where(angles >= math.pi, angles - math.pi, angles)
    bins = np.clip(np.floor(angles * (8.0 / math.pi)).astype(np.int32), 0, 7)

    active = mag > 1e-6
    for c_idx in range(4):
        c_mask = active & (cells == c_idx)
        for b_idx in range(8):
            desc[c_idx * 8 + b_idx] = float(np.sum(np.where(c_mask & (bins == b_idx), mag, 0.0)))

    # LBP-like 8-direction local contrast on interior pixels
    dirs = ((-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0))
    interior = float(max(1, (max(0, w - 2) * max(0, h - 2))))
    if h > 2 and w > 2:
        center = luma[1:-1, 1:-1]
        for d_idx, (dx, dy) in enumerate(dirs):
            nb = luma[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
            desc[48 + d_idx] = float(np.sum(nb > (center + 0.02)) / interior)

    x_c0, x_c1 = w // 4, (3 * w) // 4
    y_c0, y_c1 = h // 4, (3 * h) // 4
    in_center = (ys >= y_c0) & (ys < y_c1) & (xs >= x_c0) & (xs < x_c1)
    c_grad = float(np.sum(np.where(in_center, mag, 0.0)))
    p_grad = float(np.sum(np.where(~in_center, mag, 0.0)))

    c_vals = luma[in_center]
    p_vals = luma[~in_center]
    c_mean = float(np.mean(c_vals)) if c_vals.size > 0 else 0.0
    p_mean = float(np.mean(p_vals)) if p_vals.size > 0 else 0.0

    alt_step_x = max(1, min(4, w // 10))
    alt_step_y = max(1, min(4, h // 10))
    alt_x = (
        float(np.mean(np.abs(luma[:, :-alt_step_x] - luma[:, alt_step_x:])))
        if w > alt_step_x
        else 0.0
    )
    alt_y = (
        float(np.mean(np.abs(luma[:-alt_step_y, :] - luma[alt_step_y:, :])))
        if h > alt_step_y
        else 0.0
    )

    desc[56] = float(np.sum(mag > 0.12) / n)
    desc[57] = float((sum_gx - sum_gy) / (sum_gx + sum_gy + 1e-6))
    desc[58] = float(np.sum(lap) / n)
    desc[59] = float(c_grad / (c_grad + p_grad + 1e-6))
    desc[60] = float(w / (w + h))
    desc[61] = float(c_mean - p_mean)
    desc[62] = alt_x
    desc[63] = alt_y

    desc[0:32] = _l2_normalize_np(desc[0:32]) * 0.50
    desc[32:48] = _l2_normalize_np(desc[32:48]) * 0.30
    desc[48:64] = _l2_normalize_np(desc[48:64]) * 0.20

    full = _l2_normalize_np(desc)
    if float(np.sum(full * full)) < 1e-9:
        full = np.full(64, 1.0 / math.sqrt(64.0), dtype=np.float32)
    return tuple(float(v) for v in full.tolist())


def _box_blur_5x5_py(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape
    tmp = np.zeros_like(arr, dtype=np.float32)
    for dx in range(-2, 3):
        x0 = max(0, -dx)
        x1 = min(w, w - dx)
        tmp[:, x0:x1] += arr[:, x0 + dx : x1 + dx]
    cnt_x = np.minimum(w - 1, np.arange(w) + 2) - np.maximum(0, np.arange(w) - 2) + 1
    tmp /= cnt_x[None, :].astype(np.float32)

    dst = np.zeros_like(arr, dtype=np.float32)
    for dy in range(-2, 3):
        y0 = max(0, -dy)
        y1 = min(h, h - dy)
        dst[y0:y1, :] += tmp[y0 + dy : y1 + dy, :]
    cnt_y = np.minimum(h - 1, np.arange(h) + 2) - np.maximum(0, np.arange(h) - 2) + 1
    dst /= cnt_y[:, None].astype(np.float32)
    return dst


def _extract_natural_regions_python(
    rgba: np.ndarray, *, min_area: int = 64, max_regions: int = 16
) -> list[NaturalVisualRegion]:
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    luma = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    rg = rgb[:, :, 0] - rgb[:, :, 1]
    yb = 0.5 * (rgb[:, :, 0] + rgb[:, :, 1]) - rgb[:, :, 2]

    pad = np.pad(luma, ((1, 1), (1, 1)), mode="edge")
    gx = pad[1:-1, 2:] - pad[1:-1, :-2]
    gy = pad[2:, 1:-1] - pad[:-2, 1:-1]
    grad = np.sqrt(gx * gx + gy * gy)

    l_s = _box_blur_5x5_py(luma)
    rg_s = _box_blur_5x5_py(rg)
    yb_s = _box_blur_5x5_py(yb)
    g_s = _box_blur_5x5_py(grad)

    margin = max(2, min(6, min(w, h) // 10))
    yy, xx = np.ogrid[:h, :w]
    bmask = (xx < margin) | (xx >= w - margin) | (yy < margin) | (yy >= h - margin)

    def _stats(a: np.ndarray) -> tuple[float, float]:
        vals = a[bmask]
        return float(np.mean(vals)), max(0.04, float(np.std(vals)))

    mu_l, std_l = _stats(l_s)
    mu_rg, std_rg = _stats(rg_s)
    mu_yb, std_yb = _stats(yb_s)
    mu_g, std_g = _stats(g_s)

    sal = np.sqrt(
        ((l_s - mu_l) / std_l) ** 2
        + ((rg_s - mu_rg) / std_rg) ** 2
        + ((yb_s - mu_yb) / std_yb) ** 2
        + 0.9 * ((g_s - mu_g) / std_g) ** 2
    )
    border_p92 = float(np.percentile(sal[bmask], 92))
    thresh = max(2.1, border_p92 + 0.65)
    raw_mask = sal >= thresh

    # 3x3 morphological closing
    pad_m = np.pad(raw_mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
    dilated = np.zeros_like(raw_mask, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            dilated |= pad_m[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]

    pad_d = np.pad(dilated, ((1, 1), (1, 1)), mode="edge")
    closed = np.ones_like(raw_mask, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            closed &= pad_d[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]

    visited = np.zeros_like(closed, dtype=bool)
    eff_min = max(4, int(min_area))
    regions: list[NaturalVisualRegion] = []
    for sy in range(h):
        for sx in range(w):
            if not closed[sy, sx] or visited[sy, sx]:
                continue
            visited[sy, sx] = True
            q: deque[tuple[int, int]] = deque([(sx, sy)])
            min_x = max_x = sx
            min_y = max_y = sy
            sum_x = sum_y = sum_sal = 0.0
            cnt = 0
            while q:
                cx, cy = q.popleft()
                cnt += 1
                sum_x += cx
                sum_y += cy
                sum_sal += float(sal[cy, cx])
                if cx < min_x:
                    min_x = cx
                if cx > max_x:
                    max_x = cx
                if cy < min_y:
                    min_y = cy
                if cy > max_y:
                    max_y = cy
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < w and 0 <= ny < h and closed[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((nx, ny))
            if cnt < eff_min:
                continue
            x0 = max(0, min_x - 2)
            y0 = max(0, min_y - 2)
            x1 = min(w - 1, max_x + 2)
            y1 = min(h - 1, max_y + 2)
            cw = x1 - x0 + 1
            ch = y1 - y0 + 1
            desc = _extract_visual_descriptor_rgba_python(rgba[y0 : y0 + ch, x0 : x0 + cw])
            regions.append(
                NaturalVisualRegion(
                    x=float(x0),
                    y=float(y0),
                    w=float(cw),
                    h=float(ch),
                    cx=float(sum_x / cnt),
                    cy=float(sum_y / cnt),
                    area=cnt,
                    saliency=float(sum_sal / cnt),
                    descriptor=desc,
                )
            )

    if not regions:
        desc = _extract_visual_descriptor_rgba_python(rgba)
        return [
            NaturalVisualRegion(
                x=0.0,
                y=0.0,
                w=float(w),
                h=float(h),
                cx=float(w) * 0.5,
                cy=float(h) * 0.5,
                area=w * h,
                saliency=0.25,
                descriptor=desc,
            )
        ]

    regions.sort(key=lambda r: -(float(r.area) * r.saliency))
    return regions[:max_regions]


def extract_visual_descriptor(image_bytes: bytes, *, use_native: bool = True) -> tuple[float, ...]:
    """Extract an L2-normalized 64-D visual appearance descriptor from image bytes."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            vec = hbllm_perception_rs.extract_visual_descriptor(image_bytes)
            return tuple(float(v) for v in vec)
        except ImportError:
            pass
    rgba = _decode_rgba_array(image_bytes)
    return _extract_visual_descriptor_rgba_python(rgba)


def extract_natural_visual_regions(
    image_bytes: bytes,
    *,
    min_area: int = 64,
    max_regions: int = 16,
    use_native: bool = True,
) -> list[NaturalVisualRegion]:
    """Extract salient natural image regions and their 64-D appearance descriptors."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            raw = hbllm_perception_rs.extract_natural_visual_regions(
                image_bytes, min_area=min_area, max_regions=max_regions
            )
            return [
                NaturalVisualRegion(
                    x=float(r.x),
                    y=float(r.y),
                    w=float(r.w),
                    h=float(r.h),
                    cx=float(r.cx),
                    cy=float(r.cy),
                    area=int(r.area),
                    saliency=float(r.saliency),
                    descriptor=tuple(float(v) for v in r.descriptor),
                )
                for r in raw
            ]
        except ImportError:
            pass
    rgba = _decode_rgba_array(image_bytes)
    return _extract_natural_regions_python(rgba, min_area=min_area, max_regions=max_regions)


def _single_patch_32d_snn_python(
    rgba: np.ndarray,
) -> tuple[float, tuple[float, ...], tuple[float, ...]]:
    h, w, _ = rgba.shape
    rgb = rgba[:, :, :3].astype(np.float32) / 255.0
    r = rgb[:, :, 0]
    g = rgb[:, :, 1]
    b = rgb[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    rg = r - g
    yb = 0.5 * (r + g) - b

    max_c = np.max(rgb, axis=2)
    min_c = np.min(rgb, axis=2)
    chroma = max_c - min_c
    sat = np.where(max_c > 1e-6, chroma / np.maximum(max_c, 1e-6), 0.0)
    h6 = np.zeros_like(chroma)
    c_nz = chroma > 1e-4
    m_r = c_nz & (r >= g) & (r >= b)
    m_g = c_nz & (~m_r) & (g >= r) & (g >= b)
    m_b = c_nz & (~m_r) & (~m_g)
    h6[m_r] = np.mod((g[m_r] - b[m_r]) / chroma[m_r], 6.0)
    h6[m_g] = ((b[m_g] - r[m_g]) / chroma[m_g]) + 2.0
    h6[m_b] = ((r[m_b] - g[m_b]) / chroma[m_b]) + 4.0
    sectors = np.clip(np.floor(h6).astype(np.int32), 0, 5)
    hue_bins = np.zeros(6, dtype=np.float64)
    for s_idx in range(6):
        hue_bins[s_idx] = float(np.sum(chroma[c_nz & (sectors == s_idx)]))

    l_mean = float(np.mean(luma))
    l_std = float(np.std(luma))
    rg_mean, yb_mean = float(np.mean(rg)), float(np.mean(yb))
    rg_std, yb_std = float(np.std(rg)), float(np.std(yb))
    sat_mean, sat_std = float(np.mean(sat)), float(np.std(sat))

    orient_bins = np.zeros(8, dtype=np.float64)
    edge_mean = 0.0
    lap_mean = 0.0
    if w >= 3 and h >= 3:
        p = luma
        gx = (
            -p[:-2, :-2]
            + p[:-2, 2:]
            - 2.0 * p[1:-1, :-2]
            + 2.0 * p[1:-1, 2:]
            - p[2:, :-2]
            + p[2:, 2:]
        )
        gy = (
            -p[:-2, :-2]
            - 2.0 * p[:-2, 1:-1]
            - p[:-2, 2:]
            + p[2:, :-2]
            + 2.0 * p[2:, 1:-1]
            + p[2:, 2:]
        )
        mag = np.hypot(gx, gy)
        theta = np.mod(np.arctan2(gy, gx), math.pi)
        b_idx = np.clip(np.floor(theta * 8.0 / math.pi).astype(np.int32), 0, 7)
        for bi in range(8):
            orient_bins[bi] = float(np.sum(mag[b_idx == bi]))
        edge_mean = float(np.mean(mag))
        lap = np.abs(4.0 * p[1:-1, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:] - p[:-2, 1:-1] - p[2:, 1:-1])
        lap_mean = float(np.mean(lap))

    cx = (float(w) - 1.0) * 0.5
    cy = (float(h) - 1.0) * 0.5
    max_r = max(1.0, math.hypot(cx, cy))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rad = np.hypot(xx - cx, yy - cy) / max_r
    inner_m = rad <= 0.45
    outer_m = ~inner_m
    ch_mag = np.hypot(rg, yb)
    in_c = float(np.mean(np.abs(luma[inner_m] - l_mean))) if np.any(inner_m) else 0.0
    out_c = float(np.mean(np.abs(luma[outer_m] - l_mean))) if np.any(outer_m) else 0.0
    in_ch_m = float(np.mean(ch_mag[inner_m])) if np.any(inner_m) else 0.0
    out_ch_m = float(np.mean(ch_mag[outer_m])) if np.any(outer_m) else 0.0

    peak_bin = int(np.argmax(orient_bins))
    orient_total = max(1e-6, float(np.sum(orient_bins)))
    desc = np.zeros(32, dtype=np.float32)
    for i in range(8):
        desc[i] = float(orient_bins[(peak_bin + i) % 8] / orient_total)

    desc[8] = in_c * 3.0
    desc[9] = out_c * 3.0
    desc[10] = (in_c - out_c) * 3.0
    desc[11] = (in_ch_m - out_ch_m) * 2.5

    hue_sum = max(1e-6, float(np.sum(hue_bins)))
    desc[12] = rg_mean * 1.4
    desc[13] = yb_mean * 1.4
    desc[14] = rg_std * 2.5
    desc[15] = yb_std * 2.5
    desc[16] = sat_mean
    desc[17] = sat_std * 2.0
    desc[18:24] = (hue_bins / hue_sum).astype(np.float32)

    aniso = float(orient_bins[peak_bin] / orient_total)
    dog_mag = abs(in_ch_m - out_ch_m) + abs(in_c - out_c)
    lif_currents = (
        max(0.0, min(1.0, dog_mag * 3.2)),
        max(0.0, min(1.0, edge_mean * 1.8)),
        max(0.0, min(1.0, aniso)),
        max(0.0, min(1.0, lap_mean * 2.4)),
        max(0.0, min(1.0, l_std * 2.8)),
        max(0.0, min(1.0, (rg_std + yb_std) * 2.2)),
        max(0.0, min(1.0, sat_mean * 1.3)),
        max(0.0, min(1.0, out_c * 3.0)),
    )
    rates: list[float] = []
    for c_idx, curr in enumerate(lif_currents):
        v = 0.0
        spikes = 0
        for _ in range(4):
            v = 0.72 * v + curr
            if v >= 0.45:
                spikes += 1
                v -= 0.45
        rate = float(spikes) / 4.0
        rates.append(rate)
        desc[24 + c_idx] = rate

    desc = _l2_normalize_np(desc)
    saliency = max(0.01, 0.45 * l_std + 0.35 * (rg_std + yb_std) + 0.20 * edge_mean)
    return saliency, tuple(float(v) for v in desc.tolist()), tuple(rates)


def _extract_multiscale_patch_descriptors_python(
    rgba: np.ndarray, *, max_patches: int = 16
) -> list[VisualPatchDescriptor]:
    h, w, _ = rgba.shape
    windows: list[tuple[int, int, int, int, int]] = [(0, 0, w, h, 0)]
    if w >= 16 and h >= 16:
        hw, hh = max(8, w // 2), max(8, h // 2)
        windows.extend(
            [
                (0, 0, hw, hh, 1),
                (w - hw, 0, hw, hh, 1),
                (0, h - hh, hw, hh, 1),
                (w - hw, h - hh, hw, hh, 1),
                ((w - hw) // 2, (h - hh) // 2, hw, hh, 1),
            ]
        )
    if w >= 24 and h >= 24:
        gw, gh = max(8, w // 3), max(8, h // 3)
        for gy in range(3):
            y0 = (h - gh) if gy == 2 else gy * (h // 3)
            for gx in range(3):
                x0 = (w - gw) if gx == 2 else gx * (w // 3)
                windows.append((x0, y0, gw, gh, 2))

    patches: list[VisualPatchDescriptor] = []
    for x0, y0, cw, ch, sc in windows:
        sub = rgba[y0 : y0 + ch, x0 : x0 + cw]
        sal, desc, rates = _single_patch_32d_snn_python(sub)
        patches.append(
            VisualPatchDescriptor(
                x=float(x0),
                y=float(y0),
                w=float(cw),
                h=float(ch),
                scale_idx=sc,
                saliency=sal,
                descriptor=desc,
                spike_rates=rates,
            )
        )
    patches.sort(key=lambda p: -p.saliency)
    return patches[: max(1, min(16, int(max_patches)))]


def extract_multiscale_patch_descriptors(
    image_bytes: bytes, *, max_patches: int = 16, use_native: bool = True
) -> list[VisualPatchDescriptor]:
    """Extract multi-scale viewpoint- & occlusion-invariant patch+SNN descriptors."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            raw = hbllm_perception_rs.extract_multiscale_patch_descriptors(
                image_bytes, max_patches=int(max_patches)
            )
            return [
                VisualPatchDescriptor(
                    x=float(p.x),
                    y=float(p.y),
                    w=float(p.w),
                    h=float(p.h),
                    scale_idx=int(p.scale_idx),
                    saliency=float(p.saliency),
                    descriptor=tuple(float(v) for v in p.descriptor),
                    spike_rates=tuple(float(v) for v in p.spike_rates),
                )
                for p in raw
            ]
        except ImportError:
            pass
    rgba = _decode_rgba_array(image_bytes)
    return _extract_multiscale_patch_descriptors_python(rgba, max_patches=max_patches)


def match_multiscale_patch_bags(
    query: Sequence[Sequence[float]],
    proto: Sequence[Sequence[float]],
    *,
    top_k_ratio: float = 0.55,
    use_native: bool = True,
) -> float:
    """Trimmed bidirectional bag-of-patches cosine matcher tolerating rotation and occlusion."""
    if not query or not proto:
        raise ValueError("patch descriptor bags must be non-empty")
    if not math.isfinite(top_k_ratio) or not (0.0 < top_k_ratio <= 1.0):
        raise ValueError(f"top_k_ratio must be in (0, 1], got {top_k_ratio}")
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            q_list = [[float(v) for v in row] for row in query]
            p_list = [[float(v) for v in row] for row in proto]
            return float(
                hbllm_perception_rs.match_multiscale_patch_bags(
                    q_list, p_list, top_k_ratio=float(top_k_ratio)
                )
            )
        except ImportError:
            pass

    q2p = sorted(
        (max(_cosine_similarity(tuple(q), tuple(p)) for p in proto) for q in query),
        reverse=True,
    )
    p2q = sorted(
        (max(_cosine_similarity(tuple(p), tuple(q)) for q in query) for p in proto),
        reverse=True,
    )
    kq = max(1, min(len(q2p), int(math.ceil(len(q2p) * top_k_ratio))))
    kp = max(1, min(len(p2q), int(math.ceil(len(p2q) * top_k_ratio))))
    score = 0.60 * (sum(q2p[:kq]) / float(kq)) + 0.40 * (sum(p2q[:kp]) / float(kp))
    score_f = float(score)
    if not math.isfinite(score_f):
        return 0.0
    return max(0.0, min(1.0, score_f))


def _crop_png_bytes(image_bytes: bytes, bbox: tuple[float, float, float, float]) -> bytes:
    x, y, w, h = bbox
    with safe_open_image_bytes(image_bytes, convert_mode="RGBA") as rgba:
        iw, ih = rgba.size
        x0 = max(0, min(iw - 1, int(round(x))))
        y0 = max(0, min(ih - 1, int(round(y))))
        x1 = max(x0 + 1, min(iw, int(round(x + max(1.0, w)))))
        y1 = max(y0 + 1, min(ih, int(round(y + max(1.0, h)))))
        crop = rgba.crop((x0, y0, x1, y1))
        buf = io.BytesIO()
        crop.save(buf, format="PNG")
        return buf.getvalue()


class VisualConceptGroundingEngine:
    """Few-shot natural visual concept learner & recognizer backed transactionally by HCIR."""

    def learn_concept_from_image(
        self,
        workspace: Any,
        image_bytes: bytes,
        *,
        concept_label: str,
        tenant_id: str,
        concept_id: str | None = None,
        bbox: tuple[float, float, float, float] | None = None,
        extract_top_region: bool = True,
        min_area: int = 64,
        use_native: bool = True,
    ) -> GroundedConceptNode:
        """Learn or refine a ``GroundedConceptNode`` prototype from an image exemplar."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        clean_label = concept_label.strip().lower().replace(" ", "_")
        if not clean_label:
            raise ValueError("concept_label must be non-empty")

        if bbox is not None:
            patch_bytes = _crop_png_bytes(image_bytes, bbox)
            descriptor = extract_visual_descriptor(patch_bytes, use_native=use_native)
            bag = [
                [float(v) for v in p.descriptor]
                for p in extract_multiscale_patch_descriptors(
                    patch_bytes, max_patches=12, use_native=use_native
                )
            ]
        elif extract_top_region:
            regs = extract_natural_visual_regions(
                image_bytes, min_area=min_area, max_regions=4, use_native=use_native
            )
            if regs:
                descriptor = regs[0].descriptor
                crop_b = _crop_png_bytes(image_bytes, (regs[0].x, regs[0].y, regs[0].w, regs[0].h))
                bag = [
                    [float(v) for v in p.descriptor]
                    for p in extract_multiscale_patch_descriptors(
                        crop_b, max_patches=12, use_native=use_native
                    )
                ]
            else:
                descriptor = extract_visual_descriptor(image_bytes, use_native=use_native)
                bag = [
                    [float(v) for v in p.descriptor]
                    for p in extract_multiscale_patch_descriptors(
                        image_bytes, max_patches=12, use_native=use_native
                    )
                ]
        else:
            descriptor = extract_visual_descriptor(image_bytes, use_native=use_native)
            bag = [
                [float(v) for v in p.descriptor]
                for p in extract_multiscale_patch_descriptors(
                    image_bytes, max_patches=12, use_native=use_native
                )
            ]

        resolved_id = concept_id or f"gvis_{tenant_id}_{clean_label}"
        existing = workspace.graph.get_node(resolved_id)
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="visual_concept_grounding",
            source_node="visual_concept_grounding",
        )

        if isinstance(existing, GroundedConceptNode) and existing.scope.tenant_id == tenant_id:
            proto = dict(existing.feature_prototype or {})
            prev_n = int(existing.exemplar_count or 1)
            prev_vec = proto.get("visual_descriptor") or list(descriptor)
            protos = [list(p) for p in (proto.get("prototype_descriptors") or []) if p]
            protos.append(list(descriptor))
            protos = protos[-8:]
            patch_bags = list(proto.get("patch_bags") or [])
            if bag:
                patch_bags.append(bag)
            patch_bags = patch_bags[-8:]
            new_n = prev_n + 1
            mean_arr = np.asarray(
                [
                    (float(prev_vec[i]) * prev_n + float(descriptor[i])) / float(new_n)
                    for i in range(len(descriptor))
                ],
                dtype=np.float32,
            )
            mean_arr = _l2_normalize_np(mean_arr)
            mean_list = [float(v) for v in mean_arr.tolist()]
            dispersion = sum(1.0 - _cosine_similarity(p, mean_list) for p in protos) / max(
                1, len(protos)
            )
            proto.update(
                {
                    "semantic_label": clean_label,
                    "visual_descriptor": mean_list,
                    "prototype_descriptors": protos,
                    "patch_bags": patch_bags,
                    "sample_count": new_n,
                    "dispersion": float(dispersion),
                }
            )
            updated_props = dict(existing.properties or {})
            updated_props["semantic_label"] = clean_label
            node = GroundedConceptNode(
                id=resolved_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.VALIDATED if new_n >= 2 else NodeLifecycle.OBSERVED,
                concept_name=existing.concept_name or clean_label,
                feature_prototype=proto,
                exemplar_count=new_n,
                domain=existing.domain or "natural_vision",
                formation_source="feature",
                confidence=min(0.95, 0.65 + 0.08 * min(4, new_n)),
                properties=updated_props,
            )
        else:
            desc_list = [float(v) for v in descriptor]
            node = GroundedConceptNode(
                id=resolved_id,
                scope=scope,
                provenance=prov,
                lifecycle=NodeLifecycle.OBSERVED,
                concept_name=clean_label,
                feature_prototype={
                    "semantic_label": clean_label,
                    "visual_descriptor": desc_list,
                    "prototype_descriptors": [desc_list],
                    "patch_bags": [bag] if bag else [],
                    "sample_count": 1,
                    "dispersion": 0.0,
                },
                exemplar_count=1,
                domain="natural_vision",
                formation_source="feature",
                confidence=0.65,
                properties={"semantic_label": clean_label},
            )

        workspace.commit_operations(
            [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=node)],
            author="visual_concept_grounding",
            tenant_id=tenant_id,
        )
        return node

    def recognize_and_ground(
        self,
        workspace: Any,
        image_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        similarity_threshold: float = 0.72,
        margin_threshold: float = 0.03,
        use_native: bool = True,
        extract_regions: bool = True,
        min_area: int = 64,
        max_regions: int = 8,
    ) -> VisualRecognitionResult:
        """Recognize learned natural visual concepts or emit OOD ``UnknownVisualStructure``s."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")

        img_hash = hashlib.sha256(image_bytes).hexdigest()
        with safe_open_image_bytes(image_bytes) as img:
            iw, ih = img.size

        if extract_regions:
            regions = extract_natural_visual_regions(
                image_bytes, min_area=min_area, max_regions=max_regions, use_native=use_native
            )
        else:
            desc = extract_visual_descriptor(image_bytes, use_native=use_native)
            regions = [
                NaturalVisualRegion(
                    x=0.0,
                    y=0.0,
                    w=float(iw),
                    h=float(ih),
                    cx=float(iw) * 0.5,
                    cy=float(ih) * 0.5,
                    area=iw * ih,
                    saliency=0.5,
                    descriptor=desc,
                )
            ]

        candidates: list[
            tuple[GroundedConceptNode, str, list[list[float]], list[list[list[float]]]]
        ] = []
        for node in workspace.graph.all_nodes():
            if not isinstance(node, GroundedConceptNode):
                continue
            if node.scope.tenant_id != tenant_id or node.lifecycle == NodeLifecycle.FORGOTTEN:
                continue
            proto = node.feature_prototype or {}
            centroid = proto.get("visual_descriptor")
            if not isinstance(centroid, (list, tuple)) or not centroid:
                continue
            label = str(
                proto.get("semantic_label")
                or node.properties.get("semantic_label")
                or node.concept_name
                or node.id
            )
            exemplars = [list(float(v) for v in centroid)]
            for ex in proto.get("prototype_descriptors") or []:
                if isinstance(ex, (list, tuple)) and len(ex) == len(centroid):
                    exemplars.append([float(v) for v in ex])
            patch_bags: list[list[list[float]]] = []
            for raw_bag in proto.get("patch_bags") or []:
                if isinstance(raw_bag, list) and raw_bag:
                    patch_bags.append([[float(v) for v in vec] for vec in raw_bag])
            candidates.append((node, label, exemplars, patch_bags))

        obs_id = f"vis_nat_obs_{scene_id}_{img_hash[:12]}"
        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="visual_concept_grounding",
            source_node="visual_concept_grounding",
        )
        obs_node = VisualObservationNode(
            id=obs_id,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.OBSERVED,
            image_hash=img_hash,
            caption=f"Natural visual scene {scene_id} ({len(regions)} regions)",
            regions=[r.to_dict() for r in regions],
            raw_payload={
                "scene_id": scene_id,
                "image_size": [iw, ih],
                "region_count": len(regions),
                "schema_version": 2,
            },
            properties={"scene_id": scene_id, "schema_version": 2},
            sensor_source="visual_concept_grounding",
        )
        ops: list[TransactionOperation] = [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=obs_node)
        ]

        matches: list[VisualConceptMatch] = []
        entity_ids: list[str] = []
        unknowns: list[UnknownVisualStructure] = []

        has_patch_bags = any(bool(bags) for _, _, _, bags in candidates)

        for idx, reg in enumerate(regions):
            q_bag: list[list[float]] = []
            if has_patch_bags:
                reg_crop = _crop_png_bytes(image_bytes, (reg.x, reg.y, reg.w, reg.h))
                q_bag = [
                    [float(v) for v in p.descriptor]
                    for p in extract_multiscale_patch_descriptors(
                        reg_crop, max_patches=12, use_native=use_native
                    )
                ]

            scored: list[tuple[float, bool, GroundedConceptNode, str]] = []
            for cnode, clabel, exemplars, patch_bags in candidates:
                best_global = max(_cosine_similarity(reg.descriptor, ex) for ex in exemplars)
                best_ex = best_global
                patch_ok = True
                if q_bag and patch_bags:
                    best_patch = max(
                        match_multiscale_patch_bags(
                            q_bag, p_bag, top_k_ratio=0.55, use_native=use_native
                        )
                        for p_bag in patch_bags
                    )
                    patch_ok = (best_patch >= 0.82) or (best_global >= 0.85)
                    best_ex = 0.25 * best_global + 0.75 * best_patch
                scored.append((best_ex, patch_ok, cnode, clabel))
            scored.sort(key=lambda item: -item[0])

            best_sim = scored[0][0] if scored else 0.0
            best_patch_ok = scored[0][1] if scored else False
            second_sim = scored[1][0] if len(scored) > 1 else 0.0
            margin = best_sim - second_sim if len(scored) > 1 else best_sim
            matched = bool(
                scored
                and (not (has_patch_bags and q_bag) or best_patch_ok)
                and best_sim >= similarity_threshold
                and (
                    len(scored) == 1
                    or margin >= margin_threshold
                    or best_sim >= similarity_threshold + 0.06
                )
            )
            bbox = (reg.x, reg.y, reg.w, reg.h)

            if matched:
                _, _, top_node, top_label = scored[0]
                unc = max(0.0, min(1.0, 1.0 - best_sim))
                ent_id = f"ent_{scene_id}_nat_{idx}"
                ent_node = PhysicalEntityNode(
                    id=ent_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    entity_type="natural_visual_object",
                    name=f"nat_{scene_id}_{idx}",
                    properties={
                        "scene_id": scene_id,
                        "semantic_label": top_label,
                        "bbox": [reg.x, reg.y, reg.w, reg.h],
                        "visual_descriptor": [float(v) for v in reg.descriptor],
                        "concept_id": top_node.id,
                        "similarity": float(best_sim),
                        "saliency": float(reg.saliency),
                    },
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ent_node))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_nvid_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[ent_id],
                            provenance=prov,
                        ),
                    )
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_nvoa_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.OBSERVED_AS,
                            sources=[ent_id],
                            targets=[top_node.id],
                            weight=float(best_sim),
                            properties={"semantic_label": top_label, "similarity": float(best_sim)},
                            provenance=prov,
                        ),
                    )
                )
                entity_ids.append(ent_id)
                matches.append(
                    VisualConceptMatch(
                        region_index=idx,
                        bbox=bbox,
                        concept_id=top_node.id,
                        concept_label=top_label,
                        similarity=float(best_sim),
                        membership_uncertainty=float(unc),
                        is_unknown=False,
                    )
                )
            else:
                reason = (
                    "no_learned_visual_concepts"
                    if not scored
                    else (
                        "low_similarity_ood"
                        if (
                            best_sim < similarity_threshold
                            or (has_patch_bags and bool(q_bag) and not best_patch_ok)
                        )
                        else "ambiguous_concept_margin"
                    )
                )
                novelty = max(0.0, min(1.0, 1.0 - best_sim))
                unc = max(0.0, min(1.0, 1.0 - max(0.0, margin)))
                cand_ids = tuple(item[2].id for item in scored[:3])
                struct_id = f"unk_vis_{scene_id}_{img_hash[:8]}_{idx}"
                unk = UnknownVisualStructure(
                    observation_id=obs_id,
                    structure_id=struct_id,
                    bbox=bbox,
                    descriptor=reg.descriptor,
                    novelty_score=float(novelty),
                    membership_uncertainty=float(unc),
                    candidate_matches=cand_ids,
                    discovery_reason=reason,
                )
                unknowns.append(unk)
                hyp_node = HypothesisNode(
                    id=struct_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    statement=f"Unknown visual structure in {scene_id} region {idx} ({reason})",
                    confidence=max(0.05, float(best_sim)),
                    properties={
                        "kind": "unknown_visual_structure",
                        "scene_id": scene_id,
                        "observation_id": obs_id,
                        "bbox": list(bbox),
                        "novelty_score": float(novelty),
                        "membership_uncertainty": float(unc),
                        "candidate_matches": list(cand_ids),
                        "discovery_reason": reason,
                        "visual_descriptor": [float(v) for v in reg.descriptor],
                    },
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp_node))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_nvuh_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[struct_id],
                            provenance=prov,
                        ),
                    )
                )
                matches.append(
                    VisualConceptMatch(
                        region_index=idx,
                        bbox=bbox,
                        concept_id=None,
                        concept_label=None,
                        similarity=float(best_sim),
                        membership_uncertainty=float(unc),
                        is_unknown=True,
                        unknown_structure=unk,
                    )
                )

        workspace.commit_operations(
            ops,
            author="visual_concept_grounding",
            tenant_id=tenant_id,
        )
        return VisualRecognitionResult(
            observation_id=obs_id,
            matches=tuple(matches),
            entity_ids=tuple(entity_ids),
            unknown_structures=tuple(unknowns),
            operations=tuple(ops),
        )


__all__ = [
    "NaturalVisualRegion",
    "UnknownVisualStructure",
    "VisualConceptGroundingEngine",
    "VisualConceptMatch",
    "VisualPatchDescriptor",
    "VisualRecognitionResult",
    "extract_multiscale_patch_descriptors",
    "extract_natural_visual_regions",
    "extract_visual_descriptor",
    "match_multiscale_patch_bags",
]
