"""ARC-AGI Spatial Perception Adapter (Plugin Layer Only).

All 2D lattice inspection, background/wall segmentation, foreground sprite tracking,
and diverse click-target candidate generation live strictly here inside
`plugins/arc_agi_adapter/`, keeping Core completely domain-blind.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import cv2 as _cv2
except ImportError:  # pragma: no cover
    _cv2 = None

from hbllm.hcir.planning.universal import GoalSpec, SymbolicObservation, canonical_param_key


class PerceptionRegistry:
    """Plugin-side registry of sensory lifters keyed by adapter name."""

    _adapters: dict[str, Any] = {}
    _default: str | None = None

    @classmethod
    def register(cls, name: str, adapter: Any, *, set_default: bool = False) -> None:
        cls._adapters[name] = adapter
        if set_default or cls._default is None:
            cls._default = name

    @classmethod
    def get(cls, name: str | None = None) -> Any | None:
        if name is None and cls._default is not None:
            return cls._adapters.get(cls._default)
        return cls._adapters.get(name) if name is not None else None


@dataclass
class ObjectSpec:
    """Lightweight descriptor for segmented objects extracted in the ARC plugin."""

    object_id: str
    feature: int
    cells: list[tuple[int, int]] = field(default_factory=list)
    centroid: tuple[int, int] = (0, 0)
    size: int = 0
    role: str = "entity"
    bounding_box: tuple[int, int, int, int] = (0, 0, 0, 0)


def _largest_cc_size(mask: np.ndarray) -> int:
    """Return pixel size of the largest 4-connected True component in a boolean 2D mask."""
    H, W = mask.shape
    pts = np.argwhere(mask)
    if pts.size == 0:
        return 0
    seen = np.zeros((H, W), dtype=bool)
    best = 0
    for pt in pts:
        r0, c0 = int(pt[0]), int(pt[1])
        if seen[r0, c0]:
            continue
        seen[r0, c0] = True
        q: deque[tuple[int, int]] = deque([(r0, c0)])
        sz = 0
        while q:
            cr, cc = q.popleft()
            sz += 1
            if cr > 0 and not seen[cr - 1, cc] and mask[cr - 1, cc]:
                seen[cr - 1, cc] = True
                q.append((cr - 1, cc))
            if cr + 1 < H and not seen[cr + 1, cc] and mask[cr + 1, cc]:
                seen[cr + 1, cc] = True
                q.append((cr + 1, cc))
            if cc > 0 and not seen[cr, cc - 1] and mask[cr, cc - 1]:
                seen[cr, cc - 1] = True
                q.append((cr, cc - 1))
            if cc + 1 < W and not seen[cr, cc + 1] and mask[cr, cc + 1]:
                seen[cr, cc + 1] = True
                q.append((cr, cc + 1))
        if sz > best:
            best = sz
    return best


def _infer_bg_and_wall(arr: np.ndarray) -> tuple[int, int, bool]:
    """Infer playable floor background vs solid border wall without inverting open canvases."""
    if arr.ndim != 2 or arr.size == 0:
        return 0, 0, False
    H, W = arr.shape
    vals_full, cnts_full = np.unique(arr, return_counts=True)
    global_mode = int(vals_full[int(np.argmax(cnts_full))])
    if H < 3 or W < 3:
        return global_mode, global_mode, False

    border = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
    b_vals, b_cnts = np.unique(border, return_counts=True)
    b_idx = int(np.argmax(b_cnts))
    b_val = int(b_vals[b_idx])
    b_share = float(b_cnts[b_idx]) / float(max(1, border.size))

    pad = 4 if (H >= 24 and W >= 24) else 1
    interior = arr[pad:-pad, pad:-pad]
    if interior.size > 0 and b_share >= 0.70:
        b_int_share = float(np.sum(interior == b_val)) / float(interior.size)
        non_b = interior[interior != b_val]
        if b_int_share < 0.75 and non_b.size > 0:
            nv, nc = np.unique(non_b, return_counts=True)
            top_i = int(np.argmax(nc))
            bg_cand = int(nv[top_i])
            cand_px = int(nc[top_i])
            if float(cand_px) / float(interior.size) >= 0.08:
                if _largest_cc_size(interior == bg_cand) >= max(8, int(0.35 * cand_px)):
                    return bg_cand, b_val, True

    # Handle 64x64 levels where thin outer HUD columns partially obscure solid enclosing walls (e.g., LS20)
    if H >= 48 and W >= 48 and interior.size > 0 and b_share >= 0.45 and b_val == global_mode:
        b_int_share = float(np.sum(interior == b_val)) / float(interior.size)
        non_b = interior[interior != b_val]
        if 0.20 <= b_int_share < 0.75 and non_b.size > 0:
            nv, nc = np.unique(non_b, return_counts=True)
            top_i = int(np.argmax(nc))
            bg_cand = int(nv[top_i])
            cand_px = int(nc[top_i])
            cand_int_share = float(cand_px) / float(interior.size)
            cand_border_share = float(np.sum(border == bg_cand)) / float(max(1, border.size))
            if (
                cand_int_share >= 0.14
                and cand_border_share <= 0.15
                and _largest_cc_size(interior == bg_cand) >= max(16, int(0.35 * cand_px))
            ):
                return bg_cand, b_val, True

    return global_mode, global_mode, False


def _estimate_background(grid: np.ndarray) -> int:
    bg, _, _ = _infer_bg_and_wall(np.asarray(grid, dtype=int))
    return bg


def _extract_components(
    grid: np.ndarray, bg: int, *, skip_val: int | None = None
) -> list[ObjectSpec]:
    """Extract 4-connected monochromatic components, iterating only non-background pixels."""
    if grid.ndim != 2 or grid.size == 0:
        return []
    H, W = grid.shape
    mask = grid != bg
    if skip_val is not None and skip_val != bg:
        mask = mask & (grid != skip_val)
    if _cv2 is not None:
        vals = np.unique(grid[mask])
        if vals.size == 0:
            return []
        if vals.size <= 32:
            objs: list[ObjectSpec] = []
            idx = 0
            for v in vals.tolist():
                val = int(v)
                bin_mask = (grid == val).astype(np.uint8)
                num_labels, labels, stats, _ = _cv2.connectedComponentsWithStats(
                    bin_mask, connectivity=4
                )
                if num_labels <= 1:
                    continue
                flat_labels = labels.ravel()
                fg_idx = np.flatnonzero(flat_labels)
                if num_labels == 2:
                    rs, cs = np.divmod(fg_idx, W)
                    cells = list(zip(rs.tolist(), cs.tolist()))
                    min_c = int(stats[1, _cv2.CC_STAT_LEFT])
                    min_r = int(stats[1, _cv2.CC_STAT_TOP])
                    max_c = min_c + int(stats[1, _cv2.CC_STAT_WIDTH]) - 1
                    max_r = min_r + int(stats[1, _cv2.CC_STAT_HEIGHT]) - 1
                    objs.append(
                        ObjectSpec(
                            object_id=f"arc_obj_{val}_{idx}",
                            feature=val,
                            cells=cells,
                            centroid=cells[len(cells) // 2],
                            size=len(cells),
                            bounding_box=(min_r, min_c, max_r, max_c),
                        )
                    )
                    idx += 1
                    continue
                lbls_nz = flat_labels[fg_idx]
                order = np.argsort(lbls_nz, kind="mergesort")
                sorted_idx = fg_idx[order]
                sorted_lbls = lbls_nz[order]
                rs_all, cs_all = np.divmod(sorted_idx, W)
                r_list = rs_all.tolist()
                c_list = cs_all.tolist()
                split_list = (np.flatnonzero(sorted_lbls[1:] != sorted_lbls[:-1]) + 1).tolist()
                for s_i, e_i in zip([0, *split_list], [*split_list, len(sorted_idx)], strict=True):
                    lbl = int(sorted_lbls[s_i])
                    cells = list(zip(r_list[s_i:e_i], c_list[s_i:e_i]))
                    min_c = int(stats[lbl, _cv2.CC_STAT_LEFT])
                    min_r = int(stats[lbl, _cv2.CC_STAT_TOP])
                    max_c = min_c + int(stats[lbl, _cv2.CC_STAT_WIDTH]) - 1
                    max_r = min_r + int(stats[lbl, _cv2.CC_STAT_HEIGHT]) - 1
                    objs.append(
                        ObjectSpec(
                            object_id=f"arc_obj_{val}_{idx}",
                            feature=val,
                            cells=cells,
                            centroid=cells[len(cells) // 2],
                            size=len(cells),
                            bounding_box=(min_r, min_c, max_r, max_c),
                        )
                    )
                    idx += 1
            objs.sort(key=lambda o: (o.size, o.feature, o.centroid))
            return objs

    fg_pts = np.argwhere(mask)
    if fg_pts.size == 0:
        return []

    visited = [[False] * W for _ in range(H)]
    raw_grid = grid.tolist()
    objs = []
    idx = 0
    for pt in fg_pts.tolist():
        r, c = int(pt[0]), int(pt[1])
        if visited[r][c]:
            continue
        val = int(raw_grid[r][c])
        q: deque[tuple[int, int]] = deque([(r, c)])
        visited[r][c] = True
        cells = []
        min_r = max_r = r
        min_c = max_c = c
        while q:
            cr, cc = q.popleft()
            cells.append((cr, cc))
            if cr < min_r:
                min_r = cr
            elif cr > max_r:
                max_r = cr
            if cc < min_c:
                min_c = cc
            elif cc > max_c:
                max_c = cc
            if cr > 0 and not visited[cr - 1][cc] and int(raw_grid[cr - 1][cc]) == val:
                visited[cr - 1][cc] = True
                q.append((cr - 1, cc))
            if cr + 1 < H and not visited[cr + 1][cc] and int(raw_grid[cr + 1][cc]) == val:
                visited[cr + 1][cc] = True
                q.append((cr + 1, cc))
            if cc > 0 and not visited[cr][cc - 1] and int(raw_grid[cr][cc - 1]) == val:
                visited[cr][cc - 1] = True
                q.append((cr, cc - 1))
            if cc + 1 < W and not visited[cr][cc + 1] and int(raw_grid[cr][cc + 1]) == val:
                visited[cr][cc + 1] = True
                q.append((cr, cc + 1))
        cent = cells[len(cells) // 2]
        objs.append(
            ObjectSpec(
                object_id=f"arc_obj_{val}_{idx}",
                feature=val,
                cells=cells,
                centroid=cent,
                size=len(cells),
                bounding_box=(min_r, min_c, max_r, max_c),
            )
        )
        idx += 1
    objs.sort(key=lambda o: (o.size, o.feature, o.centroid))
    return objs


def grid_state_digest(grid: np.ndarray) -> bytes:
    """Hash interior grid state ignoring optional border HUD / counter strips."""
    if grid.ndim == 2 and grid.shape[0] >= 48 and grid.shape[1] >= 48:
        sub = grid[3:-3, 3:-3]
    elif grid.ndim == 2 and grid.shape[0] >= 16 and grid.shape[1] >= 16:
        sub = grid[1:-1, 1:-1]
    else:
        sub = grid
    return hashlib.blake2b(
        np.ascontiguousarray(sub, dtype=np.int32).tobytes(), digest_size=12
    ).digest()


def _extract_composite_regions(
    arr: np.ndarray,
    bg: int,
    wall_val: int,
    has_wall: bool,
    active_hud: Collection[str] = (),
) -> list[tuple[int, int, int, int, int]]:
    """Segment 4-connected multi-color foreground regions as ``(r0, c0, r1, c1, area)``."""
    if arr.ndim != 2 or arr.size == 0:
        return []
    H, W = arr.shape
    mask = arr != bg
    if has_wall and wall_val != bg:
        mask = mask & (arr != wall_val)
    if H >= 48 and W >= 48:
        mask = mask.copy()
        top_m = 3 if "top" in active_hud else 2
        bot_m = 3 if "bottom" in active_hud else 2
        left_m = 3 if "left" in active_hud else 2
        right_m = 3 if "right" in active_hud else 2
        mask[:top_m, :] = False
        mask[-bot_m:, :] = False
        mask[:, :left_m] = False
        mask[:, -right_m:] = False

    regions: list[tuple[int, int, int, int, int]] = []
    if _cv2 is not None:
        num_labels, _labels, stats, _ = _cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=4
        )
        for lbl in range(1, num_labels):
            area = int(stats[lbl, _cv2.CC_STAT_AREA])
            min_c = int(stats[lbl, _cv2.CC_STAT_LEFT])
            min_r = int(stats[lbl, _cv2.CC_STAT_TOP])
            w_box = int(stats[lbl, _cv2.CC_STAT_WIDTH])
            h_box = int(stats[lbl, _cv2.CC_STAT_HEIGHT])
            if h_box >= 3 and w_box >= 3 and (h_box * w_box) < (arr.size // 2):
                regions.append((min_r, min_c, min_r + h_box - 1, min_c + w_box - 1, area))
    else:
        visited = np.zeros((H, W), dtype=bool)
        pts = np.argwhere(mask)
        for pt in pts.tolist():
            r, c = int(pt[0]), int(pt[1])
            if visited[r, c]:
                continue
            visited[r, c] = True
            q: deque[tuple[int, int]] = deque([(r, c)])
            r0 = r1 = r
            c0 = c1 = c
            area = 0
            while q:
                cr, cc = q.popleft()
                area += 1
                r0 = min(r0, cr)
                r1 = max(r1, cr)
                c0 = min(c0, cc)
                c1 = max(c1, cc)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < H and 0 <= nc < W and not visited[nr, nc] and bool(mask[nr, nc]):
                        visited[nr, nc] = True
                        q.append((nr, nc))
            h_box = r1 - r0 + 1
            w_box = c1 - c0 + 1
            if h_box >= 3 and w_box >= 3 and (h_box * w_box) < (arr.size // 2):
                regions.append((r0, c0, r1, c1, area))

    regions.sort(key=lambda b: ((b[2] - b[0] + 1) * (b[3] - b[1] + 1), b[0], b[1]), reverse=True)
    return regions


def _detect_tiled_region_centers(
    arr: np.ndarray,
    regions: Sequence[tuple[int, int, int, int, int]],
    bg: int,
) -> list[tuple[int, int]]:
    """Detect clickable tile cell centers inside lined or regular rectangular sub-panels."""
    if arr.ndim != 2 or arr.size == 0:
        return []
    H, W = arr.shape
    centers: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()

    for r0, c0, r1, c1, _area in regions[:8]:
        h = r1 - r0 + 1
        w = c1 - c0 + 1
        if h < 6 or w < 6:
            continue
        crop = arr[r0 : r1 + 1, c0 : c1 + 1]
        # Case A: uniform separator rows/cols dividing crop into interior tiles
        row_seps = [
            i for i in range(h) if int(np.unique(crop[i, :]).size) == 1 and int(crop[i, 0]) != bg
        ]
        col_seps = [
            j for j in range(w) if int(np.unique(crop[:, j]).size) == 1 and int(crop[0, j]) != bg
        ]
        row_bounds = [-1, *row_seps, h]
        col_bounds = [-1, *col_seps, w]
        r_spans = [
            (row_bounds[i] + 1, row_bounds[i + 1] - 1)
            for i in range(len(row_bounds) - 1)
            if row_bounds[i + 1] - row_bounds[i] >= 3
        ]
        c_spans = [
            (col_bounds[j] + 1, col_bounds[j + 1] - 1)
            for j in range(len(col_bounds) - 1)
            if col_bounds[j + 1] - col_bounds[j] >= 3
        ]
        if len(r_spans) >= 2 and len(c_spans) >= 2:
            for rs0, rs1 in r_spans:
                gy = r0 + (rs0 + rs1) // 2
                for cs0, cs1 in c_spans:
                    gx = c0 + (cs0 + cs1) // 2
                    if 0 <= gx < W and 0 <= gy < H and (gx, gy) not in seen:
                        seen.add((gx, gy))
                        centers.append((gx, gy))
            continue

        # Case B: uniform tile pitch without separator lines (e.g. 2x2 / 3x3 / 4x4 cell blocks)
        best_pitch: int | None = None
        for p in (4, 3, 2, 5, 6):
            if h >= 2 * p and w >= 2 * p and h % p == 0 and w % p == 0:
                best_pitch = p
                break
        if best_pitch is not None:
            for dr in range(best_pitch // 2, h, best_pitch):
                for dc in range(best_pitch // 2, w, best_pitch):
                    gx, gy = c0 + dc, r0 + dr
                    if 0 <= gx < W and 0 <= gy < H and (gx, gy) not in seen:
                        seen.add((gx, gy))
                        centers.append((gx, gy))
                        if len(centers) >= 64:
                            return centers
    return centers[:64]


def _downsample_block_mode(patch: np.ndarray, factor: int) -> np.ndarray:
    """Block-downsample *patch* by integer *factor* using center/most-frequent pixel."""
    th, tw = patch.shape[0] // factor, patch.shape[1] // factor
    if factor <= 1 or th == 0 or tw == 0:
        return patch
    cropped = patch[: th * factor, : tw * factor]
    if factor <= 3:
        return cropped[factor // 2 :: factor, factor // 2 :: factor]
    out = np.zeros((th, tw), dtype=patch.dtype)
    for rr in range(th):
        for cc in range(tw):
            blk = cropped[rr * factor : (rr + 1) * factor, cc * factor : (cc + 1) * factor]
            vals, cnts = np.unique(blk, return_counts=True)
            out[rr, cc] = vals[int(np.argmax(cnts))]
    return out


def _box_iou(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> float:
    """Compute pixel intersection-over-union of two inclusive ``(r0, c0, r1, c1)`` boxes."""
    ir0 = max(b1[0], b2[0])
    ic0 = max(b1[1], b2[1])
    ir1 = min(b1[2], b2[2])
    ic1 = min(b1[3], b2[3])
    if ir1 < ir0 or ic1 < ic0:
        return 0.0
    inter = float((ir1 - ir0 + 1) * (ic1 - ic0 + 1))
    a1 = float((b1[2] - b1[0] + 1) * (b1[3] - b1[1] + 1))
    a2 = float((b2[2] - b2[0] + 1) * (b2[3] - b2[1] + 1))
    denom = a1 + a2 - inter
    return inter / denom if denom > 0.0 else 0.0


def _lookup_region_stat(
    box: tuple[int, int, int, int],
    stats: Mapping[tuple[int, int, int, int], int],
) -> int:
    if box in stats:
        return int(stats[box])
    best_iou = 0.0
    best_val = 0
    sub_sum = 0
    for k, v in stats.items():
        iou = _box_iou(box, k)
        if iou >= 0.50 and iou > best_iou:
            best_iou = iou
            best_val = int(v)
        elif box[0] <= k[0] and k[2] <= box[2] and box[1] <= k[1] and k[3] <= box[3]:
            sub_sum += int(v)
    return best_val if best_val > 0 else sub_sum


def _sample_logical_panel_vars(
    mut_raw: np.ndarray,
    ref_raw: np.ndarray,
    mut_aligned: np.ndarray,
    ref_aligned: np.ndarray,
    mut_box: tuple[int, int, int, int],
    scale_mut: int,
    bg: int,
    mut_centers: list[list[tuple[int, int]]] | None = None,
) -> tuple[dict[str, int] | None, dict[str, int] | None, list[tuple[int, int, str]]]:
    """Extract <=64 compact discrete slot variables & global ``(gx, gy, var_key)`` anchors."""
    mh, mw = mut_raw.shape
    rh, rw = ref_raw.shape
    mr0, mc0, _, _ = mut_box
    slots: list[tuple[int, int, str]] = []
    sv: dict[str, int] = {}
    tv: dict[str, int] = {}

    if mut_aligned.shape[0] * mut_aligned.shape[1] <= 64 and mut_aligned.size > 0:
        for r_i in range(mut_aligned.shape[0]):
            for c_i in range(mut_aligned.shape[1]):
                k = f"v_{r_i}_{c_i}"
                sv[k] = int(mut_aligned[r_i, c_i])
                tv[k] = int(ref_aligned[r_i, c_i])
                if mut_centers is not None:
                    lr, lc = mut_centers[r_i][c_i]
                    gx, gy = mc0 + lc, mr0 + lr
                else:
                    gx = mc0 + c_i * scale_mut + scale_mut // 2
                    gy = mr0 + r_i * scale_mut + scale_mut // 2
                slots.append((int(gx), int(gy), k))
        return sv, tv, slots

    row_seps = [
        i for i in range(mh) if int(np.unique(mut_raw[i, :]).size) == 1 and int(mut_raw[i, 0]) != bg
    ]
    col_seps = [
        j for j in range(mw) if int(np.unique(mut_raw[:, j]).size) == 1 and int(mut_raw[0, j]) != bg
    ]
    rb = [-1, *row_seps, mh]
    cb = [-1, *col_seps, mw]
    r_spans = [(rb[i] + 1, rb[i + 1] - 1) for i in range(len(rb) - 1) if rb[i + 1] - rb[i] >= 3]
    c_spans = [(cb[j] + 1, cb[j + 1] - 1) for j in range(len(cb) - 1) if cb[j + 1] - cb[j] >= 3]
    if 2 <= len(r_spans) <= 8 and 2 <= len(c_spans) <= 8:
        nr, nc = len(r_spans), len(c_spans)
        for ri, (rs0, rs1) in enumerate(r_spans):
            mr_local = (rs0 + rs1) // 2
            rr_local = min(rh - 1, max(0, int(((ri + 0.5) * rh) / nr)))
            for ci, (cs0, cs1) in enumerate(c_spans):
                mc_local = (cs0 + cs1) // 2
                rc_local = min(rw - 1, max(0, int(((ci + 0.5) * rw) / nc)))
                k = f"v_{ri}_{ci}"
                sv[k] = int(mut_raw[mr_local, mc_local])
                tv[k] = int(ref_raw[rr_local, rc_local])
                slots.append((int(mc0 + mc_local), int(mr0 + mr_local), k))
        return sv, tv, slots

    for p in (8, 6, 5, 4, 3, 2):
        if 2 * p <= mh and 2 * p <= mw and (mh // p) <= 8 and (mw // p) <= 8:
            nr, nc = mh // p, mw // p
            for ri in range(nr):
                mr_local = min(mh - 1, ri * p + p // 2)
                rr_local = min(rh - 1, max(0, int(((ri + 0.5) * rh) / nr)))
                for ci in range(nc):
                    mc_local = min(mw - 1, ci * p + p // 2)
                    rc_local = min(rw - 1, max(0, int(((ci + 0.5) * rw) / nc)))
                    k = f"v_{ri}_{ci}"
                    sv[k] = int(mut_raw[mr_local, mc_local])
                    tv[k] = int(ref_raw[rr_local, rc_local])
                    slots.append((int(mc0 + mc_local), int(mr0 + mr_local), k))
            return sv, tv, slots

    return None, None, []


def _extract_lined_cell_grid(
    patch: np.ndarray, bg: int
) -> tuple[np.ndarray, list[list[tuple[int, int]]]] | None:
    """If *patch* has internal separator lines forming a regular tile grid, return sampled grid."""
    mh, mw = patch.shape
    row_seps = [
        i for i in range(mh) if int(np.unique(patch[i, :]).size) == 1 and int(patch[i, 0]) != bg
    ]
    col_seps = [
        j for j in range(mw) if int(np.unique(patch[:, j]).size) == 1 and int(patch[0, j]) != bg
    ]
    rb = [-1, *row_seps, mh]
    cb = [-1, *col_seps, mw]
    r_spans = [(rb[i] + 1, rb[i + 1] - 1) for i in range(len(rb) - 1) if rb[i + 1] - rb[i] >= 3]
    c_spans = [(cb[j] + 1, cb[j + 1] - 1) for j in range(len(cb) - 1) if cb[j + 1] - cb[j] >= 3]
    if not (2 <= len(r_spans) <= 8 and 2 <= len(c_spans) <= 8):
        return None
    nr, nc = len(r_spans), len(c_spans)
    grid_out = np.zeros((nr, nc), dtype=patch.dtype)
    centers: list[list[tuple[int, int]]] = []
    for ri, (rs0, rs1) in enumerate(r_spans):
        mr = (rs0 + rs1) // 2
        row_c: list[tuple[int, int]] = []
        for ci, (cs0, cs1) in enumerate(c_spans):
            mc = (cs0 + cs1) // 2
            grid_out[ri, ci] = patch[mr, mc]
            row_c.append((mr, mc))
        centers.append(row_c)
    return grid_out, centers


def _cluster_panel_grids(
    arr: np.ndarray,
    regions: Sequence[tuple[int, int, int, int, int]],
    bg: int,
) -> dict[tuple[int, int, int, int], tuple[np.ndarray, list[list[tuple[int, int]]]]]:
    """Cluster regular lattices of nearby small tiles into macro-panel cell grids."""
    small = [
        (r0, c0, r1, c1)
        for r0, c0, r1, c1, _ in regions
        if 3 <= (r1 - r0 + 1) <= 12 and 3 <= (c1 - c0 + 1) <= 12
    ]
    n = len(small)
    if n < 4:
        return {}
    visited = [False] * n
    out: dict[tuple[int, int, int, int], tuple[np.ndarray, list[list[tuple[int, int]]]]] = {}
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        comp = [small[i]]
        q: deque[int] = deque([i])
        ref_h = small[i][2] - small[i][0] + 1
        ref_w = small[i][3] - small[i][1] + 1
        while q:
            cur = q.popleft()
            ar0, ac0, ar1, ac1 = small[cur]
            for j in range(n):
                if visited[j]:
                    continue
                br0, bc0, br1, bc1 = small[j]
                bh, bw = br1 - br0 + 1, bc1 - bc0 + 1
                if abs(bh - ref_h) > 1 or abs(bw - ref_w) > 1:
                    continue
                gap_r = max(0, max(ar0, br0) - min(ar1, br1) - 1)
                gap_c = max(0, max(ac0, bc0) - min(ac1, bc1) - 1)
                same_band = (max(ar0, br0) <= min(ar1, br1) and gap_c <= 4) or (
                    max(ac0, bc0) <= min(ac1, bc1) and gap_r <= 4
                )
                if same_band:
                    visited[j] = True
                    comp.append(small[j])
                    q.append(j)
        if not (4 <= len(comp) <= 16):
            continue
        # Bin centers into distinct rows and columns to verify an R x C lattice
        row_clusters: list[list[tuple[int, int, int, int]]] = []
        for b in sorted(comp, key=lambda x: x[0]):
            cy = (b[0] + b[2]) / 2.0
            if row_clusters and abs(
                cy - (row_clusters[-1][0][0] + row_clusters[-1][0][2]) / 2.0
            ) <= max(2, ref_h // 2):
                row_clusters[-1].append(b)
            else:
                row_clusters.append([b])
        if not (2 <= len(row_clusters) <= 8):
            continue
        cols_per_row = {len(rc) for rc in row_clusters}
        if len(cols_per_row) != 1:
            continue
        nr = len(row_clusters)
        nc = next(iter(cols_per_row))
        if nc < 2 or nr * nc != len(comp):
            continue
        mr0 = min(b[0] for b in comp)
        mc0 = min(b[1] for b in comp)
        mr1 = max(b[2] for b in comp)
        mc1 = max(b[3] for b in comp)
        grid_out = np.zeros((nr, nc), dtype=arr.dtype)
        centers: list[list[tuple[int, int]]] = []
        for ri, row_boxes in enumerate(row_clusters):
            row_boxes.sort(key=lambda x: x[1])
            row_c: list[tuple[int, int]] = []
            for ci, (br0, bc0, br1, bc1) in enumerate(row_boxes):
                cy = (br0 + br1) // 2
                cx = (bc0 + bc1) // 2
                tile = arr[br0 : br1 + 1, bc0 : bc1 + 1]
                # Sample center pixel; if tile center equals bg, fall back to modal non-bg
                val = int(arr[cy, cx])
                if val == bg and tile.size > 0:
                    nz = tile[tile != bg]
                    if nz.size > 0:
                        vs, cs = np.unique(nz, return_counts=True)
                        val = int(vs[int(np.argmax(cs))])
                grid_out[ri, ci] = val
                row_c.append((int(cy - mr0), int(cx - mc0)))
            centers.append(row_c)
        out[(mr0, mc0, mr1, mc1)] = (grid_out, centers)
    return out


def _infer_panel_alignment_goal(
    arr: np.ndarray,
    regions: Sequence[tuple[int, int, int, int, int]],
    objs: Sequence[ObjectSpec],
    bg: int,
    region_mut_counts: Mapping[tuple[int, int, int, int], int],
    region_inert_counts: Mapping[tuple[int, int, int, int], int] | None = None,
    cached_pair: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] | None = None,
) -> tuple[
    int | None,
    dict[tuple[int, int], tuple[int, int, int, int]],
    tuple[int, int, int, int] | None,
    tuple[int, int, int, int] | None,
    dict[str, int] | None,
    dict[str, int] | None,
    list[tuple[int, int, str]],
]:
    """Compare equal-shape or integer-scaled composite panels and resolve mutability polarity."""
    if arr.ndim != 2 or arr.size == 0:
        return None, {}, None, None, None, None, []
    clustered = _cluster_panel_grids(arr, regions, bg)
    clustered_subs: set[tuple[int, int, int, int]] = set()
    if clustered:
        for cb in clustered:
            for r0, c0, r1, c1, _ in regions:
                if cb[0] <= r0 and r1 <= cb[2] and cb[1] <= c0 and c1 <= cb[3]:
                    clustered_subs.add((r0, c0, r1, c1))

    cands: list[tuple[int, int, int, int]] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()
    for cb in sorted(
        clustered.keys(),
        key=lambda b: ((b[2] - b[0] + 1) * (b[3] - b[1] + 1), b[0], b[1]),
        reverse=True,
    ):
        if cb not in seen_boxes:
            seen_boxes.add(cb)
            cands.append(cb)
    for r0, c0, r1, c1, _ in regions[:36]:
        b = (r0, c0, r1, c1)
        if b not in seen_boxes and b not in clustered_subs:
            seen_boxes.add(b)
            cands.append(b)
    if cached_pair is not None:
        H, W = arr.shape
        for cb in cached_pair:
            if 0 <= cb[0] <= cb[2] < H and 0 <= cb[1] <= cb[3] < W and cb not in seen_boxes:
                seen_boxes.add(cb)
                cands.append(cb)
    for o in objs:
        b = o.bounding_box
        hb, wb = b[2] - b[0] + 1, b[3] - b[1] + 1
        inside_existing = any(
            rb[0] <= b[0] and b[2] <= rb[2] and rb[1] <= b[1] and b[3] <= rb[3] for rb in cands
        )
        if (
            not inside_existing
            and hb >= 4
            and wb >= 4
            and (hb * wb) < (arr.size // 2)
            and b not in seen_boxes
        ):
            seen_boxes.add(b)
            cands.append(b)
            if len(cands) >= 18:
                break

    best_score = -1.0
    best_diff: int | None = None
    best_mismatches: dict[tuple[int, int], tuple[int, int, int, int]] = {}
    best_mutable: tuple[int, int, int, int] | None = None
    best_readonly: tuple[int, int, int, int] | None = None
    best_state_vars: dict[str, int] | None = None
    best_target_vars: dict[str, int] | None = None
    best_slots: list[tuple[int, int, str]] = []
    inert_map = region_inert_counts or {}

    for ia in range(len(cands)):
        ba = cands[ia]
        ha, wa = ba[2] - ba[0] + 1, ba[3] - ba[1] + 1
        pa_raw = arr[ba[0] : ba[2] + 1, ba[1] : ba[3] + 1]
        pal_a = {int(v) for v in np.unique(pa_raw) if int(v) != bg}
        if not pal_a:
            continue
        for ib in range(ia + 1, len(cands)):
            bb = cands[ib]
            if not (ba[2] < bb[0] or bb[2] < ba[0] or ba[3] < bb[1] or bb[3] < ba[1]):
                continue
            hb, wb = bb[2] - bb[0] + 1, bb[3] - bb[1] + 1
            pb_raw = arr[bb[0] : bb[2] + 1, bb[1] : bb[3] + 1]
            pal_b = {int(v) for v in np.unique(pb_raw) if int(v) != bg}
            if not pal_b:
                continue
            if (
                len(pal_a) < 2
                and len(pal_b) < 2
                and not (bool(np.any(pa_raw == bg)) or bool(np.any(pb_raw == bg)))
            ):
                continue

            scale_a = 1
            scale_b = 1
            centers_a: list[list[tuple[int, int]]] | None = None
            centers_b: list[list[tuple[int, int]]] | None = None
            cl_a = clustered.get(ba)
            cl_b = clustered.get(bb)
            if cl_a is not None and cl_b is not None:
                pa, centers_a = cl_a
                pb, centers_b = cl_b
                if pa.shape != pb.shape:
                    continue
            elif cl_a is not None:
                pa, centers_a = cl_a
                lg_b = _extract_lined_cell_grid(pb_raw, bg)
                if lg_b is not None and lg_b[0].shape == pa.shape:
                    pb, centers_b = lg_b
                elif (
                    hb % pa.shape[0] == 0
                    and wb % pa.shape[1] == 0
                    and (hb // pa.shape[0]) == (wb // pa.shape[1])
                    and (hb // pa.shape[0]) in (1, 2, 3, 4)
                ):
                    scale_b = hb // pa.shape[0]
                    pb = _downsample_block_mode(pb_raw, scale_b) if scale_b > 1 else pb_raw
                else:
                    continue
            elif cl_b is not None:
                pb, centers_b = cl_b
                lg_a = _extract_lined_cell_grid(pa_raw, bg)
                if lg_a is not None and lg_a[0].shape == pb.shape:
                    pa, centers_a = lg_a
                elif (
                    ha % pb.shape[0] == 0
                    and wa % pb.shape[1] == 0
                    and (ha // pb.shape[0]) == (wa // pb.shape[1])
                    and (ha // pb.shape[0]) in (1, 2, 3, 4)
                ):
                    scale_a = ha // pb.shape[0]
                    pa = _downsample_block_mode(pa_raw, scale_a) if scale_a > 1 else pa_raw
                else:
                    continue
            elif (ha, wa) == (hb, wb):
                lg_a = _extract_lined_cell_grid(pa_raw, bg)
                lg_b = _extract_lined_cell_grid(pb_raw, bg)
                if lg_a is not None and lg_b is not None and lg_a[0].shape == lg_b[0].shape:
                    pa, centers_a = lg_a
                    pb, centers_b = lg_b
                else:
                    pa, pb = pa_raw, pb_raw
            elif (
                ha > 0
                and wa > 0
                and hb % ha == 0
                and wb % wa == 0
                and (hb // ha) == (wb // wa)
                and (hb // ha) in (2, 3, 4)
            ):
                scale_b = hb // ha
                pa, pb = pa_raw, _downsample_block_mode(pb_raw, scale_b)
            elif (
                hb > 0
                and wb > 0
                and ha % hb == 0
                and wa % wb == 0
                and (ha // hb) == (wa // wb)
                and (ha // hb) in (2, 3, 4)
            ):
                scale_a = ha // hb
                pa, pb = _downsample_block_mode(pa_raw, scale_a), pb_raw
            else:
                matched_lined = False
                lg_a = _extract_lined_cell_grid(pa_raw, bg)
                if lg_a is not None:
                    ga, ca = lg_a
                    nr, nc = ga.shape
                    if (
                        hb % nr == 0
                        and wb % nc == 0
                        and (hb // nr) == (wb // nc)
                        and (hb // nr) in (1, 2, 3, 4)
                    ):
                        sb = hb // nr
                        pa = ga
                        pb = _downsample_block_mode(pb_raw, sb) if sb > 1 else pb_raw
                        scale_b = sb
                        centers_a = ca
                        matched_lined = True
                if not matched_lined:
                    lg_b = _extract_lined_cell_grid(pb_raw, bg)
                    if lg_b is not None:
                        gb, cb = lg_b
                        nr, nc = gb.shape
                        if (
                            ha % nr == 0
                            and wa % nc == 0
                            and (ha // nr) == (wa // nc)
                            and (ha // nr) in (1, 2, 3, 4)
                        ):
                            sa = ha // nr
                            pa = _downsample_block_mode(pa_raw, sa) if sa > 1 else pa_raw
                            pb = gb
                            scale_a = sa
                            centers_b = cb
                            matched_lined = True
                if not matched_lined:
                    continue

            fg_a = pa != bg
            fg_b = pb != bg
            union = int(np.sum(fg_a | fg_b))
            if union == 0:
                continue
            struct_inter = int(np.sum(fg_a & fg_b))
            color_diff = int(np.sum(pa != pb))
            if color_diff == 0:
                continue
            pal_pa = {int(v) for v in np.unique(pa) if int(v) != bg}
            pal_pb = {int(v) for v in np.unique(pb) if int(v) != bg}
            shared_colors = len(pal_pa & pal_pb)
            struct_iou = struct_inter / float(union)
            if shared_colors == 0 and struct_iou < 0.20:
                continue
            mut_a = _lookup_region_stat(ba, region_mut_counts)
            mut_b = _lookup_region_stat(bb, region_mut_counts)
            in_a = _lookup_region_stat(ba, inert_map)
            in_b = _lookup_region_stat(bb, inert_map)
            grid_bonus = 0.45 if (centers_a is not None or centers_b is not None) else 0.0
            lined_cluster_bonus = (
                0.08
                if (
                    (cl_a is None) != (cl_b is None)
                    and (centers_a is not None or centers_b is not None)
                )
                else 0.0
            )
            cached_bonus = (
                0.35 if (cached_pair is not None and {ba, bb} == set(cached_pair)) else 0.0
            )
            polarity_bonus = (
                0.55
                if mut_a != mut_b
                else (0.25 if ((in_a >= 2 and in_b == 0) or (in_b >= 2 and in_a == 0)) else 0.0)
            )
            pair_score = (
                struct_iou
                + 0.15 * float(shared_colors)
                + grid_bonus
                + lined_cluster_bonus
                + cached_bonus
                + polarity_bonus
            )
            if pair_score > best_score:
                best_score = pair_score
                best_diff = color_diff
                diff_mask = pa != pb
                d_pts = np.argwhere(diff_mask)

                mutable_box: tuple[int, int, int, int] | None = None
                readonly_box: tuple[int, int, int, int] | None = None
                if mut_a > mut_b or (in_b >= 2 and in_a == 0):
                    mutable_box, readonly_box = ba, bb
                elif mut_b > mut_a or (in_a >= 2 and in_b == 0):
                    mutable_box, readonly_box = bb, ba

                m_pts: dict[tuple[int, int], tuple[int, int, int, int]] = {}
                if mutable_box != bb:
                    for dr, dc in d_pts.tolist()[:32]:
                        if centers_a is not None:
                            lr, lc = centers_a[int(dr)][int(dc)]
                            gx, gy = ba[1] + lc, ba[0] + lr
                        else:
                            gx = ba[1] + int(dc) * scale_a + scale_a // 2
                            gy = ba[0] + int(dr) * scale_a + scale_a // 2
                        m_pts[(gx, gy)] = ba
                if mutable_box != ba:
                    for dr, dc in d_pts.tolist()[:32]:
                        if centers_b is not None:
                            lr, lc = centers_b[int(dr)][int(dc)]
                            gx, gy = bb[1] + lc, bb[0] + lr
                        else:
                            gx = bb[1] + int(dc) * scale_b + scale_b // 2
                            gy = bb[0] + int(dr) * scale_b + scale_b // 2
                        m_pts[(gx, gy)] = bb
                best_mismatches = m_pts
                best_mutable = mutable_box
                best_readonly = readonly_box
                slot_box = mutable_box
                if slot_box is None:
                    if (hb * wb) > (ha * wa):
                        slot_box = bb
                    elif (ha * wa) > (hb * wb):
                        slot_box = ba
                if slot_box is not None:
                    is_a = slot_box == ba
                    sv, tv, slots = _sample_logical_panel_vars(
                        pa_raw if is_a else pb_raw,
                        pb_raw if is_a else pa_raw,
                        pa if is_a else pb,
                        pb if is_a else pa,
                        slot_box,
                        scale_a if is_a else scale_b,
                        bg,
                        mut_centers=centers_a if is_a else centers_b,
                    )
                    best_state_vars = sv
                    best_target_vars = tv
                    best_slots = slots
                else:
                    best_state_vars = None
                    best_target_vars = None
                    best_slots = []

    return (
        best_diff,
        best_mismatches,
        best_mutable,
        best_readonly,
        best_state_vars,
        best_target_vars,
        best_slots,
    )


class ARCPerceptionAdapter:
    """Plugin sensory lifter converting ARC 2D grids into domain-blind SymbolicObservations."""

    def __init__(self) -> None:
        self._prev_centroids: dict[str, dict[int, tuple[int, int]]] = {}
        self._mover_feature: dict[str, int] = {}
        self._prev_grid: dict[str, np.ndarray] = {}
        self._mover_pos_px: dict[str, tuple[int, int]] = {}
        self._mover_bbox_px: dict[str, tuple[int, int, int, int]] = {}
        self._mover_palette: dict[str, set[int]] = {}
        self._observed_stride: dict[str, int] = {}
        self._applied_unit: dict[str, int] = {}
        self._inert_click_counts: dict[str, dict[int, int]] = {}
        self._inert_click_coords: dict[str, set[tuple[int, int]]] = {}
        self._inert_class_misses: dict[str, dict[tuple[int, int, int, int], int]] = {}
        self._productive_classes: dict[str, set[tuple[int, int, int, int]]] = {}
        self._productive_click_coords: dict[str, deque[tuple[int, int]]] = {}
        self._prev_region_crops: dict[str, dict[tuple[int, int, int, int], bytes]] = {}
        self._region_mut_counts: dict[str, dict[tuple[int, int, int, int], int]] = {}
        self._region_inert_counts: dict[str, dict[tuple[int, int, int, int], int]] = {}
        self._border_drift_counts: dict[str, dict[str, int]] = {}
        self._active_hud_strips: dict[str, set[str]] = {}
        self._last_low_ego: dict[str, tuple[int, int]] = {}
        self._last_low_arr: dict[str, np.ndarray] = {}
        self._dir_delta_obs: dict[str, dict[int, tuple[int, int]]] = {}
        self._learned_barriers: dict[str, set[tuple[int, int]]] = {}
        self._walked_colors: dict[str, set[int]] = {}
        self._blocked_color_counts: dict[str, dict[int, int]] = {}
        self._cached_panel_pair: dict[
            str, tuple[tuple[int, int, int, int], tuple[int, int, int, int]]
        ] = {}

    def clear_level_transient_state(self, context_id: str) -> None:
        """Reset transient click/mover state on level transition while keeping learned stride."""
        self._inert_click_counts.pop(context_id, None)
        self._inert_click_coords.pop(context_id, None)
        self._inert_class_misses.pop(context_id, None)
        self._productive_classes.pop(context_id, None)
        self._productive_click_coords.pop(context_id, None)
        self._prev_region_crops.pop(context_id, None)
        self._region_mut_counts.pop(context_id, None)
        self._region_inert_counts.pop(context_id, None)
        self._border_drift_counts.pop(context_id, None)
        self._active_hud_strips.pop(context_id, None)
        self._mover_pos_px.pop(context_id, None)
        self._mover_bbox_px.pop(context_id, None)
        self._mover_palette.pop(context_id, None)
        self._applied_unit.pop(context_id, None)
        self._prev_grid.pop(context_id, None)
        self._prev_centroids.pop(context_id, None)
        self._last_low_ego.pop(context_id, None)
        self._last_low_arr.pop(context_id, None)
        self._learned_barriers.pop(context_id, None)
        self._walked_colors.pop(context_id, None)
        self._blocked_color_counts.pop(context_id, None)
        self._cached_panel_pair.pop(context_id, None)

    def lift_percept(
        self, raw_observation: Any, context: Any = None, **kwargs: Any
    ) -> list[ObjectSpec]:
        arr = np.asarray(raw_observation, dtype=int)
        if arr.ndim == 3 and arr.shape[0] > 0:
            arr = arr[-1]
        bg, wall_val, has_wall = _infer_bg_and_wall(arr)
        return _extract_components(arr, bg, skip_val=wall_val if has_wall else None)

    def _estimate_goal_distance(
        self, arr: np.ndarray, objs: list[ObjectSpec], context_id: str
    ) -> float | None:
        """Estimate scalar progress metric purely inside plugin without core spatial assumptions."""
        if len(objs) < 2 or arr.ndim != 2 or arr.size == 0:
            return None
        max_entity_cells = max(4, arr.size // 4)
        cur_cents: dict[int, tuple[int, int]] = {}
        for o in objs:
            if o.size <= max_entity_cells and o.feature not in cur_cents:
                cur_cents[o.feature] = o.centroid

        prev_cents = self._prev_centroids.get(context_id, {})
        if self._mover_feature.get(context_id) not in cur_cents:
            for feat, cent in cur_cents.items():
                prev = prev_cents.get(feat)
                if prev is not None and prev != cent:
                    self._mover_feature[context_id] = feat
                    break
        if cur_cents:
            self._prev_centroids[context_id] = cur_cents

        mover_feat = self._mover_feature.get(context_id)
        mover = next((o for o in objs if o.feature == mover_feat), None)
        if mover is None:
            mover = objs[0]
        targets = [
            o
            for o in objs
            if o is not mover
            and o.feature != mover.feature
            and o.size <= max(mover.size * 4, arr.size // 8)
        ]
        if not targets:
            targets = [o for o in objs if o is not mover]
        if not targets:
            return None
        mr, mc = mover.centroid
        return float(min(abs(mr - t.centroid[0]) + abs(mc - t.centroid[1]) for t in targets))

    def _update_diff_kinematics(
        self,
        arr: np.ndarray,
        *,
        bg: int,
        wall_val: int,
        has_wall: bool,
        context_id: str,
        metadata: dict[str, Any] | None,
    ) -> tuple[bool, tuple[int, int] | None]:
        """Detect foreground sprite motion & HUD-only diffs between consecutive frames."""
        H, W = arr.shape
        prev = self._prev_grid.get(context_id)
        self._prev_grid[context_id] = arr.copy()

        diff = (arr != prev) if (prev is not None and prev.shape == arr.shape) else None
        n_diff = int(diff.sum()) if diff is not None else 0
        interior_diff = (
            int(diff[3:-3, 3:-3].sum()) if (diff is not None and H >= 24 and W >= 24) else n_diff
        )

        # Detect monotonic border HUD countdown/budget strips across consecutive frames
        if diff is not None and H >= 24 and W >= 24:
            strip_diffs = {
                "top": int(diff[:3, :].sum()),
                "bottom": int(diff[-3:, :].sum()),
                "left": int(diff[:, :3].sum()),
                "right": int(diff[:, -3:].sum()),
            }
            d_cnts = self._border_drift_counts.setdefault(context_id, {})
            hud_set = self._active_hud_strips.setdefault(context_id, set())
            for s_name, s_val in strip_diffs.items():
                if 1 <= s_val <= 6:
                    d_cnts[s_name] = d_cnts.get(s_name, 0) + 1
                    if d_cnts[s_name] >= 2 or (interior_diff == 0 and s_val <= 4):
                        hud_set.add(s_name)

        # Class-level & coordinate-level click outcome attribution for action_id=6
        if metadata:
            last_aid = metadata.get("last_action_id")
            last_prm = metadata.get("last_action_params") or metadata.get("rejected_action_params")
            is_click_feedback = (
                (last_aid == 6 or bool(metadata.get("rejected_action_params")))
                and isinstance(last_prm, dict)
                and "x" in last_prm
                and "y" in last_prm
            )
            if is_click_feedback:
                rx, ry = int(last_prm["x"]), int(last_prm["y"])
                if 0 <= ry < H and 0 <= rx < W:
                    ref_grid = prev if (prev is not None and prev.shape == arr.shape) else arr
                    val_px = int(ref_grid[ry, rx])
                    sr = min(2, (3 * ry) // max(1, H))
                    sc = min(2, (3 * rx) // max(1, W))
                    cls_key = (val_px, sr, sc, 0)
                    rejected_hint = bool(metadata.get("actuation_rejected")) or (
                        diff is not None and interior_diff == 0
                    )
                    p_q = self._productive_click_coords.get(context_id)
                    if rejected_hint or last_aid is None:
                        if not (p_q and (rx, ry) in p_q):
                            self._inert_click_coords.setdefault(context_id, set()).add((rx, ry))
                        cnts_c = self._inert_click_counts.setdefault(context_id, {})
                        cnts_c[val_px] = cnts_c.get(val_px, 0) + 1
                        cls_misses = self._inert_class_misses.setdefault(context_id, {})
                        cls_misses[cls_key] = cls_misses.get(cls_key, 0) + 1
                        in_cnts = self._region_inert_counts.setdefault(context_id, {})
                        for r_box in list(self._prev_region_crops.get(context_id, {}).keys()):
                            if r_box[0] <= ry <= r_box[2] and r_box[1] <= rx <= r_box[3]:
                                in_cnts[r_box] = in_cnts.get(r_box, 0) + 1
                    elif interior_diff > 0:
                        dead_set = self._inert_click_coords.get(context_id)
                        if dead_set is not None:
                            dead_set.discard((rx, ry))
                        self._productive_classes.setdefault(context_id, set()).add(cls_key)
                        if p_q is None:
                            p_q = deque(maxlen=32)
                            self._productive_click_coords[context_id] = p_q
                        p_q.append((rx, ry))
                        cls_misses = self._inert_class_misses.setdefault(context_id, {})
                        cls_misses[cls_key] = 0

        if H < 24 or W < 24:
            return False, None
        if metadata and metadata.get("is_terminal_frame"):
            self._prev_grid.pop(context_id, None)
            self._last_low_ego.pop(context_id, None)
            self._last_low_arr.pop(context_id, None)
            return False, None

        if diff is None or prev is None:
            return False, None
        if n_diff == 0:
            return True, None

        # Ignore tiny edge HUD counter flickers (<= 6 edge px) when interior playfield didn't change
        if interior_diff == 0 and n_diff <= 6:
            return True, None

        fg_now = (diff & (arr != bg)).copy()
        fg_old = (diff & (prev != bg)).copy()
        if has_wall:
            fg_now = fg_now & (arr != wall_val)
            fg_old = fg_old & (prev != wall_val)
        fg_now[:3, :] = False
        fg_now[-3:, :] = False
        fg_now[:, :3] = False
        fg_now[:, -3:] = False
        fg_old[:3, :] = False
        fg_old[-3:, :] = False
        fg_old[:, :3] = False
        fg_old[:, -3:] = False

        pts_new = np.argwhere(fg_now)
        pts_old = np.argwhere(fg_old)
        # Only track pure sprite translation when one composite blob moved axially
        n_new, n_old = len(pts_new), len(pts_old)
        if 4 <= n_new <= 200 and 4 <= n_old <= 200 and max(n_new, n_old) <= 2.5 * min(n_new, n_old):
            span_new_h = int(pts_new[:, 0].max() - pts_new[:, 0].min())
            span_new_w = int(pts_new[:, 1].max() - pts_new[:, 1].min())
            span_old_h = int(pts_old[:, 0].max() - pts_old[:, 0].min())
            span_old_w = int(pts_old[:, 1].max() - pts_old[:, 1].min())
            span_new = max(span_new_h, span_new_w)
            span_old = max(span_old_h, span_old_w)
            min_dim_ok = min(span_new_h, span_new_w) <= 24 and min(span_old_h, span_old_w) <= 24
            if span_new <= 36 and span_old <= 36 and min_dim_ok:
                prev_pal = self._mover_palette.get(context_id)
                fg_m_now = fg_now
                fg_m_old = fg_old
                if prev_pal:
                    cand_now = fg_now & np.isin(arr, list(prev_pal))
                    cand_old = fg_old & np.isin(prev, list(prev_pal))
                    if int(cand_now.sum()) >= 4 and int(cand_old.sum()) >= 4:
                        fg_m_now = cand_now
                        fg_m_old = cand_old
                pts_m_new = np.argwhere(fg_m_now)
                pts_m_old = np.argwhere(fg_m_old)
                min_r, max_r = int(pts_m_new[:, 0].min()), int(pts_m_new[:, 0].max())
                min_c, max_c = int(pts_m_new[:, 1].min()), int(pts_m_new[:, 1].max())
                nr = int(round(float(pts_m_new[:, 0].mean())))
                nc = int(round(float(pts_m_new[:, 1].mean())))
                or_ = int(round(float(pts_m_old[:, 0].mean())))
                oc = int(round(float(pts_m_old[:, 1].mean())))
                dr, dc = nr - or_, nc - oc
                step_span = max(abs(dr), abs(dc))
                if 2 <= step_span <= 32 and (dr == 0 or dc == 0):
                    self._observed_stride[context_id] = step_span
                    self._mover_pos_px[context_id] = (nr, nc)
                    self._mover_bbox_px[context_id] = (min_r, min_c, max_r, max_c)
                    vals_m, cnts_m = np.unique(arr[fg_m_now], return_counts=True)
                    self._mover_palette[context_id] = {int(v) for v in vals_m.tolist()}
                    self._mover_feature[context_id] = int(vals_m[int(np.argmax(cnts_m))])
                    return False, (nr, nc)
        return False, None

    def lift_to_symbolic_observation(
        self,
        grid: np.ndarray,
        available_actions: list[int],
        *,
        context_id: str = "default",
        metadata: dict[str, Any] | None = None,
    ) -> SymbolicObservation:
        """Lift a 2D ARC grid strictly inside the plugin into Core `SymbolicObservation`."""
        arr = np.asarray(grid, dtype=int)
        if arr.ndim == 3 and arr.shape[0] > 0:
            arr = arr[-1]
        H, W = arr.shape if arr.ndim == 2 else (0, 0)
        bg, wall_val, has_wall = _infer_bg_and_wall(arr)
        hud_only_rejected, cur_moved_px = self._update_diff_kinematics(
            arr,
            bg=bg,
            wall_val=wall_val,
            has_wall=has_wall,
            context_id=context_id,
            metadata=metadata,
        )
        objs = _extract_components(arr, bg, skip_val=wall_val if has_wall else None)
        active_hud = self._active_hud_strips.get(context_id, set())
        if objs and (active_hud or (H >= 48 and W >= 48)):
            # Exclude 3px HUD strips along outer perimeter so counter toggles never pollute board facts
            interior_objs = [
                o
                for o in objs
                if not (
                    o.bounding_box[2] < 3
                    or o.bounding_box[0] >= H - 3
                    or o.bounding_box[3] < 3
                    or o.bounding_box[1] >= W - 3
                )
            ]
            if interior_objs:
                objs = interior_objs
        sig = grid_state_digest(arr)
        resource_strip_val: int | None = None
        if active_hud and arr.ndim == 2 and H >= 24 and W >= 24:
            hud_mask = np.zeros((H, W), dtype=bool)
            if "top" in active_hud:
                hud_mask[:3, :] = True
            if "bottom" in active_hud:
                hud_mask[-3:, :] = True
            if "left" in active_hud:
                hud_mask[:, :3] = True
            if "right" in active_hud:
                hud_mask[:, -3:] = True
            resource_strip_val = int(np.sum((arr != bg) & hud_mask))
        has_directional = any(int(a) in (1, 2, 3, 4) for a in available_actions)
        g_dist = self._estimate_goal_distance(arr, objs, context_id) if has_directional else None

        compact = [o for o in objs if o.size <= max(4, arr.size // 8)]
        # Infer uniform sprite stride; ignore 1px border/noise specks on 24x24+ frames
        unit = 1
        if (
            context_id in self._observed_stride
            and min(H, W) >= 2 * self._observed_stride[context_id]
        ):
            unit = max(1, self._observed_stride[context_id])
        elif compact:
            large_frame = H >= 24 and W >= 24
            dims = [
                min(
                    max(1, o.bounding_box[2] - o.bounding_box[0] + 1),
                    max(1, o.bounding_box[3] - o.bounding_box[1] + 1),
                )
                for o in compact
                if not (large_frame and (o.bounding_box[0] < 3 or o.bounding_box[2] >= H - 3))
            ]
            non1 = [d for d in dims if 2 <= d <= 12]
            if large_frame and non1:
                g = non1[0]
                for d in non1[1:]:
                    g = math.gcd(g, d)
                unit = g if g >= 2 else Counter(non1).most_common(1)[0][0]
            elif dims:
                unit = max(1, min(dims))

        prev_unit = self._applied_unit.get(context_id)
        stride_recalibrated = prev_unit is not None and unit != prev_unit
        self._applied_unit[context_id] = unit

        if unit > 1 and cur_moved_px is not None and arr.ndim == 2:
            off_r = cur_moved_px[0] % unit
            off_c = cur_moved_px[1] % unit
        else:
            off_r = unit // 2
            off_c = unit // 2

        low_arr = arr[off_r::unit, off_c::unit] if unit > 1 and arr.ndim == 2 else arr
        lH, lW = low_arr.shape if low_arr.ndim == 2 else (0, 0)

        # Refine wall/bg if low_arr still reveals a solid border on smaller frames
        if not has_wall and lH >= 3 and lW >= 3 and not (H >= 24 and W >= 24):
            border = np.concatenate([low_arr[0, :], low_arr[-1, :], low_arr[:, 0], low_arr[:, -1]])
            w_cand = Counter(int(v) for v in border.tolist()).most_common(1)[0][0]
            if w_cand != bg and int(np.sum(low_arr == w_cand)) > max(6, lH):
                wall_val = w_cand
                has_wall = True
        if has_wall:
            compact = [o for o in compact if o.feature != wall_val]
            objs = [o for o in objs if o.feature != wall_val] or objs

        color_counts: dict[str, int] = {}
        for o in objs:
            key = f"feat_{o.feature}_count"
            color_counts[key] = color_counts.get(key, 0) + 1

        singletons = [o for o in compact if color_counts.get(f"feat_{o.feature}_count", 0) == 1]
        mover_feat = self._mover_feature.get(context_id) if has_directional else None
        last_mpos = self._mover_pos_px.get(context_id) if has_directional else None
        mover_obj = (
            next((o for o in singletons if o.feature == mover_feat), None)
            if has_directional and mover_feat is not None
            else None
        )
        if has_directional and mover_obj is None and cur_moved_px is not None:
            mover_obj = min(
                compact,
                key=lambda o: (
                    abs(o.centroid[0] - cur_moved_px[0]) + abs(o.centroid[1] - cur_moved_px[1])
                ),
                default=None,
            )
        if (
            has_directional
            and mover_obj is None
            and mover_feat is not None
            and last_mpos is not None
        ):
            same_feat = [o for o in compact if o.feature == mover_feat]
            if same_feat:
                mover_obj = min(
                    same_feat,
                    key=lambda o: (
                        abs(o.centroid[0] - last_mpos[0]) + abs(o.centroid[1] - last_mpos[1])
                    ),
                )
        if has_directional and mover_obj is None and singletons and last_mpos is None:
            mover_obj = singletons[0]

        if not has_directional:
            mr, mc = None, None
        elif cur_moved_px is not None:
            mr, mc = int(cur_moved_px[0] // unit), int(cur_moved_px[1] // unit)
        elif mover_obj is not None:
            mr, mc = int(mover_obj.centroid[0] // unit), int(mover_obj.centroid[1] // unit)
        elif last_mpos is not None:
            mr, mc = int(last_mpos[0] // unit), int(last_mpos[1] // unit)
        else:
            mr, mc = None, None
        if mover_obj is not None and has_directional and cur_moved_px is None:
            self._mover_pos_px[context_id] = mover_obj.centroid
        if mr is not None and mc is not None and lH > 0 and lW > 0:
            mr = max(0, min(lH - 1, mr))
            mc = max(0, min(lW - 1, mc))

        barrier_cells: set[tuple[int, int]] = set()
        if has_wall and lH > 0 and lW > 0:
            b_pts = np.argwhere(low_arr == wall_val)
            barrier_cells = {(int(p[0]), int(p[1])) for p in b_pts}

        # Empirical directional barrier & walkable-material learning from observed moves
        if has_directional and mr is not None and mc is not None and lH > 0 and lW > 0:
            prev_ego_l = self._last_low_ego.get(context_id)
            prev_low_l = self._last_low_arr.get(context_id)
            last_aid = metadata.get("last_action_id") if metadata else None
            if (
                prev_ego_l is not None
                and prev_low_l is not None
                and prev_low_l.shape == (lH, lW)
                and last_aid in (1, 2, 3, 4)
            ):
                dr_l, dc_l = mr - prev_ego_l[0], mc - prev_ego_l[1]
                if not hud_only_rejected and (dr_l, dc_l) != (0, 0):
                    if max(abs(dr_l), abs(dc_l)) <= 2 and (dr_l == 0 or dc_l == 0):
                        self._dir_delta_obs.setdefault(context_id, {})[int(last_aid)] = (
                            1 if dr_l > 0 else (-1 if dr_l < 0 else 0),
                            1 if dc_l > 0 else (-1 if dc_l < 0 else 0),
                        )
                    self._walked_colors.setdefault(context_id, set()).add(int(prev_low_l[mr, mc]))
                elif hud_only_rejected or (dr_l, dc_l) == (0, 0):
                    known_d = self._dir_delta_obs.get(context_id, {}).get(int(last_aid))
                    if known_d is not None:
                        br, bc = prev_ego_l[0] + known_d[0], prev_ego_l[1] + known_d[1]
                        if 0 <= br < lH and 0 <= bc < lW:
                            self._learned_barriers.setdefault(context_id, set()).add((br, bc))
                            b_col = int(low_arr[br, bc])
                            if b_col != bg:
                                b_cnts = self._blocked_color_counts.setdefault(context_id, {})
                                b_cnts[b_col] = b_cnts.get(b_col, 0) + 1
            if not (metadata and metadata.get("is_terminal_frame")):
                self._last_low_ego[context_id] = (mr, mc)
                self._last_low_arr[context_id] = low_arr.copy()

        learned_pts = self._learned_barriers.get(context_id)
        if learned_pts:
            barrier_cells.update(
                (br, bc) for br, bc in learned_pts if 0 <= br < lH and 0 <= bc < lW
            )
        walked_cols = self._walked_colors.get(context_id, set())
        blocked_cols = self._blocked_color_counts.get(context_id, {})
        for b_col, b_hits in blocked_cols.items():
            if (
                b_hits >= 2
                and b_col not in walked_cols
                and b_col != bg
                and color_counts.get(f"feat_{b_col}_count", 0) >= 2
            ):
                for p in np.argwhere(low_arr == b_col):
                    barrier_cells.add((int(p[0]), int(p[1])))

        bfs_dist: dict[tuple[int, int], int] = {}
        if mr is not None and mc is not None and 0 <= mr < lH and 0 <= mc < lW:
            raw_low = low_arr.tolist()
            bg_int = int(bg)
            walkable_set = {bg_int, *walked_cols}
            bfs_dist[(mr, mc)] = 0
            bq: deque[tuple[int, int]] = deque([(mr, mc)])
            while bq:
                cr, cc = bq.popleft()
                cd = bfs_dist[(cr, cc)]
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if not (0 <= nr < lH and 0 <= nc < lW) or (nr, nc) in bfs_dist:
                        continue
                    if (nr, nc) in barrier_cells:
                        continue
                    if int(raw_low[nr][nc]) in walkable_set:
                        bfs_dist[(nr, nc)] = cd + 1
                        bq.append((nr, nc))

        entities_meta: list[dict[str, Any]] = []
        reach_count = 0
        sep_count = 0
        # Sample diverse components across colors instead of saturating on one repeated color
        by_feat: dict[int, list[ObjectSpec]] = {}
        for o in compact:
            by_feat.setdefault(o.feature, []).append(o)
        diverse_compact: list[ObjectSpec] = []
        feat_keys = list(by_feat.keys())
        max_len = max((len(v) for v in by_feat.values()), default=0)
        for idx_i in range(max_len):
            for fk in feat_keys:
                if idx_i < len(by_feat[fk]):
                    diverse_compact.append(by_feat[fk][idx_i])
                    if len(diverse_compact) >= 32:
                        break
            if len(diverse_compact) >= 32:
                break

        active_mover_bbox = self._mover_bbox_px.get(context_id) if has_directional else None
        mover_pal = self._mover_palette.get(context_id, set()) if has_directional else set()
        for o in diverse_compact:
            if mover_obj is not None and o is mover_obj:
                continue
            if active_mover_bbox is not None and (mover_obj is None or o.feature in mover_pal):
                ab_r0, ab_c0, ab_r1, ab_c1 = active_mover_bbox
                if (ab_r0 - 1) <= o.centroid[0] <= (ab_r1 + 1) and (ab_c0 - 1) <= o.centroid[1] <= (
                    ab_c1 + 1
                ):
                    continue
            er = max(0, min(lH - 1, int(o.centroid[0] // unit))) if lH > 0 else 0
            ec = max(0, min(lW - 1, int(o.centroid[1] // unit))) if lW > 0 else 0
            if (
                unit >= 2
                and mr is not None
                and mc is not None
                and abs(er - mr) <= 0
                and abs(ec - mc) <= 0
            ):
                continue
            if lH >= 24 and (er < 3 or er >= lH - 3):
                continue
            bh = max(1, (o.bounding_box[2] - o.bounding_box[0]) // unit + 1)
            bw = max(1, (o.bounding_box[3] - o.bounding_box[1]) // unit + 1)
            if unit == 1:
                low_cells = o.cells[:64]
            else:
                low_cells = sorted(
                    {
                        (
                            max(0, min(lH - 1, int(cr // unit))),
                            max(0, min(lW - 1, int(cc // unit))),
                        )
                        for cr, cc in o.cells
                    }
                )[:64]
            if not low_cells:
                low_cells = [(er, ec)]
            adj_dists = [
                bfs_dist[(lr + dr, lc + dc)] + 1
                for lr, lc in low_cells
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if (lr + dr, lc + dc) in bfs_dist
            ]
            reachable = bool(adj_dists)
            if reachable:
                reach_count += 1
            else:
                sep_count += 1
            cnt = color_counts.get(f"feat_{o.feature}_count", 1)
            entities_meta.append(
                {
                    "feat": int(o.feature),
                    "pos": (er, ec),
                    "cells": low_cells,
                    "size": int(max(1, o.size // (unit * unit))),
                    "shape": (bh, bw),
                    "count": int(cnt),
                    "reachable": reachable,
                    "geo_dist": min(adj_dists) if adj_dists else None,
                    "paired": cnt == 2,
                }
            )

        def _cell_tok(rr: int, cc: int) -> int:
            if not (0 <= rr < lH and 0 <= cc < lW):
                return -1
            val = int(low_arr[rr, cc])
            if has_wall and val == wall_val:
                return -1
            return 0 if val == bg else val

        facts: dict[str, Any] = {
            "state_hex": sig.hex()[:12],
            "entity_count": len(objs),
            "reach_count": reach_count,
            "sep_count": sep_count,
            "shape": f"{arr.shape[0]}x{arr.shape[1]}" if arr.ndim == 2 else str(arr.shape),
            **color_counts,
        }
        if resource_strip_val is not None:
            facts["resource_strip"] = resource_strip_val
        if mr is not None and mc is not None:
            facts["ego_r"] = mr
            facts["ego_c"] = mc
            for lbl, (dr, dc) in (("u", (-1, 0)), ("d", (1, 0)), ("l", (0, -1)), ("r", (0, 1))):
                facts[f"nbr_{lbl}"] = _cell_tok(mr + dr, mc + dc)
                facts[f"nbr2_{lbl}"] = _cell_tok(mr + 2 * dr, mc + 2 * dc)
        if active_mover_bbox is not None and arr.ndim == 2:
            ab_r0, ab_c0, ab_r1, ab_c1 = active_mover_bbox
            patch_crop = arr[
                max(0, ab_r0) : min(H, ab_r1 + 1),
                max(0, ab_c0) : min(W, ab_c1 + 1),
            ]
            if patch_crop.size > 0:
                facts["avatar_patch_sig"] = hashlib.blake2b(
                    np.ascontiguousarray(patch_crop, dtype=np.int32).tobytes(), digest_size=4
                ).hexdigest()
        for o in singletons[:8]:
            facts[f"ent_{o.feature}_r"] = int(o.centroid[0] // unit)
            facts[f"ent_{o.feature}_c"] = int(o.centroid[1] // unit)
        if objs:
            primary = objs[0]
            facts["smallest_feat"] = int(primary.feature)
            facts["smallest_anchor"] = f"{primary.centroid[0]},{primary.centroid[1]}"

        # Segment multi-color composite panels, track per-region mutations (IoU-matched), & infer visual goals
        composite_regions = _extract_composite_regions(
            arr, bg, wall_val, has_wall, active_hud=active_hud
        )
        prev_crops = self._prev_region_crops.setdefault(context_id, {})
        mut_counts = self._region_mut_counts.setdefault(context_id, {})
        inert_reg_counts = self._region_inert_counts.setdefault(context_id, {})
        for r0, c0, r1, c1, _area in composite_regions[:12]:
            box = (r0, c0, r1, c1)
            crop_bytes = np.ascontiguousarray(
                arr[r0 : r1 + 1, c0 : c1 + 1], dtype=np.int16
            ).tobytes()
            matched_box = box if box in prev_crops else None
            if matched_box is None:
                best_iou = 0.0
                for pb_box in prev_crops:
                    iou = _box_iou(box, pb_box)
                    if iou >= 0.50 and iou > best_iou:
                        best_iou = iou
                        matched_box = pb_box
            prev_b = prev_crops.get(matched_box) if matched_box is not None else None
            if matched_box is not None and matched_box != box:
                mut_counts[box] = mut_counts.get(matched_box, 0)
                inert_reg_counts[box] = inert_reg_counts.get(matched_box, 0)
            if prev_b is not None and prev_b != crop_bytes:
                mut_counts[box] = mut_counts.get(box, 0) + 1
            prev_crops[box] = crop_bytes

        cached_pair = self._cached_panel_pair.get(context_id)
        (
            found_template_diff,
            mismatch_pts_map,
            mutable_box,
            readonly_box,
            panel_state_vars,
            panel_target_vars,
            panel_slots,
        ) = _infer_panel_alignment_goal(
            arr,
            composite_regions,
            objs,
            bg,
            mut_counts,
            inert_reg_counts,
            cached_pair=cached_pair,
        )
        if (
            found_template_diff is not None
            and found_template_diff > 0
            and mutable_box is not None
            and readonly_box is not None
        ):
            self._cached_panel_pair[context_id] = (mutable_box, readonly_box)
        tile_centers = (
            _detect_tiled_region_centers(arr, composite_regions, bg)
            if 6 in [int(a) for a in available_actions]
            else []
        )

        def _in_box(gx: int, gy: int, box: tuple[int, int, int, int] | None) -> bool:
            return box is not None and box[0] <= gy <= box[2] and box[1] <= gx <= box[3]

        def _region_group_for(gx: int, gy: int, feat_px: int) -> str:
            if _in_box(gx, gy, mutable_box):
                return "panel_mutable"
            if _in_box(gx, gy, readonly_box):
                return "panel_readonly"
            for r0, c0, r1, c1, _ in composite_regions[:12]:
                if r0 <= gy <= r1 and c0 <= gx <= c1:
                    return f"panel_{r0}_{c0}"
            sr = min(2, (3 * int(gy)) // max(1, H))
            sc = min(2, (3 * int(gx)) // max(1, W))
            return f"sec_{sr}_{sc}_f{feat_px}"

        n_panel_r = 0
        n_panel_c = 0
        if mutable_box is not None and panel_state_vars:
            for vk in panel_state_vars:
                parts = vk.split("_")
                if len(parts) == 3 and parts[1].isdigit() and parts[2].isdigit():
                    n_panel_r = max(n_panel_r, int(parts[1]) + 1)
                    n_panel_c = max(n_panel_c, int(parts[2]) + 1)

        # Diverse round-robin candidate bindings for parameterized point actions (ACTION=6)
        bindings: list[tuple[int, dict[str, Any] | None]] = []
        binding_attrs: dict[str, dict[str, Any]] = {}
        avail = [int(a) for a in available_actions]
        miss_counts = self._inert_click_counts.get(context_id, {})
        dead_coords = self._inert_click_coords.get(context_id, set())
        cls_misses = self._inert_class_misses.get(context_id, {})
        prod_classes = self._productive_classes.get(context_id, set())
        prod_coords = self._productive_click_coords.get(context_id, ())

        def _cls_key_for(gx: int, gy: int, feat_px: int) -> tuple[int, int, int, int]:
            sr = min(2, (3 * int(gy)) // max(1, H))
            sc = min(2, (3 * int(gx)) // max(1, W))
            return (feat_px, sr, sc, 0)

        def _register_click(
            gx: int,
            gy: int,
            *,
            obj_ref: ObjectSpec | None = None,
            is_mismatch: bool = False,
        ) -> None:
            prm = {"x": int(gx), "y": int(gy)}
            bindings.append((6, prm))
            feat_px = (
                int(obj_ref.feature)
                if obj_ref is not None
                else (int(arr[gy, gx]) if 0 <= gy < H and 0 <= gx < W else int(bg))
            )
            sz_b = min(4, int(math.log2(max(1, obj_ref.size)))) if obj_ref is not None else 0
            cnt_val = color_counts.get(f"feat_{feat_px}_count", 1)
            cnt_b = "single" if cnt_val == 1 else ("pair" if cnt_val == 2 else "many")
            is_int = bool(3 <= gy < max(4, H - 3) and 3 <= gx < max(4, W - 3))
            ckey = _cls_key_for(gx, gy, feat_px)
            near_prod = any(abs(gx - px) + abs(gy - py) <= 6 for px, py in prod_coords)
            is_mm = is_mismatch or (int(gx), int(gy)) in mismatch_pts_map
            is_prod = (ckey in prod_classes or near_prod) or (
                mutable_box is not None and _in_box(gx, gy, mutable_box)
            )
            prior_val = 0.0
            if is_mm:
                prior_val += 0.85
            if is_prod:
                prior_val += 0.55
            attr_entry: dict[str, Any] = {
                "feat": feat_px,
                "size_b": sz_b,
                "count_b": cnt_b,
                "interior": is_int,
                "control_group": _region_group_for(gx, gy, feat_px),
                "affordance_prior": prior_val,
            }
            if panel_slots and (
                (mutable_box is not None and _in_box(gx, gy, mutable_box))
                or (
                    not _in_box(gx, gy, readonly_box)
                    and any(abs(int(gx) - sx) + abs(int(gy) - sy) <= 8 for sx, sy, _ in panel_slots)
                )
            ):
                _, _, nearest_vk = min(
                    panel_slots,
                    key=lambda item: abs(int(gx) - item[0]) + abs(int(gy) - item[1]),
                )
                attr_entry["var_anchor"] = nearest_vk
            elif (
                mutable_box is not None
                and _in_box(gx, gy, mutable_box)
                and n_panel_r > 0
                and n_panel_c > 0
            ):
                mr0, mc0, mr1, mc1 = mutable_box
                sc_r = max(1, (mr1 - mr0 + 1) // n_panel_r)
                sc_c = max(1, (mc1 - mc0 + 1) // n_panel_c)
                ar = max(0, min(n_panel_r - 1, (int(gy) - mr0) // sc_r))
                ac = max(0, min(n_panel_c - 1, (int(gx) - mc0) // sc_c))
                attr_entry["var_anchor"] = f"v_{ar}_{ac}"
            binding_attrs[canonical_param_key(prm)] = attr_entry

        for a in avail:
            if a == 6:
                seen_pts: set[tuple[int, int]] = set()
                by_c: dict[int, list[ObjectSpec]] = {}
                for o in objs:
                    by_c.setdefault(o.feature, []).append(o)
                # Diversify per-color components across 3x3 spatial sectors & size tiers (large + small)
                diversified_by_c: dict[int, list[ObjectSpec]] = {}
                for fk, flist in by_c.items():
                    sectors: dict[tuple[int, int], list[ObjectSpec]] = {}
                    for o in flist:
                        sr = min(2, (3 * int(o.centroid[0])) // max(1, H))
                        sc = min(2, (3 * int(o.centroid[1])) // max(1, W))
                        sectors.setdefault((sr, sc), []).append(o)
                    ordered_c: list[ObjectSpec] = []
                    sec_keys = sorted(sectors.keys())
                    pick_large = True
                    while any(sectors.values()):
                        for sk in sec_keys:
                            bucket = sectors[sk]
                            if bucket:
                                ordered_c.append(bucket.pop() if pick_large else bucket.pop(0))
                        pick_large = not pick_large
                    diversified_by_c[fk] = ordered_c

                # Pass 0: mismatched mutable panel cells & productive/tiled region centers first
                slot_pt_set = {(sx, sy) for sx, sy, _ in panel_slots}
                priority_pts: list[tuple[int, int, bool]] = []
                for mx, my in sorted(
                    mismatch_pts_map.keys(),
                    key=lambda pt: (0 if pt in slot_pt_set else 1, pt[0], pt[1]),
                ):
                    if 0 <= mx < W and 0 <= my < H and not _in_box(mx, my, readonly_box):
                        priority_pts.append((mx, my, True))
                for tx, ty in tile_centers:
                    if 0 <= tx < W and 0 <= ty < H and not _in_box(tx, ty, readonly_box):
                        px_v = int(arr[ty, tx])
                        ck = _cls_key_for(tx, ty, px_v)
                        if cls_misses.get(ck, 0) < 2 and miss_counts.get(px_v, 0) < 3:
                            priority_pts.append((tx, ty, (tx, ty) in mismatch_pts_map))
                for px, py, is_mm in priority_pts:
                    if len(seen_pts) >= 24:
                        break
                    pt = (int(px), int(py))
                    if pt not in seen_pts and pt not in dead_coords:
                        seen_pts.add(pt)
                        _register_click(pt[0], pt[1], obj_ref=None, is_mismatch=is_mm)

                # Separate non-inert active components from inert-class / readonly-panel components
                active_objs: list[ObjectSpec] = []
                inert_objs: list[ObjectSpec] = []
                for o in [item for flist in diversified_by_c.values() for item in flist]:
                    ox, oy = int(o.centroid[1]), int(o.centroid[0])
                    ck = _cls_key_for(ox, oy, int(o.feature))
                    if (
                        _in_box(ox, oy, readonly_box)
                        or cls_misses.get(ck, 0) >= 2
                        or miss_counts.get(o.feature, 0) >= 3
                    ):
                        inert_objs.append(o)
                    else:
                        active_objs.append(o)

                # Re-interleave active objects evenly across features for diversity
                active_by_f: dict[int, list[ObjectSpec]] = {}
                for o in active_objs:
                    active_by_f.setdefault(o.feature, []).append(o)
                ordered_active: list[ObjectSpec] = []
                if active_by_f:
                    a_keys = list(active_by_f.keys())
                    a_max = max(len(v) for v in active_by_f.values())
                    for ii in range(a_max):
                        for fk in a_keys:
                            if ii < len(active_by_f[fk]):
                                ordered_active.append(active_by_f[fk][ii])
                        if len(ordered_active) >= 48:
                            break

                # Pass 1: one interior representative per active component (productive classes first)
                ordered_active.sort(
                    key=lambda o: (
                        0
                        if _cls_key_for(int(o.centroid[1]), int(o.centroid[0]), int(o.feature))
                        in prod_classes
                        else 1
                    )
                )

                def _is_edge_hud_pt(gx: int, gy: int) -> bool:
                    return H >= 48 and W >= 48 and (gy < 3 or gy >= H - 3 or gx < 3 or gx >= W - 3)

                for o in ordered_active:
                    if len(seen_pts) >= 24:
                        break
                    pt = (int(o.centroid[1]), int(o.centroid[0]))
                    if pt not in seen_pts and pt not in dead_coords and not _is_edge_hud_pt(*pt):
                        seen_pts.add(pt)
                        _register_click(pt[0], pt[1], obj_ref=o)

                # Pass 2: boundary endpoints only for active colors if budget still has room
                if len(seen_pts) < 16:
                    for o in ordered_active:
                        if len(seen_pts) >= 24:
                            break
                        if o.size < 8 or not o.cells:
                            continue
                        for cy_pt in (o.cells[0], o.cells[-1]):
                            pt = (int(cy_pt[1]), int(cy_pt[0]))
                            if (
                                pt not in seen_pts
                                and pt not in dead_coords
                                and not _is_edge_hud_pt(*pt)
                            ):
                                seen_pts.add(pt)
                                _register_click(pt[0], pt[1], obj_ref=o)
                                if len(seen_pts) >= 24:
                                    break

                # Pass 3: interior lattice supplement (prefer non-inert foreground & skip inert bg)
                if len(seen_pts) < 18 and H >= 16 and W >= 16:
                    step_g = max(3, min(H, W) // 10)
                    fg_lat: list[tuple[int, int]] = []
                    bg_lat: list[tuple[int, int]] = []
                    bg_miss_cap = 2
                    for gy in range(max(3, step_g), H - 3, step_g):
                        for gx in range(max(3, step_g), W - 3, step_g):
                            pt = (int(gx), int(gy))
                            if pt in seen_pts or pt in dead_coords:
                                continue
                            px_val = int(arr[gy, gx])
                            ck = _cls_key_for(gx, gy, px_val)
                            if px_val == bg or (has_wall and px_val == wall_val):
                                if (
                                    miss_counts.get(px_val, 0) < bg_miss_cap
                                    and cls_misses.get(ck, 0) < 2
                                    and not (has_directional and seen_pts)
                                ):
                                    bg_lat.append(pt)
                            elif cls_misses.get(ck, 0) < 2 and miss_counts.get(px_val, 0) < 3:
                                fg_lat.insert(0, pt)
                            elif len(seen_pts) + len(fg_lat) < 4:
                                fg_lat.append(pt)
                    for pt in (*fg_lat, *bg_lat):
                        if len(seen_pts) >= 24:
                            break
                        seen_pts.add(pt)
                        _register_click(pt[0], pt[1], obj_ref=None)

                # Pass 3b: keep proven-productive repeatable controls accessible
                if prod_coords and len(seen_pts) < 18:
                    for pt in reversed(prod_coords):
                        if len(seen_pts) >= 20:
                            break
                        if (
                            0 <= pt[0] < W
                            and 0 <= pt[1] < H
                            and pt not in seen_pts
                            and pt not in dead_coords
                            and not _is_edge_hud_pt(*pt)
                        ):
                            seen_pts.add(pt)
                            _register_click(pt[0], pt[1], obj_ref=None)

                # Pass 4: inert object fallback ONLY when fewer than 4 active candidates were found
                if len(seen_pts) < 4:
                    for o in inert_objs:
                        if len(seen_pts) >= 12:
                            break
                        pt = (int(o.centroid[1]), int(o.centroid[0]))
                        if (
                            pt not in seen_pts
                            and pt not in dead_coords
                            and not _is_edge_hud_pt(*pt)
                        ):
                            seen_pts.add(pt)
                            _register_click(pt[0], pt[1], obj_ref=o)

                if not seen_pts and H > 0 and W > 0:
                    fb_fg: tuple[int, int] | None = None
                    fb_any: tuple[int, int] | None = None
                    for st_g in (max(2, min(H, W) // 12), 2, 1):
                        for gy in range(min(3, H - 1), max(min(3, H - 1) + 1, H - 3), st_g):
                            for gx in range(min(3, W - 1), max(min(3, W - 1) + 1, W - 3), st_g):
                                if (gx, gy) in dead_coords:
                                    continue
                                if fb_any is None:
                                    fb_any = (gx, gy)
                                px_v = int(arr[gy, gx])
                                if px_v != bg and (not has_wall or px_v != wall_val):
                                    fb_fg = (gx, gy)
                                    break
                            if fb_fg is not None:
                                break
                        if fb_fg is not None or fb_any is not None:
                            break
                    fb = fb_fg or fb_any or (W // 2, H // 2)
                    _register_click(fb[0], fb[1], obj_ref=None)
            else:
                bindings.append((a, None))

        # Visual GoalSpec inference: equal/scaled composite panel match OR unique navigation target
        inferred_goals: list[GoalSpec] = []
        if found_template_diff is not None and found_template_diff > 0:
            facts["template_diff"] = found_template_diff
            facts["panel_pair_count"] = len(composite_regions)
            if panel_state_vars:
                facts["state_vars"] = panel_state_vars
            inferred_goals.append(
                GoalSpec(goal_id="visual_patch_alignment", target_facts={"template_diff": 0})
            )
            if g_dist is None or found_template_diff > 0:
                g_dist = float(found_template_diff)
        elif mr is not None and mc is not None and mover_obj is not None and len(singletons) == 2:
            other_singles = [o for o in singletons if o is not mover_obj]
            if len(other_singles) == 1:
                tr = max(0, min(lH - 1, int(other_singles[0].centroid[0] // unit)))
                tc = max(0, min(lW - 1, int(other_singles[0].centroid[1] // unit)))
                inferred_goals.append(
                    GoalSpec(goal_id="arc_reach_target", target_facts={"ego_r": tr, "ego_c": tc})
                )

        perceptual_graph = {
            "shape": (lH, lW),
            "ego": (mr, mc) if mr is not None and mc is not None else None,
            "mover_feat": mover_obj.feature if mover_obj is not None else mover_feat,
            "barriers": sorted(barrier_cells),
            "entities": entities_meta,
            "stride_recalibrated": stride_recalibrated,
            "continuous": False,
        }
        out_meta = dict(metadata or {})
        if hud_only_rejected:
            out_meta["actuation_rejected"] = True
        if stride_recalibrated:
            out_meta["sensor_recalibrated"] = True
        if panel_target_vars:
            out_meta["target_state_vars"] = panel_target_vars
        out_meta["perceptual_graph"] = perceptual_graph
        if binding_attrs:
            out_meta["binding_attributes"] = binding_attrs
        out_meta["entities"] = [
            {
                "position": tuple(e["pos"]),
                "color": int(e["feat"]),
                "role": "entity",
            }
            for e in entities_meta
        ]
        return SymbolicObservation(
            facts=facts,
            available_actions=tuple(avail),
            candidate_bindings=tuple(bindings),
            goals=tuple(inferred_goals),
            goal_distance=g_dist,
            state_signature=sig,
            context_id=context_id,
            metadata=out_meta,
        )


def extract_arc_objects(
    grid: np.ndarray,
    engine: Any = None,
    game_obj: Any = None,
) -> list[ObjectSpec]:
    """Read-only extraction helper preserving engine-owned state immutability."""
    arr = np.asarray(grid, dtype=int)
    if arr.ndim == 3 and arr.shape[0] > 0:
        arr = arr[-1]
    return _extract_components(arr, _estimate_background(arr))


__all__ = [
    "ARCPerceptionAdapter",
    "ObjectSpec",
    "PerceptionRegistry",
    "extract_arc_objects",
    "grid_state_digest",
]
