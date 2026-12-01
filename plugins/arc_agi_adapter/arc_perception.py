"""ARC-AGI Spatial Perception Adapter (Plugin Layer Only).

All 2D lattice inspection, background/wall segmentation, foreground sprite tracking,
and diverse click-target candidate generation live strictly here inside
`plugins/arc_agi_adapter/`, keeping Core completely domain-blind.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, deque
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


class ARCPerceptionAdapter:
    """Plugin sensory lifter converting ARC 2D grids into domain-blind SymbolicObservations."""

    def __init__(self) -> None:
        self._prev_centroids: dict[str, dict[int, tuple[int, int]]] = {}
        self._mover_feature: dict[str, int] = {}
        self._prev_grid: dict[str, np.ndarray] = {}
        self._mover_pos_px: dict[str, tuple[int, int]] = {}
        self._observed_stride: dict[str, int] = {}
        self._inert_click_counts: dict[str, dict[int, int]] = {}
        self._inert_click_coords: dict[str, set[tuple[int, int]]] = {}

    def clear_level_transient_state(self, context_id: str) -> None:
        """Reset transient click/mover state on level transition while keeping learned stride."""
        self._inert_click_counts.pop(context_id, None)
        self._inert_click_coords.pop(context_id, None)
        self._mover_pos_px.pop(context_id, None)
        self._prev_grid.pop(context_id, None)
        self._prev_centroids.pop(context_id, None)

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
        if metadata and metadata.get("rejected_action_params"):
            rp = metadata["rejected_action_params"]
            if isinstance(rp, dict) and "x" in rp and "y" in rp:
                rx, ry = int(rp["x"]), int(rp["y"])
                if 0 <= ry < H and 0 <= rx < W:
                    val_px = int(arr[ry, rx])
                    self._inert_click_coords.setdefault(context_id, set()).add((rx, ry))
                    cnts_c = self._inert_click_counts.setdefault(context_id, {})
                    cnts_c[val_px] = cnts_c.get(val_px, 0) + 1

        if H < 24 or W < 24:
            return False, None
        if metadata and metadata.get("is_terminal_frame"):
            self._prev_grid.pop(context_id, None)
            return False, None

        if prev is None or prev.shape != arr.shape:
            return False, None
        diff = arr != prev
        n_diff = int(diff.sum())
        if n_diff == 0:
            return True, None

        # Ignore tiny edge HUD counter flickers (<= 6 edge px) when interior playfield didn't change
        interior_diff = int(diff[3:-3, 3:-3].sum())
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
        # Only track pure sprite translation when one compact blob moved axially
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
                nr = int(round(float(pts_new[:, 0].mean())))
                nc = int(round(float(pts_new[:, 1].mean())))
                or_ = int(round(float(pts_old[:, 0].mean())))
                oc = int(round(float(pts_old[:, 1].mean())))
                dr, dc = nr - or_, nc - oc
                step_span = max(abs(dr), abs(dc))
                if 2 <= step_span <= 32 and (dr == 0 or dc == 0):
                    self._observed_stride[context_id] = step_span
                    self._mover_pos_px[context_id] = (nr, nc)
                    vals_m, cnts_m = np.unique(arr[fg_now], return_counts=True)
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
        if H >= 48 and W >= 48 and objs:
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

        bfs_dist: dict[tuple[int, int], int] = {}
        if mr is not None and mc is not None and 0 <= mr < lH and 0 <= mc < lW:
            raw_low = low_arr.tolist()
            bg_int = int(bg)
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
                    if int(raw_low[nr][nc]) == bg_int:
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

        for o in diverse_compact:
            if mover_obj is not None and o is mover_obj:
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
        if mr is not None and mc is not None:
            facts["ego_r"] = mr
            facts["ego_c"] = mc
            for lbl, (dr, dc) in (("u", (-1, 0)), ("d", (1, 0)), ("l", (0, -1)), ("r", (0, 1))):
                facts[f"nbr_{lbl}"] = _cell_tok(mr + dr, mc + dc)
                facts[f"nbr2_{lbl}"] = _cell_tok(mr + 2 * dr, mc + 2 * dc)
        for o in singletons[:8]:
            facts[f"ent_{o.feature}_r"] = int(o.centroid[0] // unit)
            facts[f"ent_{o.feature}_c"] = int(o.centroid[1] // unit)
        if objs:
            primary = objs[0]
            facts["smallest_feat"] = int(primary.feature)
            facts["smallest_anchor"] = f"{primary.centroid[0]},{primary.centroid[1]}"

        # Diverse round-robin candidate bindings for parameterized point actions (ACTION=6)
        bindings: list[tuple[int, dict[str, Any] | None]] = []
        binding_attrs: dict[str, dict[str, Any]] = {}
        avail = [int(a) for a in available_actions]
        miss_counts = self._inert_click_counts.get(context_id, {})
        dead_coords = self._inert_click_coords.get(context_id, set())

        def _register_click(gx: int, gy: int, *, obj_ref: ObjectSpec | None = None) -> None:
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
            binding_attrs[canonical_param_key(prm)] = {
                "feat": feat_px,
                "size_b": sz_b,
                "count_b": cnt_b,
                "interior": is_int,
            }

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

                # Active colors (< 3 misses) first, round-robin across colors & sectors
                ordered_objs: list[ObjectSpec] = []
                active_keys = [k for k in diversified_by_c if miss_counts.get(k, 0) < 3]
                inert_keys = [k for k in diversified_by_c if miss_counts.get(k, 0) >= 3]
                for group in (active_keys, inert_keys):
                    if not group:
                        continue
                    g_max = max(len(diversified_by_c[k]) for k in group)
                    for ii in range(g_max):
                        for k in group:
                            if ii < len(diversified_by_c[k]):
                                ordered_objs.append(diversified_by_c[k][ii])
                        if len(ordered_objs) >= 48:
                            break

                # Pass 1: one interior representative per component so distinct tiles aren't crowded out
                for o in ordered_objs:
                    if len(seen_pts) >= 24:
                        break
                    pt = (int(o.centroid[1]), int(o.centroid[0]))
                    if pt not in seen_pts and pt not in dead_coords:
                        seen_pts.add(pt)
                        _register_click(pt[0], pt[1], obj_ref=o)

                # Pass 2: boundary endpoints only for active colors if budget still has room
                if len(seen_pts) < 16:
                    active_set = set(active_keys)
                    for o in ordered_objs:
                        if len(seen_pts) >= 24:
                            break
                        if o.feature not in active_set or o.size < 8 or not o.cells:
                            continue
                        for cy_pt in (o.cells[0], o.cells[-1]):
                            pt = (int(cy_pt[1]), int(cy_pt[0]))
                            if pt not in seen_pts and pt not in dead_coords:
                                seen_pts.add(pt)
                                _register_click(pt[0], pt[1], obj_ref=o)
                                if len(seen_pts) >= 24:
                                    break

                # Pass 3: interior lattice supplement, foreground & active-feature first (skip inert bg)
                if len(seen_pts) < 18 and H >= 16 and W >= 16:
                    step_g = max(3, min(H, W) // 10)
                    fg_lat: list[tuple[int, int]] = []
                    bg_lat: list[tuple[int, int]] = []
                    bg_miss_cap = 2 if has_directional else 3
                    for gy in range(max(3, step_g), H - 3, step_g):
                        for gx in range(max(3, step_g), W - 3, step_g):
                            pt = (int(gx), int(gy))
                            if pt in seen_pts or pt in dead_coords:
                                continue
                            px_val = int(arr[gy, gx])
                            if px_val == bg or (has_wall and px_val == wall_val):
                                if miss_counts.get(px_val, 0) < bg_miss_cap and not (
                                    has_directional and seen_pts
                                ):
                                    bg_lat.append(pt)
                            elif miss_counts.get(px_val, 0) < 3:
                                fg_lat.insert(0, pt)
                            else:
                                fg_lat.append(pt)
                    for pt in (*fg_lat, *bg_lat):
                        if len(seen_pts) >= 24:
                            break
                        seen_pts.add(pt)
                        _register_click(pt[0], pt[1], obj_ref=None)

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

        # Visual GoalSpec inference: equal-shape template pair mismatch OR unique navigation target
        inferred_goals: list[GoalSpec] = []
        # 1. Dual-panel / template comparison on >= 4x4 composite interior components
        panel_cands = [
            o
            for o in objs
            if (o.bounding_box[2] - o.bounding_box[0] + 1) >= 4
            and (o.bounding_box[3] - o.bounding_box[1] + 1) >= 4
        ]
        found_template_diff: int | None = None
        for ia in range(min(6, len(panel_cands))):
            oa = panel_cands[ia]
            ha = oa.bounding_box[2] - oa.bounding_box[0] + 1
            wa = oa.bounding_box[3] - oa.bounding_box[1] + 1
            if ha * wa >= (arr.size // 2):
                continue
            for ib in range(ia + 1, min(8, len(panel_cands))):
                ob = panel_cands[ib]
                hb = ob.bounding_box[2] - ob.bounding_box[0] + 1
                wb = ob.bounding_box[3] - ob.bounding_box[1] + 1
                if (ha, wa) == (hb, wb):
                    patch_a = arr[
                        oa.bounding_box[0] : oa.bounding_box[2] + 1,
                        oa.bounding_box[1] : oa.bounding_box[3] + 1,
                    ]
                    patch_b = arr[
                        ob.bounding_box[0] : ob.bounding_box[2] + 1,
                        ob.bounding_box[1] : ob.bounding_box[3] + 1,
                    ]
                    td = int(np.sum((patch_a != bg) != (patch_b != bg)))
                    if td > 0:
                        found_template_diff = td
                        break
            if found_template_diff is not None:
                break

        if found_template_diff is not None and found_template_diff > 0:
            facts["template_diff"] = found_template_diff
            inferred_goals.append(
                GoalSpec(goal_id="arc_match_template", target_facts={"template_diff": 0})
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
            "continuous": False,
        }
        out_meta = dict(metadata or {})
        if hud_only_rejected:
            out_meta["actuation_rejected"] = True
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
