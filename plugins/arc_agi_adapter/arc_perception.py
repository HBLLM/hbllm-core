"""ARC-AGI Spatial Perception Adapter (Plugin Layer Only).

All 2D lattice inspection, background estimation, connected-component entity
extraction, and click-target candidate generation live strictly here inside
`plugins/arc_agi_adapter/`, keeping Core completely domain-blind.
"""

from __future__ import annotations

import hashlib
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbllm.hcir.planning.universal import SymbolicObservation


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


def _estimate_background(grid: np.ndarray) -> int:
    if grid.size == 0:
        return 0
    if grid.ndim == 2 and grid.shape[0] >= 3 and grid.shape[1] >= 3:
        border = np.concatenate([grid[0, :], grid[-1, :], grid[:, 0], grid[:, -1]])
        counts = Counter(int(v) for v in border.tolist())
        return counts.most_common(1)[0][0]
    vals, cnts = np.unique(grid, return_counts=True)
    return int(vals[int(np.argmax(cnts))])


def _extract_components(grid: np.ndarray, bg: int) -> list[ObjectSpec]:
    if grid.ndim != 2 or grid.size == 0:
        return []
    H, W = grid.shape
    visited = np.zeros((H, W), dtype=bool)
    objs: list[ObjectSpec] = []
    idx = 0
    for r in range(H):
        for c in range(W):
            val = int(grid[r, c])
            if visited[r, c] or val == bg:
                continue
            q: deque[tuple[int, int]] = deque([(r, c)])
            visited[r, c] = True
            cells: list[tuple[int, int]] = []
            while q:
                cr, cc = q.popleft()
                cells.append((cr, cc))
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if (
                        0 <= nr < H
                        and 0 <= nc < W
                        and not visited[nr, nc]
                        and int(grid[nr, nc]) == val
                    ):
                        visited[nr, nc] = True
                        q.append((nr, nc))
            rs = [p[0] for p in cells]
            cs = [p[1] for p in cells]
            cent = cells[len(cells) // 2]
            objs.append(
                ObjectSpec(
                    object_id=f"arc_obj_{val}_{idx}",
                    feature=val,
                    cells=cells,
                    centroid=cent,
                    size=len(cells),
                    bounding_box=(min(rs), min(cs), max(rs), max(cs)),
                )
            )
            idx += 1
    objs.sort(key=lambda o: (o.size, o.feature, o.centroid))
    return objs


def grid_state_digest(grid: np.ndarray) -> bytes:
    """Hash interior grid state ignoring optional 1-cell border HUD."""
    sub = (
        grid[1:-1, 1:-1]
        if (grid.ndim == 2 and grid.shape[0] >= 16 and grid.shape[1] >= 16)
        else grid
    )
    return hashlib.blake2b(
        np.ascontiguousarray(sub, dtype=np.int32).tobytes(), digest_size=12
    ).digest()


class ARCPerceptionAdapter:
    """Plugin sensory lifter converting ARC 2D grids into domain-blind SymbolicObservations."""

    def __init__(self) -> None:
        self._prev_centroids: dict[str, dict[int, tuple[int, int]]] = {}
        self._mover_feature: dict[str, int] = {}

    def lift_percept(
        self, raw_observation: Any, context: Any = None, **kwargs: Any
    ) -> list[ObjectSpec]:
        arr = np.asarray(raw_observation, dtype=int)
        if arr.ndim == 3 and arr.shape[0] > 0:
            arr = arr[-1]
        bg = _estimate_background(arr)
        return _extract_components(arr, bg)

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
        border_px = (
            np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]])
            if arr.ndim == 2 and arr.shape[0] >= 3 and arr.shape[1] >= 3
            else np.array([], dtype=int)
        )
        bg = 0
        if border_px.size > 0:
            b_val, b_cnt = Counter(int(v) for v in border_px.tolist()).most_common(1)[0]
            non_b = arr[arr != b_val]
            if b_cnt >= int(0.7 * border_px.size) and non_b.size > 0:
                nv, nc = np.unique(non_b, return_counts=True)
                bg = int(nv[int(np.argmax(nc))])
            else:
                vals_full, cnts_full = np.unique(arr, return_counts=True)
                bg = int(vals_full[int(np.argmax(cnts_full))])
        elif arr.size > 0:
            vals_full, cnts_full = np.unique(arr, return_counts=True)
            bg = int(vals_full[int(np.argmax(cnts_full))])
        objs = _extract_components(arr, bg)
        sig = grid_state_digest(arr)
        g_dist = self._estimate_goal_distance(arr, objs, context_id)

        # Infer uniform cell-upscaling stride strictly from compact component dimensions
        compact = [o for o in objs if o.size <= max(4, arr.size // 8)]
        unit = 1
        if compact:
            unit_candidates = [
                min(
                    max(1, o.bounding_box[2] - o.bounding_box[0] + 1),
                    max(1, o.bounding_box[3] - o.bounding_box[1] + 1),
                )
                for o in compact
            ]
            unit = max(1, min(unit_candidates))
        off = unit // 2
        low_arr = arr[off::unit, off::unit] if unit > 1 and arr.ndim == 2 else arr
        lH, lW = low_arr.shape if low_arr.ndim == 2 else (0, 0)
        wall_val = bg
        if lH >= 3 and lW >= 3:
            border = np.concatenate([low_arr[0, :], low_arr[-1, :], low_arr[:, 0], low_arr[:, -1]])
            wall_val = Counter(int(v) for v in border.tolist()).most_common(1)[0][0]
        has_wall = wall_val != bg and int(np.sum(low_arr == wall_val)) > max(6, lH)
        if has_wall:
            compact = [o for o in compact if o.feature != wall_val]
            objs = [o for o in objs if o.feature != wall_val] or objs

        color_counts: dict[str, int] = {}
        for o in objs[:24]:
            key = f"feat_{o.feature}_count"
            color_counts[key] = color_counts.get(key, 0) + 1

        singletons = [o for o in compact if color_counts.get(f"feat_{o.feature}_count", 0) == 1]
        mover_feat = self._mover_feature.get(context_id)
        mover_obj = next((o for o in singletons if o.feature == mover_feat), None)
        if mover_obj is None and singletons:
            mover_obj = singletons[0]

        mr = int(mover_obj.bounding_box[0] // unit) if mover_obj is not None else None
        mc = int(mover_obj.bounding_box[1] // unit) if mover_obj is not None else None
        barrier_cells: set[tuple[int, int]] = set()
        if has_wall and lH > 0 and lW > 0:
            for r in range(lH):
                for c in range(lW):
                    if int(low_arr[r, c]) == wall_val:
                        barrier_cells.add((r, c))

        bfs_dist: dict[tuple[int, int], int] = {}
        if mr is not None and mc is not None and 0 <= mr < lH and 0 <= mc < lW:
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
                    if int(low_arr[nr, nc]) == bg:
                        bfs_dist[(nr, nc)] = cd + 1
                        bq.append((nr, nc))

        entities_meta: list[dict[str, Any]] = []
        reach_count = 0
        sep_count = 0
        for o in compact[:24]:
            if mover_obj is not None and o.feature == mover_obj.feature and o is mover_obj:
                continue
            er = int(o.bounding_box[0] // unit)
            ec = int(o.bounding_box[1] // unit)
            adj_dists = [
                bfs_dist[(er + dr, ec + dc)] + 1
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if (er + dr, ec + dc) in bfs_dist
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
                    "size": int(max(1, o.size // (unit * unit))),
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
            facts[f"ent_{o.feature}_r"] = int(o.bounding_box[0] // unit)
            facts[f"ent_{o.feature}_c"] = int(o.bounding_box[1] // unit)
        if objs:
            primary = objs[0]
            facts["smallest_feat"] = int(primary.feature)
            facts["smallest_anchor"] = f"{primary.centroid[0]},{primary.centroid[1]}"

        bindings: list[tuple[int, dict[str, Any] | None]] = []
        avail = [int(a) for a in available_actions]
        for a in avail:
            if a == 6:
                seen_pts: set[tuple[int, int]] = set()
                for o in objs[:24]:
                    pt = o.centroid
                    if pt not in seen_pts:
                        seen_pts.add(pt)
                        bindings.append((6, {"x": int(pt[1]), "y": int(pt[0])}))
            else:
                bindings.append((a, None))

        perceptual_graph = {
            "shape": (lH, lW),
            "ego": (mr, mc) if mr is not None and mc is not None else None,
            "mover_feat": mover_obj.feature if mover_obj is not None else None,
            "barriers": sorted(barrier_cells),
            "entities": entities_meta,
            "continuous": False,
        }
        return SymbolicObservation(
            facts=facts,
            available_actions=tuple(avail),
            candidate_bindings=tuple(bindings),
            goal_distance=g_dist,
            state_signature=sig,
            context_id=context_id,
            metadata={**dict(metadata or {}), "perceptual_graph": perceptual_graph},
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
