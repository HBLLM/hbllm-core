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
        bg = _estimate_background(arr)
        objs = _extract_components(arr, bg)
        sig = grid_state_digest(arr)
        g_dist = self._estimate_goal_distance(arr, objs, context_id)

        color_counts: dict[str, int] = {}
        for o in objs[:24]:
            key = f"feat_{o.feature}_count"
            color_counts[key] = color_counts.get(key, 0) + 1

        facts: dict[str, Any] = {
            "state_hex": sig.hex()[:12],
            "entity_count": len(objs),
            "shape": f"{arr.shape[0]}x{arr.shape[1]}" if arr.ndim == 2 else str(arr.shape),
            **color_counts,
        }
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

        return SymbolicObservation(
            facts=facts,
            available_actions=tuple(avail),
            candidate_bindings=tuple(bindings),
            goal_distance=g_dist,
            state_signature=sig,
            context_id=context_id,
            metadata=dict(metadata or {}),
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
