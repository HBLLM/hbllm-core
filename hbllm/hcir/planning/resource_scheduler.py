"""Domain-Blind Simple Temporal Network (STN) & MILP/LP Resource Scheduler.

Implements Class-5 temporal scheduling, precedence verification, and optimal
multi-entity resource allocation / continuous flow optimization:
1. ``SimpleTemporalNetwork``: shortest-path consistency check & earliest/latest
   slack window propagation over difference constraints ``t_j - t_i <= w_ij``.
2. ``TemporalResourceScheduler``: solves binary assignment MILPs (via ``scipy.optimize.milp``)
   with capacity, deadline, and precedence constraints, plus continuous flow LPs
   (via ``scipy.optimize.linprog``) preserving flow conservation.

Zero environment names, domain vocabulary, or LLM imports.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp


@dataclass(frozen=True)
class TemporalTaskSpec:
    """Generic schedulable work unit with demand, duration, deadline & predecessors."""

    task_id: str
    demand: float = 0.0
    duration: float = 1.0
    earliest: float = 0.0
    deadline: float = float("inf")
    utility: float = 1.0
    predecessors: tuple[str, ...] = ()
    pos: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class WorkerUnitSpec:
    """Generic assignable execution unit with capacity & current position."""

    unit_id: str
    capacity: float = 1.0
    available_at: float = 0.0
    pos: tuple[float, float] = (0.0, 0.0)


class SimpleTemporalNetwork:
    """Bellman-Ford / APSP solver for Simple Temporal Networks (``t_j - t_i <= w``)."""

    def __init__(self) -> None:
        self.nodes: list[str] = ["__origin__"]
        self.edges: list[tuple[str, str, float]] = []
        self._infeasible: bool = False

    def add_window(self, node: str, earliest: float, latest: float) -> None:
        """Constrain ``earliest <= t(node) - t(__origin__) <= latest``."""
        e = float(earliest)
        l_bound = float(latest)
        if not math.isfinite(e) or math.isnan(l_bound) or e > l_bound + 1e-9:
            self._infeasible = True
            return
        if node not in self.nodes:
            self.nodes.append(node)
        self.edges.append(("__origin__", node, l_bound))
        self.edges.append((node, "__origin__", -e))

    def add_precedence(
        self, src: str, dst: str, min_lag: float, max_lag: float = float("inf")
    ) -> None:
        """Constrain ``min_lag <= t(dst) - t(src) <= max_lag``."""
        ml = float(min_lag)
        mxl = float(max_lag)
        if not math.isfinite(ml) or math.isnan(mxl) or ml > mxl + 1e-9:
            self._infeasible = True
            return
        for n in (src, dst):
            if n not in self.nodes:
                self.nodes.append(n)
        self.edges.append((dst, src, -ml))
        if math.isfinite(mxl):
            self.edges.append((src, dst, mxl))

    def solve_windows(self) -> dict[str, tuple[float, float]] | None:
        """Return consistent ``{node: (earliest, latest)}`` or ``None`` if infeasible."""
        if self._infeasible:
            return None
        n = len(self.nodes)
        idx = {name: i for i, name in enumerate(self.nodes)}
        dist = np.full((n, n), float("inf"), dtype=float)
        np.fill_diagonal(dist, 0.0)
        for u, v, w in self.edges:
            if math.isnan(w):
                return None
            ui, vi = idx[u], idx[v]
            if w < dist[ui, vi]:
                dist[ui, vi] = w

        for k in range(n):
            for i in range(n):
                if not math.isfinite(dist[i, k]):
                    continue
                for j in range(n):
                    if not math.isfinite(dist[k, j]):
                        continue
                    nd = dist[i, k] + dist[k, j]
                    if nd < dist[i, j]:
                        dist[i, j] = nd
                if dist[i, i] < -1e-9:
                    return None

        out: dict[str, tuple[float, float]] = {}
        for name, i in idx.items():
            if name == "__origin__":
                continue
            earliest = -dist[i, 0] if math.isfinite(dist[i, 0]) else 0.0
            latest = dist[0, i] if math.isfinite(dist[0, i]) else float("inf")
            if math.isnan(earliest) or math.isnan(latest) or earliest > latest + 1e-9:
                return None
            out[name] = (float(earliest), float(latest))
        return out


class TemporalResourceScheduler:
    """Domain-blind hybrid STN + MILP assignment + LP continuous resource flow optimizer."""

    @staticmethod
    def _parse_finite_pos(raw_pos: Any) -> tuple[float, float] | None:
        if (
            not isinstance(raw_pos, Sequence)
            or isinstance(raw_pos, (str, bytes))
            or len(raw_pos) < 2
        ):
            return None
        try:
            x, y = float(raw_pos[0]), float(raw_pos[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        return (x, y)

    @staticmethod
    def _parse_scheduling(
        raw: Mapping[str, Any],
    ) -> tuple[float, list[WorkerUnitSpec], list[TemporalTaskSpec], set[str]] | None:
        raw_units = raw.get("units")
        raw_tasks = raw.get("tasks")
        if not isinstance(raw_units, Sequence) or not isinstance(raw_tasks, Sequence):
            return None
        raw_now = raw.get("time_now", 0.0)
        if isinstance(raw_now, bool):
            return None
        try:
            now = float(raw_now)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(now):
            return None
        completed = {str(x) for x in (raw.get("completed_tasks") or ())}

        units: list[WorkerUnitSpec] = []
        for u in raw_units:
            if not isinstance(u, Mapping) or "unit_id" not in u:
                continue
            pos = TemporalResourceScheduler._parse_finite_pos(u.get("pos", (0.0, 0.0)))
            try:
                cap = float(u.get("capacity", 1.0))
                avail = float(u.get("available_at", now))
            except (TypeError, ValueError):
                return None
            if pos is None or not math.isfinite(cap) or cap < 0.0 or not math.isfinite(avail):
                return None
            units.append(
                WorkerUnitSpec(
                    unit_id=str(u["unit_id"]),
                    capacity=cap,
                    available_at=avail,
                    pos=pos,
                )
            )

        tasks: list[TemporalTaskSpec] = []
        for t in raw_tasks:
            if not isinstance(t, Mapping) or "task_id" not in t:
                continue
            tid = str(t["task_id"])
            if tid in completed:
                continue
            pos = TemporalResourceScheduler._parse_finite_pos(t.get("pos", (0.0, 0.0)))
            try:
                demand = float(t.get("demand", 0.0))
                duration = float(t.get("duration", 1.0))
                earliest = float(t.get("earliest", now))
                deadline = float(t.get("deadline", float("inf")))
                utility = float(t.get("utility", 1.0))
            except (TypeError, ValueError):
                return None
            if (
                pos is None
                or not math.isfinite(demand)
                or demand < 0.0
                or not math.isfinite(duration)
                or duration < 0.0
                or not math.isfinite(earliest)
                or math.isnan(deadline)
                or not math.isfinite(utility)
            ):
                return None
            preds = tuple(str(p) for p in (t.get("predecessors") or ()))
            tasks.append(
                TemporalTaskSpec(
                    task_id=tid,
                    demand=demand,
                    duration=duration,
                    earliest=earliest,
                    deadline=deadline,
                    utility=utility,
                    predecessors=preds,
                    pos=pos,
                )
            )
        return now, units, tasks, completed

    def solve_assignment(self, raw_spec: Mapping[str, Any]) -> dict[str, Any] | None:
        """Compute slack-aware MILP assignment ``{unit_id: task_id}`` respecting STN feasibility."""
        parsed = self._parse_scheduling(raw_spec)
        if parsed is None:
            return None
        now, units, tasks, completed = parsed
        if not units or not tasks:
            return None
        raw_speed = raw_spec.get("travel_speed", 1.0)
        if isinstance(raw_speed, bool):
            return None
        try:
            speed = float(raw_speed)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(speed) or speed <= 0.0:
            return None

        # 1. Propagate STN windows over remaining tasks using predecessor duration & latest start
        tasks_by_id = {t.task_id: t for t in tasks}
        stn = SimpleTemporalNetwork()
        for t in tasks:
            latest_start = (t.deadline - t.duration) if math.isfinite(t.deadline) else float("inf")
            stn.add_window(t.task_id, max(now, t.earliest), latest_start)
            for pred in t.predecessors:
                if pred in completed:
                    continue
                pred_spec = tasks_by_id.get(pred)
                if pred_spec is None:
                    return {"assignments": {}, "status": "infeasible_stn"}
                stn.add_precedence(pred, t.task_id, pred_spec.duration)
        windows = stn.solve_windows()
        if windows is None:
            return {"assignments": {}, "status": "infeasible_stn"}

        # Filter immediately executable tasks (predecessors completed)
        ready_tasks = [t for t in tasks if all(p in completed for p in t.predecessors)]
        if not ready_tasks:
            return {"assignments": {}, "status": "blocked_by_predecessors"}

        # Only consider units currently free at `now`
        idle_units = [u for u in units if u.available_at <= now + 1e-6]
        if not idle_units:
            return {"assignments": {}, "status": "busy"}

        n_u = len(idle_units)
        n_t = len(ready_tasks)

        # Build binary assignment variables x_{u, t} in {0, 1}
        n_vars = n_u * n_t
        c_obj = np.zeros(n_vars, dtype=float)
        ub = np.ones(n_vars, dtype=float)

        for ui, unit in enumerate(idle_units):
            for ti, task in enumerate(ready_tasks):
                v_idx = ui * n_t + ti
                travel = math.hypot(task.pos[0] - unit.pos[0], task.pos[1] - unit.pos[1]) / speed
                win_earliest, win_latest = windows[task.task_id]
                eta = max(now + travel, task.earliest, win_earliest)
                finish = eta + task.duration
                if (
                    not math.isfinite(eta)
                    or not math.isfinite(finish)
                    or task.demand > unit.capacity + 1e-6
                    or eta > win_latest + 1e-6
                    or finish > task.deadline + 1e-6
                ):
                    ub[v_idx] = 0.0
                    c_obj[v_idx] = 1e6
                    continue
                slack = max(0.5, win_latest - eta) if math.isfinite(win_latest) else 10.0
                urgency = 2.0 / max(1.0, slack)
                c_obj[v_idx] = travel * 0.25 - (task.utility + urgency)

        if not np.any(ub > 0.5):
            return {"assignments": {}, "status": "infeasible_window_or_capacity"}

        # Row constraints:
        #   - Each unit takes at most 1 task: sum_t x_{u, t} <= 1
        #   - Each task goes to at most 1 unit: sum_u x_{u, t} <= 1
        A_rows: list[np.ndarray] = []
        b_ub: list[float] = []
        for ui in range(n_u):
            row = np.zeros(n_vars, dtype=float)
            row[ui * n_t : (ui + 1) * n_t] = 1.0
            A_rows.append(row)
            b_ub.append(1.0)
        for ti in range(n_t):
            row = np.zeros(n_vars, dtype=float)
            row[ti::n_t] = 1.0
            A_rows.append(row)
            b_ub.append(1.0)

        A_mat = np.vstack(A_rows)
        constraints = LinearConstraint(A_mat, -np.inf, np.asarray(b_ub, dtype=float))
        res = milp(
            c=c_obj,
            integrality=np.ones(n_vars, dtype=int),
            bounds=Bounds(np.zeros(n_vars, dtype=float), ub),
            constraints=constraints,
        )
        if not res.success or res.x is None:
            return None

        assignments: dict[str, str] = {}
        for ui, unit in enumerate(idle_units):
            for ti, task in enumerate(ready_tasks):
                if res.x[ui * n_t + ti] > 0.5:
                    assignments[unit.unit_id] = task.task_id
        if not assignments:
            status = "unassigned"
        elif len(assignments) < len(ready_tasks):
            status = "partial"
        else:
            status = "optimal"
        return {
            "assignments": assignments,
            "objective": float(res.fun),
            "status": status,
        }

    @staticmethod
    def solve_continuous_flow(raw_flow: Mapping[str, Any]) -> dict[str, Any] | None:
        """Solve minimum-cost conserved flow LP ``min c^T f  s.t. A_eq f = b_eq, lb <= f <= ub``."""
        c_vec = raw_flow.get("costs")
        A_eq = raw_flow.get("A_eq")
        b_eq = raw_flow.get("b_eq")
        bounds = raw_flow.get("bounds")
        if c_vec is None or A_eq is None or b_eq is None:
            return None

        try:
            c_arr = np.asarray(c_vec, dtype=float).ravel()
            A_arr = np.asarray(A_eq, dtype=float)
            b_arr = np.asarray(b_eq, dtype=float).ravel()
            A_ub_raw = raw_flow.get("A_ub")
            b_ub_raw = raw_flow.get("b_ub")
            A_ub = np.asarray(A_ub_raw, dtype=float) if A_ub_raw is not None else None
            b_ub = np.asarray(b_ub_raw, dtype=float).ravel() if b_ub_raw is not None else None
        except (TypeError, ValueError):
            return None

        if not (
            np.all(np.isfinite(c_arr)) and np.all(np.isfinite(A_arr)) and np.all(np.isfinite(b_arr))
        ):
            return None
        if A_ub is not None and not np.all(np.isfinite(A_ub)):
            return None
        if b_ub is not None and not np.all(np.isfinite(b_ub)):
            return None

        try:
            res = linprog(
                c=c_arr,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_arr,
                b_eq=b_arr,
                bounds=bounds if bounds is not None else (0.0, None),
                method="highs",
            )
        except ValueError:
            return None
        if not res.success or res.x is None:
            return None
        return {
            "flow": [round(float(v), 5) for v in res.x],
            "cost": round(float(res.fun), 5),
            "status": "optimal",
        }

    def plan(self, observation: Any) -> dict[str, Any] | None:
        """Dispatch either temporal assignment MILP or continuous flow LP from metadata."""
        meta = getattr(observation, "metadata", None)
        if not isinstance(meta, Mapping):
            return None
        sched_spec = meta.get("scheduling_problem")
        if isinstance(sched_spec, Mapping):
            sol = self.solve_assignment(sched_spec)
            if sol is not None:
                return {"kind": "assignment", "solution": sol}
        flow_spec = meta.get("resource_flow")
        if isinstance(flow_spec, Mapping):
            sol_f = self.solve_continuous_flow(flow_spec)
            if sol_f is not None:
                return {"kind": "flow", "solution": sol_f}
        return None


__all__ = [
    "SimpleTemporalNetwork",
    "TemporalResourceScheduler",
    "TemporalTaskSpec",
    "WorkerUnitSpec",
]
