"""Simulated Multi-Unit Temporal Dispatch (STN+MILP) and Microgrid Flow (LP) environments."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass
class FleetUnitState:
    unit_id: str
    capacity: float
    pos: tuple[float, float]
    available_at: float = 0.0
    assigned_task: str | None = None
    finish_at: float = 0.0
    target_pos: tuple[float, float] | None = None


@dataclass
class DispatchTaskState:
    task_id: str
    demand: float
    duration: float
    earliest: float
    deadline: float
    utility: float
    pos: tuple[float, float]
    predecessors: tuple[str, ...] = ()


@dataclass
class MultiUnitDispatchFlowEnv:
    """Two-mode resource scheduler simulator:

    - ``fleet_stn``: multi-truck capacity/precedence/deadline pickup-delivery dispatch.
    - ``energy_flow``: multi-bus generator + storage continuous flow LP conservation.
    """

    mode: str = "fleet_stn"
    max_steps: int = 35
    seed: int = 0

    time_now: float = 0.0
    travel_speed: float = 2.0
    units: list[FleetUnitState] = field(default_factory=list)
    tasks: list[DispatchTaskState] = field(default_factory=list)
    completed_tasks: set[str] = field(default_factory=set)
    in_progress_tasks: set[str] = field(default_factory=set)
    missed_deadlines: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    # Energy flow state
    step_idx: int = 0
    battery_soc: float = 5.0
    battery_max: float = 12.0
    total_energy_cost: float = 0.0
    max_balance_residual: float = 0.0

    def reset(self, *, seed: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self.seed = seed
        rng = random.Random(self.seed)
        self.time_now = 0.0
        self.completed_tasks = set()
        self.in_progress_tasks = set()
        self.missed_deadlines = 0
        self.history = []
        self.step_idx = 0
        self.battery_soc = 5.0
        self.total_energy_cost = 0.0
        self.max_balance_residual = 0.0

        if self.mode == "energy_flow":
            return self._observe(), {"mode": self.mode}

        self.units = [
            FleetUnitState("truck_heavy", capacity=10.0, pos=(0.0, 0.0)),
            FleetUnitState("truck_medium", capacity=6.0, pos=(2.0, 2.0)),
            FleetUnitState("truck_light", capacity=3.5, pos=(4.0, 1.0)),
        ]
        # Build 4 paired pickup -> dropoff tasks with guaranteed feasible windows
        self.tasks = []
        for idx in range(4):
            px, py = round(rng.uniform(1.0, 6.0), 1), round(rng.uniform(1.0, 6.0), 1)
            dx, dy = round(rng.uniform(3.0, 8.0), 1), round(rng.uniform(3.0, 8.0), 1)
            demand = [8.5, 5.0, 2.5, 4.5][idx]
            pick_id = f"pick_{idx}"
            drop_id = f"drop_{idx}"
            self.tasks.append(
                DispatchTaskState(
                    task_id=pick_id,
                    demand=demand,
                    duration=2.0,
                    earliest=0.0,
                    deadline=18.0 + idx * 3.0,
                    utility=5.0,
                    pos=(px, py),
                )
            )
            self.tasks.append(
                DispatchTaskState(
                    task_id=drop_id,
                    demand=demand,
                    duration=2.0,
                    earliest=2.0,
                    deadline=28.0 + idx * 3.0,
                    utility=7.0,
                    pos=(dx, dy),
                    predecessors=(pick_id,),
                )
            )
        return self._observe(), {"mode": self.mode}

    def _build_energy_flow_spec(self) -> dict[str, Any]:
        # Variables: [solar, gen_gas, grid_import, bat_discharge, bat_charge, line_loss]
        # Balance equation: solar + gen_gas + grid_import + bat_discharge - bat_charge - line_loss = load_demand
        # Second eq: solar - line_loss >=/==: let 0.05 * solar - line_loss = 0 (5% inverter/line loss on solar)
        t = self.step_idx
        phase = t % 12
        solar_cap = max(1.0, round(10.0 * max(0.0, math.sin(math.pi * phase / 11.0)), 2))
        load_demand = round(9.0 + 7.0 * (0.5 - 0.5 * math.cos(2.0 * math.pi * phase / 12.0)), 2)
        discharge_cap = min(4.0, max(0.0, self.battery_soc))
        charge_cap = min(4.0, max(0.0, self.battery_max - self.battery_soc))
        # Costs vary slightly over day (off-peak grid cheaper early, expensive midday/evening)
        grid_cost = 6.0 if 4 <= phase <= 9 else 2.2
        return {
            "load_demand": load_demand,
            "solar_cap": solar_cap,
            "battery_soc": round(self.battery_soc, 3),
            "costs": [0.4, 3.5, grid_cost, 0.8, 0.2, 0.0],
            "A_eq": [
                [1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
                [0.05, 0.0, 0.0, 0.0, 0.0, -1.0],
            ],
            "b_eq": [load_demand, 0.0],
            "bounds": [
                (0.0, solar_cap),
                (0.0, 15.0),
                (0.0, 15.0),
                (0.0, discharge_cap),
                (0.0, charge_cap),
                (0.0, solar_cap),
            ],
        }

    def _observe(self) -> dict[str, Any]:
        if self.mode == "energy_flow":
            flow_spec = self._build_energy_flow_spec()
            return {
                "mode": self.mode,
                "step": self.step_idx,
                "battery_soc": self.battery_soc,
                "resource_flow": flow_spec,
            }

        remaining_tasks = [
            t
            for t in self.tasks
            if t.task_id not in self.completed_tasks and t.task_id not in self.in_progress_tasks
        ]
        return {
            "mode": self.mode,
            "time_now": self.time_now,
            "travel_speed": self.travel_speed,
            "units": [
                {
                    "unit_id": u.unit_id,
                    "capacity": u.capacity,
                    "available_at": u.available_at,
                    "pos": [u.pos[0], u.pos[1]],
                }
                for u in self.units
            ],
            "tasks": [
                {
                    "task_id": t.task_id,
                    "demand": t.demand,
                    "duration": t.duration,
                    "earliest": t.earliest,
                    "deadline": t.deadline,
                    "utility": t.utility,
                    "predecessors": list(t.predecessors),
                    "pos": [t.pos[0], t.pos[1]],
                }
                for t in remaining_tasks
            ],
            "completed_tasks": sorted(self.completed_tasks),
        }

    def step(
        self, action_id: Any, params: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        _ = action_id
        params = dict(params or {})

        if self.mode == "energy_flow":
            spec = self._build_energy_flow_spec()
            flow = list(params.get("flow") or [])
            reward = 0.0
            if len(flow) == 6:
                lhs0 = flow[0] + flow[1] + flow[2] + flow[3] - flow[4] - flow[5]
                lhs1 = 0.05 * flow[0] - flow[5]
                res = max(abs(lhs0 - spec["b_eq"][0]), abs(lhs1 - spec["b_eq"][1]))
                self.max_balance_residual = max(self.max_balance_residual, res)
                step_cost = sum(c * v for c, v in zip(spec["costs"], flow, strict=True))
                self.total_energy_cost += step_cost
                self.battery_soc = max(
                    0.0, min(self.battery_max, self.battery_soc + flow[4] - flow[3])
                )
                reward = -step_cost
                self.history.append(
                    {
                        "step": self.step_idx,
                        "load": spec["load_demand"],
                        "solar": flow[0],
                        "gas": flow[1],
                        "grid": flow[2],
                        "soc": self.battery_soc,
                        "residual": res,
                    }
                )
            else:
                self.max_balance_residual = max(self.max_balance_residual, spec["load_demand"])
                reward = -100.0

            self.step_idx += 1
            trunc = self.step_idx >= self.max_steps
            return (
                self._observe(),
                reward,
                False,
                trunc,
                {
                    "mode": self.mode,
                    "total_cost": round(self.total_energy_cost, 3),
                    "max_residual": round(self.max_balance_residual, 6),
                    "success": trunc and self.max_balance_residual < 1e-3,
                },
            )

        # Fleet STN + MILP step
        task_map = {t.task_id: t for t in self.tasks}
        unit_map = {u.unit_id: u for u in self.units}
        assignments = params.get("assignments") or {}
        reward = 0.0

        if isinstance(assignments, dict):
            for uid, tid in assignments.items():
                u = unit_map.get(str(uid))
                t = task_map.get(str(tid))
                if u is None or t is None:
                    continue
                if u.available_at > self.time_now + 1e-6:
                    continue
                if t.task_id in self.completed_tasks or t.task_id in self.in_progress_tasks:
                    continue
                if t.demand > u.capacity + 1e-6:
                    continue
                if not all(p in self.completed_tasks for p in t.predecessors):
                    continue
                travel = math.hypot(t.pos[0] - u.pos[0], t.pos[1] - u.pos[1]) / max(
                    0.1, self.travel_speed
                )
                finish = max(self.time_now + travel, t.earliest) + t.duration
                u.available_at = finish
                u.assigned_task = t.task_id
                u.finish_at = finish
                u.target_pos = t.pos
                self.in_progress_tasks.add(t.task_id)

        self.time_now += 1.0
        for u in self.units:
            if u.assigned_task is not None and self.time_now + 1e-6 >= u.finish_at:
                tid = u.assigned_task
                t = task_map[tid]
                if u.target_pos is not None:
                    u.pos = u.target_pos
                self.in_progress_tasks.discard(tid)
                self.completed_tasks.add(tid)
                if u.finish_at > t.deadline + 1e-6:
                    self.missed_deadlines += 1
                    reward -= 5.0
                else:
                    reward += t.utility
                u.assigned_task = None
                u.target_pos = None

        self.history.append(
            {
                "time": self.time_now,
                "completed": len(self.completed_tasks),
                "missed": self.missed_deadlines,
            }
        )
        all_done = len(self.completed_tasks) >= len(self.tasks)
        trunc = int(self.time_now) >= self.max_steps
        return (
            self._observe(),
            reward,
            all_done,
            trunc,
            {
                "mode": self.mode,
                "completed": len(self.completed_tasks),
                "total_tasks": len(self.tasks),
                "missed_deadlines": self.missed_deadlines,
                "success": all_done and self.missed_deadlines == 0,
            },
        )


__all__ = ["DispatchTaskState", "FleetUnitState", "MultiUnitDispatchFlowEnv"]
