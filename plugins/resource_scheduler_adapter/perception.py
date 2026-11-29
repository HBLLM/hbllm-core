"""Perception lifter mapping Temporal Dispatch & Flow observations to HCIR SymbolicObservation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from hbllm.hcir.planning.universal import SymbolicObservation


class ResourceSchedulerPerceptionLifter:
    """Translates raw dispatch or resource-flow dictionaries into domain-blind HCIR observations."""

    def lift(
        self,
        raw_obs: Mapping[str, Any],
        *,
        terminated: bool = False,
        truncated: bool = False,
        step_index: int = 0,
    ) -> SymbolicObservation:
        mode = str(raw_obs.get("mode", "fleet_stn"))
        facts: dict[str, Any] = {"mode": mode, "step": int(step_index)}
        meta: dict[str, Any] = {
            "terminal": bool(terminated),
            "truncated": bool(truncated),
        }

        if mode == "energy_flow" and isinstance(raw_obs.get("resource_flow"), Mapping):
            flow_spec = dict(raw_obs["resource_flow"])
            facts["load_demand"] = round(float(flow_spec.get("load_demand", 0.0)), 2)
            facts["battery_soc"] = round(float(raw_obs.get("battery_soc", 0.0)), 2)
            meta["resource_flow"] = flow_spec
        else:
            facts["time_now"] = round(float(raw_obs.get("time_now", 0.0)), 1)
            facts["completed_count"] = len(raw_obs.get("completed_tasks") or ())
            facts["remaining_count"] = len(raw_obs.get("tasks") or ())
            meta["scheduling_problem"] = {
                "time_now": float(raw_obs.get("time_now", 0.0)),
                "travel_speed": float(raw_obs.get("travel_speed", 1.0)),
                "units": list(raw_obs.get("units") or ()),
                "tasks": list(raw_obs.get("tasks") or ()),
                "completed_tasks": list(raw_obs.get("completed_tasks") or ()),
            }

        return SymbolicObservation(
            facts=facts,
            available_actions=("dispatch_schedule",),
            metadata=meta,
        )


__all__ = ["ResourceSchedulerPerceptionLifter"]
