"""Compatibility facade delegating `SymbolicRulePlanner` to `UniversalSymbolicPlanner`."""

from __future__ import annotations

from hbllm.hcir.planning.universal import (
    ActionSchema,
    ExperienceRecord,
    SymbolicObservation,
    SymbolicTransitionRule,
)
from hbllm.hcir.planning.universal import (
    GoalSpec as SymbolicGoalInvariant,
)
from hbllm.hcir.planning.universal import (
    PlannedExecution as SymbolicPlan,
)
from hbllm.hcir.planning.universal import (
    PlannedStep as SymbolicPlanStep,
)
from hbllm.hcir.planning.universal import (
    UniversalSymbolicPlanner as SymbolicRulePlanner,
)
from hbllm.hcir.planning.universal import (
    canonical_state_signature as grid_state_signature,
)
from hbllm.hcir.planning.universal import (
    compile_symbolic_plan_to_stream as compile_plan_to_stream,
)

__all__ = [
    "ActionSchema",
    "ExperienceRecord",
    "SymbolicGoalInvariant",
    "SymbolicObservation",
    "SymbolicPlan",
    "SymbolicPlanStep",
    "SymbolicRulePlanner",
    "SymbolicTransitionRule",
    "compile_plan_to_stream",
    "grid_state_signature",
]
