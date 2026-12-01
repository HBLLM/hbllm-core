"""ARC-AGI and ARC-AGI-3 Cognitive USB Peripheral Driver Adapter."""

from __future__ import annotations

from .arc_driver import ARC3Driver, ArcadeDriver
from .arc_macro_actions import (
    ArcClickCell,
    ArcPrimitiveAction,
    ToggleSwitch,
    arc_macro_plan_synthesis_hook,
    register_arc_macro_actions,
)
from .arc_perception import ARCPerceptionAdapter, PerceptionRegistry, extract_arc_objects
from .constants import ARC_DEFAULT_ACTION_SCHEMAS
from .my_agent import CognitiveAgentAdapter, MyAgent

PerceptionRegistry.register("arc_agi", ARCPerceptionAdapter(), set_default=False)
register_arc_macro_actions()

__all__ = [
    "ARC3Driver",
    "ArcadeDriver",
    "ARCPerceptionAdapter",
    "ArcPrimitiveAction",
    "ArcClickCell",
    "ToggleSwitch",
    "MyAgent",
    "CognitiveAgentAdapter",
    "ARC_DEFAULT_ACTION_SCHEMAS",
    "extract_arc_objects",
]
