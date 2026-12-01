"""ARC-AGI Domain Macro-Actions (Plugin Layer Only)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class MacroAction:
    name: str
    intent: str = "execute"

    def step(
        self, engine: Any, curr_grid: np.ndarray, available_actions: Sequence[Any]
    ) -> tuple[Any, dict[str, Any] | None] | None:
        return (available_actions[0], None) if available_actions else None


@dataclass
class ArcPrimitiveAction(MacroAction):
    action_id: int = 1
    action_data: dict[str, Any] | None = None

    def step(
        self, engine: Any, curr_grid: np.ndarray, available_actions: Sequence[Any]
    ) -> tuple[Any, dict[str, Any] | None] | None:
        return (self.action_id, self.action_data) if self.action_id in available_actions else None


@dataclass
class ArcClickCell(MacroAction):
    target_pos: tuple[int, int] = (0, 0)

    def __init__(self, target_pos: tuple[int, int], description: str = "") -> None:
        super().__init__(name=description or f"ArcClickCell({target_pos})", intent="interact")
        self.target_pos = (int(target_pos[0]), int(target_pos[1]))

    def step(
        self, engine: Any, curr_grid: np.ndarray, available_actions: Sequence[Any]
    ) -> tuple[Any, dict[str, Any] | None] | None:
        if 6 in available_actions:
            return 6, {"x": self.target_pos[1], "y": self.target_pos[0]}
        return (available_actions[0], None) if available_actions else None


@dataclass
class ToggleSwitch(MacroAction):
    switch_pos: tuple[int, int] = (0, 0)
    switch_id: str = ""
    switch_feature: int = 0

    def __init__(
        self,
        switch_pos: tuple[int, int],
        switch_id: str = "",
        switch_feature: int = 0,
        description: str = "",
    ) -> None:
        super().__init__(name=description or f"ToggleSwitch({switch_pos})", intent="interact")
        self.switch_pos = (int(switch_pos[0]), int(switch_pos[1]))
        self.switch_id = switch_id
        self.switch_feature = switch_feature

    def step(
        self, engine: Any, curr_grid: np.ndarray, available_actions: Sequence[Any]
    ) -> tuple[Any, dict[str, Any] | None] | None:
        if 6 in available_actions:
            return 6, {"x": self.switch_pos[1], "y": self.switch_pos[0]}
        return (
            (5, None)
            if 5 in available_actions
            else ((available_actions[0], None) if available_actions else None)
        )


def arc_macro_plan_synthesis_hook(*args: Any, **kwargs: Any) -> list[MacroAction]:
    return []


def register_arc_macro_actions() -> None:
    return None


__all__ = [
    "ArcClickCell",
    "ArcPrimitiveAction",
    "MacroAction",
    "ToggleSwitch",
    "arc_macro_plan_synthesis_hook",
    "register_arc_macro_actions",
]
