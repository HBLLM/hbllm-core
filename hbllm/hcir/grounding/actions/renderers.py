from __future__ import annotations

import math
import time
import uuid
from typing import Any, Protocol, runtime_checkable

from hbllm.hcir.grounding.contracts.actions import (
    RenderedActionPayload,
    SymbolicActionIntent,
)

MAX_TRAJECTORY_WAYPOINTS: int = 256
MAX_STEP_DISTANCE: float = 10_000.0


@runtime_checkable
class ActionRenderer(Protocol):
    """Protocol for pure functional transformations from SymbolicActionIntent to RenderedActionPayload."""

    @property
    def renderer_name(self) -> str: ...

    def can_render(self, intent: SymbolicActionIntent) -> bool: ...

    def render(
        self, intent: SymbolicActionIntent, context: dict[str, Any] | None = None
    ) -> RenderedActionPayload: ...


class KinematicRenderer:
    """Renders high-level spatial intents into physical motion waypoints and trajectories."""

    @property
    def renderer_name(self) -> str:
        return "KinematicRenderer"

    def can_render(self, intent: SymbolicActionIntent) -> bool:
        return intent.action_type.upper() in (
            "NAVIGATE_TO",
            "MOVE",
            "GRASP",
            "PUSH",
            "PLACE",
            "MANIPULATE",
        )

    def render(
        self, intent: SymbolicActionIntent, context: dict[str, Any] | None = None
    ) -> RenderedActionPayload:
        ctx = context or {}
        if "target_position" not in ctx:
            raise ValueError(
                f"KinematicRenderer requires explicit 'target_position' in context for {intent.intent_id} (MM-022)"
            )
        target_pos = ctx["target_position"]
        if (
            not isinstance(target_pos, (tuple, list))
            or len(target_pos) < 2
            or not all(
                not isinstance(c, bool) and isinstance(c, (int, float)) and math.isfinite(float(c))
                for c in target_pos
            )
        ):
            raise ValueError(
                f"KinematicRenderer requires explicit finite 'target_position' (>=2 coords) for {intent.intent_id} (MM-022)"
            )
        curr_pos = ctx.get("current_position", (0.0, 0.0))
        if (
            not isinstance(curr_pos, (tuple, list))
            or len(curr_pos) < 2
            or not all(
                not isinstance(c, bool) and isinstance(c, (int, float)) and math.isfinite(float(c))
                for c in curr_pos
            )
        ):
            raise ValueError(
                f"KinematicRenderer requires finite 'current_position' for {intent.intent_id} (MM-022)"
            )
        speed = float(intent.parameters.get("speed", 1.0))
        if not math.isfinite(speed) or speed <= 0.0:
            raise ValueError(
                f"KinematicRenderer requires finite positive 'speed' for {intent.intent_id} (MM-022)"
            )

        dx = target_pos[0] - curr_pos[0]
        dy = target_pos[1] - curr_pos[1]
        dist = math.sqrt(dx * dx + dy * dy)
        if not math.isfinite(dist) or dist > MAX_STEP_DISTANCE:
            raise ValueError(
                f"KinematicRenderer step distance {dist:.2f} exceeds MAX_STEP_DISTANCE {MAX_STEP_DISTANCE} (MM-022)"
            )
        duration = dist / max(0.1, speed)

        # Generate bounded linear interpolation waypoints
        num_waypoints = min(MAX_TRAJECTORY_WAYPOINTS, max(2, int(dist * 2)))
        waypoints = [
            (
                curr_pos[0] + (dx * i) / (num_waypoints - 1),
                curr_pos[1] + (dy * i) / (num_waypoints - 1),
            )
            for i in range(num_waypoints)
        ]

        payload_data = {
            "trajectory_waypoints": waypoints,
            "target_coordinates": target_pos,
            "command": intent.action_type.lower(),
            "target_entity_id": intent.target_ref.id,
            "speed": speed,
            "gripper_state": intent.parameters.get(
                "gripper_state", "closed" if intent.action_type.upper() == "GRASP" else "open"
            ),
        }

        return RenderedActionPayload(
            payload_id=f"payload_kin_{uuid.uuid4().hex[:8]}",
            intent_id=intent.intent_id,
            renderer_name=self.renderer_name,
            execution_channel="kinematic_actuator",
            payload_data=payload_data,
            estimated_duration_s=duration,
            created_at=time.time(),
        )


class GuiRenderer:
    """Renders virtual and user interface actions (click, type, select)."""

    @property
    def renderer_name(self) -> str:
        return "GuiRenderer"

    def can_render(self, intent: SymbolicActionIntent) -> bool:
        return intent.action_type.upper() in (
            "CLICK",
            "TYPE",
            "SELECT",
            "SCROLL",
            "DRAG",
        )

    def render(
        self, intent: SymbolicActionIntent, context: dict[str, Any] | None = None
    ) -> RenderedActionPayload:
        ctx = context or {}
        if "element_bbox" not in ctx:
            raise ValueError(
                f"GuiRenderer requires explicit 'element_bbox' in context for {intent.intent_id} (MM-022)"
            )
        element_bbox = ctx["element_bbox"]
        if (
            not isinstance(element_bbox, (tuple, list))
            or len(element_bbox) != 4
            or not all(
                not isinstance(c, bool) and isinstance(c, (int, float)) and math.isfinite(float(c))
                for c in element_bbox
            )
            or float(element_bbox[2]) <= 0.0
            or float(element_bbox[3]) <= 0.0
        ):
            raise ValueError(
                f"GuiRenderer requires finite 4-tuple 'element_bbox' with positive width/height for {intent.intent_id} (MM-022)"
            )
        target_x = element_bbox[0] + element_bbox[2] / 2.0
        target_y = element_bbox[1] + element_bbox[3] / 2.0

        payload_data = {
            "ui_action": intent.action_type.lower(),
            "coordinates": (target_x, target_y),
            "target_coordinates": (target_x, target_y),
            "element_id": intent.target_ref.id,
            "text": intent.parameters.get("text", ""),
            "button": intent.parameters.get("button", "left"),
        }

        return RenderedActionPayload(
            payload_id=f"payload_gui_{uuid.uuid4().hex[:8]}",
            intent_id=intent.intent_id,
            renderer_name=self.renderer_name,
            execution_channel="gui_event_stream",
            payload_data=payload_data,
            estimated_duration_s=0.1,
            created_at=time.time(),
        )


class DialogueRenderer:
    """Renders communicative, speech, and textual interaction actions."""

    @property
    def renderer_name(self) -> str:
        return "DialogueRenderer"

    def can_render(self, intent: SymbolicActionIntent) -> bool:
        return intent.action_type.upper() in (
            "INFORM",
            "ASK",
            "WARN",
            "CONFIRM",
            "EXPLAIN",
        )

    def render(
        self, intent: SymbolicActionIntent, context: dict[str, Any] | None = None
    ) -> RenderedActionPayload:
        import re as _re

        ctx = context or {}
        template = str(intent.parameters.get("template", "") or "")
        message = str(intent.parameters.get("message", "") or "")
        realization_verified = False

        if not message and template:
            # MM-022: Safe single-pass placeholder substitution (no Python format-string attribute access).
            def _sub(match: _re.Match[str]) -> str:
                key = match.group(1)
                return str(ctx[key]) if key in ctx else match.group(0)

            message = _re.sub(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}", _sub, template)
        elif not message:
            message = f"{intent.action_type}: {intent.target_ref.id}"

        payload_data = {
            "dialogue_act": intent.action_type.lower(),
            "text": message,
            "utterance_text": message,
            "addressed_to": intent.target_ref.id,
            "tone": intent.parameters.get("tone", "neutral"),
            "realization_verified": realization_verified,
            "realization_kind": "safe_placeholder_template" if template else "direct_text",
        }

        return RenderedActionPayload(
            payload_id=f"payload_dlg_{uuid.uuid4().hex[:8]}",
            intent_id=intent.intent_id,
            renderer_name=self.renderer_name,
            execution_channel="speech_tts_channel",
            payload_data=payload_data,
            estimated_duration_s=max(0.5, len(message) * 0.05),
            created_at=time.time(),
        )


_KINEMATIC_ACTIONS = frozenset({"NAVIGATE_TO", "MOVE", "GRASP", "PUSH", "PLACE", "MANIPULATE"})
_GUI_ACTIONS = frozenset({"CLICK", "TYPE", "SELECT", "SCROLL", "DRAG"})
_DIALOGUE_ACTIONS = frozenset({"INFORM", "ASK", "WARN", "CONFIRM", "EXPLAIN"})
_NOOP_ACTIONS = frozenset({"WAIT", "NOOP", "HOLD", "IDLE", "OBSERVE"})


class NoOpRenderer:
    """Renders explicit wait/no-op actions without fabricating spatial coordinates."""

    @property
    def renderer_name(self) -> str:
        return "NoOpRenderer"

    def can_render(self, intent: SymbolicActionIntent) -> bool:
        return intent.action_type.upper() in _NOOP_ACTIONS

    def render(
        self, intent: SymbolicActionIntent, context: dict[str, Any] | None = None
    ) -> RenderedActionPayload:
        del context
        payload_data = {
            "command": intent.action_type.lower(),
            "is_noop": True,
            "target_entity_id": intent.target_ref.id,
            "speed": 0.0,
        }
        return RenderedActionPayload(
            payload_id=f"payload_noop_{uuid.uuid4().hex[:8]}",
            intent_id=intent.intent_id,
            renderer_name=self.renderer_name,
            execution_channel="noop_channel",
            payload_data=payload_data,
            estimated_duration_s=0.0,
            created_at=time.time(),
        )


class DiscreteDeviceRenderer:
    """Renders explicitly declared discrete device actions without fabricating spatial poses."""

    @property
    def renderer_name(self) -> str:
        return "DiscreteDeviceRenderer"

    def can_render(self, intent: SymbolicActionIntent) -> bool:
        if not bool(intent.context.get("discrete_action_declared")):
            return False
        act = intent.action_type.upper()
        return (
            act not in _KINEMATIC_ACTIONS
            and act not in _GUI_ACTIONS
            and act not in _DIALOGUE_ACTIONS
        )

    def render(
        self, intent: SymbolicActionIntent, context: dict[str, Any] | None = None
    ) -> RenderedActionPayload:
        del context
        raw_speed = intent.parameters.get("speed", 0.0)
        if isinstance(raw_speed, bool) or not isinstance(raw_speed, (int, float)):
            raise ValueError(
                f"DiscreteDeviceRenderer requires numeric 'speed' for {intent.intent_id}"
            )
        speed = float(raw_speed)
        if not math.isfinite(speed) or speed < 0.0:
            raise ValueError(
                f"DiscreteDeviceRenderer requires finite non-negative 'speed' for {intent.intent_id}"
            )
        payload_data = {
            "command": intent.action_type.lower(),
            "action_id": intent.context.get("action_id", intent.action_type),
            "parameters": dict(intent.parameters),
            "target_entity_id": intent.target_ref.id,
            "speed": speed,
        }
        return RenderedActionPayload(
            payload_id=f"payload_dev_{uuid.uuid4().hex[:8]}",
            intent_id=intent.intent_id,
            renderer_name=self.renderer_name,
            execution_channel="discrete_device_actuator",
            payload_data=payload_data,
            estimated_duration_s=0.0,
            created_at=time.time(),
        )
