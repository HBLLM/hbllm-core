"""HCIR Perceptual & Symbolic Observation Protocol.

Domain-neutral observation, boundary, and lifecycle types shared between connected
agents/adapters and the HBLLM Cognitive Core. Contains zero assumptions about grids,
backgrounds, walkable paths, barriers, or spatial coordinates.
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable

PlaceLocus = tuple[int, int]


def format_locus(locus: tuple[int, int] | None) -> str:
    """Format an optional 2D tuple coordinate string consistently."""
    return f"({locus[0]},{locus[1]})" if locus is not None else "none"


class TerminalSignal(StrEnum):
    """Domain-agnostic terminal feedback signal."""

    SUCCESS = "success"
    FAILURE = "failure"
    TIMEOUT = "timeout"


class EpistemicPhase(StrEnum):
    """Cognitive lifecycle phases for autonomous planning and skill execution."""

    MOTOR_GROUNDING = "motor_grounding"
    EPISTEMIC_EXPLORATION = "epistemic_exploration"
    EPISTEMIC_PROBE = "epistemic_probe"
    MENTAL_SIMULATION = "mental_simulation"
    EXPLOITATION = "exploitation"
    EXPLOITING = "exploitation"
    REPLANNING = "replanning"


@dataclass(frozen=True)
class ActuatorSchema:
    """Typed action/actuator description supplied by environment adapters."""

    actuator_id: str
    kind: Literal["discrete", "point", "none", "structured", "continuous"] = "discrete"
    params: Mapping[str, Any] = field(default_factory=dict)
    valid_targets: Sequence[Any] | None = None
    bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)


@runtime_checkable
class ObservationProtocol(Protocol):
    """Domain-neutral structural protocol satisfied by symbolic or sensory observations."""

    @property
    def available_actions(self) -> Sequence[Any]: ...

    @property
    def entities(self) -> Sequence[Any]: ...

    @property
    def context_id(self) -> str: ...

    @property
    def episode_id(self) -> str: ...

    @property
    def metadata(self) -> Mapping[str, Any]: ...

    @property
    def terminal(self) -> TerminalSignal | None: ...


@dataclass(frozen=True)
class EmbodiedObservation:
    """Universal domain-agnostic observation consumed by Core."""

    lattice: Any | None = None  # Opaque adapter payload (e.g. array, dict, tree)
    facts: Mapping[str, Any] = field(default_factory=dict)
    entities: Sequence[Any] = ()
    available_actions: Sequence[Any] = ()
    candidate_bindings: Sequence[tuple[Any, dict[str, Any] | None]] = ()
    goals: Sequence[Any] = ()
    goal_distance: float | None = None
    state_signature: bytes | None = None
    terminal: TerminalSignal | None = None
    context_id: str = "default_context"
    episode_id: str = "0"
    metadata: Mapping[str, Any] = field(default_factory=dict)
    actuators: Sequence[ActuatorSchema] = field(default_factory=list)


class EpisodeBoundaryKind(StrEnum):
    """Typed episode lifecycle boundaries."""

    DEATH = "death"
    GOAL_REACHED = "goal_reached"
    LEVEL_COMPLETE = "level_complete"
    CONTEXT_RESET = "context_reset"


class RetentionPolicy(StrEnum):
    """Retained state scope across boundary kinds."""

    EPISODE_LOCAL = "episode_local"
    LEVEL_LOCAL = "episode_local"
    CONTEXT_LOCAL = "context_local"
    LIFELONG = "lifelong"


def apply_boundary_retention(owner: Any, boundary: Any) -> None:
    """Generic per-field retention for stateful subsystems."""
    retention: dict[str, RetentionPolicy] = getattr(owner, "FIELD_RETENTION", {}) or {}
    if not retention:
        return
    kind = getattr(boundary, "kind", boundary)
    is_context_reset = kind in (
        EpisodeBoundaryKind.CONTEXT_RESET,
        "context_reset",
        "reset",
    ) or not getattr(boundary, "retain_dynamics", True)
    is_episode_transition = is_context_reset or kind in (
        EpisodeBoundaryKind.GOAL_REACHED,
        EpisodeBoundaryKind.LEVEL_COMPLETE,
        "goal_reached",
        "level_complete",
        EpisodeBoundaryKind.DEATH,
        "death",
    )
    if not is_episode_transition:
        return
    for field_name, policy in retention.items():
        should_clear = policy == RetentionPolicy.EPISODE_LOCAL or (
            policy == RetentionPolicy.CONTEXT_LOCAL and is_context_reset
        )
        if not should_clear or not hasattr(owner, field_name):
            continue
        cur = getattr(owner, field_name)
        if isinstance(cur, (set, dict, list, deque)):
            cur.clear()
        elif isinstance(cur, (int, float)):
            setattr(owner, field_name, type(cur)())
        else:
            setattr(owner, field_name, None)


@dataclass(frozen=True)
class EpisodeBoundary:
    """Explicit episode lifecycle boundary marker."""

    kind: EpisodeBoundaryKind | Literal["reset", "context_change", "retry"] = (
        EpisodeBoundaryKind.CONTEXT_RESET
    )
    retain_dynamics: bool = True
    same_level: bool | None = None
    same_context: bool | None = None

    def __post_init__(self) -> None:
        if self.same_context is not None:
            resolved = bool(self.same_context)
        elif self.same_level is not None:
            resolved = bool(self.same_level)
        else:
            resolved = bool(
                self.retain_dynamics and self.kind in (EpisodeBoundaryKind.DEATH, "death", "retry")
            )
        object.__setattr__(self, "same_level", resolved)
        object.__setattr__(self, "same_context", resolved)

    @property
    def is_same_context(self) -> bool:
        return bool(self.same_context if self.same_context is not None else self.same_level)


def resolve_boundary_flags(boundary: Any) -> tuple[Any, bool, bool]:
    """Return ``(kind, retain_dynamics, is_same_context)`` for a boundary marker or kind."""
    if isinstance(boundary, EpisodeBoundary):
        retain_dyn = bool(boundary.retain_dynamics)
        return boundary.kind, retain_dyn, bool(boundary.is_same_context and retain_dyn)
    kind = boundary
    is_same_ctx = kind in (EpisodeBoundaryKind.DEATH, "death", "retry")
    return kind, True, is_same_ctx


def hash_payload_signature(payload: Any) -> bytes:
    """Hash any opaque observation payload into a compact deterministic digest."""
    if hasattr(payload, "tobytes"):
        return hashlib.blake2b(payload.tobytes(), digest_size=12).digest()
    return hashlib.blake2b(repr(payload).encode("utf-8"), digest_size=12).digest()
