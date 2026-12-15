"""World Context & World Model Scope — Multi-tenant Physical World Identity Containers.

Provides identity isolation for physical environments, devices, entities, and simulation branches,
lifted to declarative CausalPredicates and atomic TransactionOperations.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import BranchMode as CanonicalBranchMode
from hbllm.hcir.world.causal_discovery import CausalPredicate


class BranchMode(StrEnum):
    """Execution branch mode for reality vs simulation isolation."""

    LIVE = CanonicalBranchMode.LIVE.value
    REALITY = CanonicalBranchMode.LIVE.value  # Canonical alias
    SIMULATION = CanonicalBranchMode.SIMULATION.value
    COUNTERFACTUAL = CanonicalBranchMode.SIMULATION.value  # Sub-mode alias
    REPLAY = CanonicalBranchMode.REPLAY.value
    TRAINING = CanonicalBranchMode.TRAINING.value

    @classmethod
    def _missing_(cls, value: object) -> BranchMode | None:
        if isinstance(value, str):
            val_lower = value.lower()
            if val_lower in ("reality", "live"):
                return cls.LIVE
            if val_lower in ("counterfactual", "simulation"):
                return cls.SIMULATION
        return None


def _validate_scope_component(name: str, value: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"WorldModelScope.{name} must be str, got {type(value).__name__}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"WorldModelScope.{name} must be non-empty")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"WorldModelScope.{name} contains control characters")
    return cleaned


def _escape_scope_component(value: str) -> str:
    return value.replace("%", "%25").replace(":", "%3A")


@dataclass(frozen=True)
class WorldModelScope:
    """Multi-tenant isolation scope for world models and predictor weights."""

    tenant_id: str = "default_tenant"
    world_id: str = "default_world"
    device_class: str = "generic_device"
    domain: str = "general"
    prediction_type: str = "state_transition"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "tenant_id", _validate_scope_component("tenant_id", self.tenant_id)
        )
        object.__setattr__(self, "world_id", _validate_scope_component("world_id", self.world_id))
        object.__setattr__(
            self, "device_class", _validate_scope_component("device_class", self.device_class)
        )
        object.__setattr__(self, "domain", _validate_scope_component("domain", self.domain))
        object.__setattr__(
            self,
            "prediction_type",
            _validate_scope_component("prediction_type", self.prediction_type),
        )

    def to_key(self) -> str:
        """Construct collision-free deterministic lookup key for predictor weight management."""
        parts = (
            self.tenant_id,
            self.world_id,
            self.device_class,
            self.domain,
            self.prediction_type,
        )
        return ":".join(_escape_scope_component(p) for p in parts)

    def to_causal_predicate(self) -> CausalPredicate:
        """Export world model scope as a declarative causal predicate."""
        return CausalPredicate(
            variable="world_model_scope",
            operator="==",
            value=self.to_key(),
            relation=self.domain,
            target_entity=self.world_id,
        )


@dataclass(frozen=True)
class WorldContext:
    """Context container isolating physical world state and simulation branch execution."""

    world_id: str = "default_world"
    tenant_id: str = "default_tenant"
    device_id: str | None = None
    entity_ids: Sequence[str] = field(default_factory=tuple)
    branch_mode: BranchMode = BranchMode.LIVE
    timestamp: float = field(default_factory=time.time)

    def is_reality(self) -> bool:
        """Return True if execution mode is live physical reality."""
        return self.branch_mode in (BranchMode.LIVE, BranchMode.REALITY)

    def allows_reality_mutation(self) -> bool:
        """Enforce strict branch isolation invariant: only REALITY branch may mutate live state."""
        return self.branch_mode in (BranchMode.LIVE, BranchMode.REALITY)

    def to_causal_predicate(self) -> CausalPredicate:
        """Export world execution context as a declarative causal predicate."""
        return CausalPredicate(
            variable="world_context",
            operator="==",
            value=self.branch_mode.value,
            relation=self.tenant_id,
            target_entity=self.world_id,
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction establishing world context isolation node."""
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=f"context_{self.world_id}",
                node_data={
                    "id": f"context_{self.world_id}",
                    "node_type": "context",
                    "category": "meta",
                    "world_id": self.world_id,
                    "tenant_id": self.tenant_id,
                    "device_id": self.device_id,
                    "entity_ids": list(self.entity_ids),
                    "branch_mode": self.branch_mode.value,
                    "timestamp": self.timestamp,
                },
            )
        ]
