"""
Cognitive ABI Contract — HCIR §10.

Defines standard CapabilityCall, CapabilityResult, ABI_VERSION, and CapabilityManifest
metadata interfaces for versioned capability execution across local, cloud, and swarm kernels.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.workspace import BranchMode

ABI_VERSION = "1.0"


class CapabilityStatus(StrEnum):
    """Canonical execution status values for capability results (fail-closed)."""

    SUCCESS = "SUCCESS"
    PARTIAL = "PARTIAL"
    NO_RESULT = "NO_RESULT"
    UNKNOWN = "UNKNOWN"
    INVALID = "INVALID"
    UNSUPPORTED = "UNSUPPORTED"
    UNAVAILABLE = "UNAVAILABLE"
    DENIED = "DENIED"
    CONFLICTED = "CONFLICTED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    CANCELLED = "CANCELLED"
    STALE = "STALE"
    FAILED = "FAILED"
    PERSISTENCE_FAILED = "PERSISTENCE_FAILED"
    PENDING_INTERVENTION = "PENDING_INTERVENTION"
    VALIDATION_FAILED = "VALIDATION_FAILED"


class CapabilityEffectClass(StrEnum):
    """Explicit side-effect class for capability descriptors and invocations."""

    PURE_ALU = "pure_alu"
    SCOPED_READ = "scoped_read"
    PROPOSAL = "proposal"
    STATE_WRITE = "state_write"
    EXTERNAL_ACTION = "external_action"
    LEARNING_PROMOTION = "learning_promotion"


_FAILURE_CAPABILITY_STATUSES: frozenset[CapabilityStatus] = frozenset(
    {
        CapabilityStatus.FAILED,
        CapabilityStatus.DENIED,
        CapabilityStatus.UNAVAILABLE,
        CapabilityStatus.INVALID,
        CapabilityStatus.UNSUPPORTED,
        CapabilityStatus.CANCELLED,
        CapabilityStatus.BUDGET_EXCEEDED,
        CapabilityStatus.STALE,
        CapabilityStatus.PERSISTENCE_FAILED,
        CapabilityStatus.VALIDATION_FAILED,
        CapabilityStatus.UNKNOWN,
    }
)


def normalize_capability_status(raw: Any) -> CapabilityStatus:
    """Normalize a status string/enum to ``CapabilityStatus``, failing closed to ``UNKNOWN``."""
    if isinstance(raw, CapabilityStatus):
        return raw
    if not isinstance(raw, str):
        return CapabilityStatus.UNKNOWN
    key = raw.strip().upper()
    if key in ("OK", "COMPLETED"):
        return CapabilityStatus.SUCCESS
    if key == "ERROR":
        return CapabilityStatus.FAILED
    if key == "REFUSED":
        return CapabilityStatus.DENIED
    try:
        return CapabilityStatus(key)
    except ValueError:
        return CapabilityStatus.UNKNOWN


def is_failure_capability_status(raw: Any) -> bool:
    """Return True if *raw* represents a failure, denial, or unknown status."""
    return normalize_capability_status(raw) in _FAILURE_CAPABILITY_STATUSES


@dataclass
class CapabilityCall:
    """Standard capability call invocation structure."""

    capability_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    abi_version: str = ABI_VERSION
    context_id: str = field(default_factory=lambda: f"ctx_{uuid.uuid4().hex[:12]}")
    tenant_id: str | None = None
    principal_id: str | None = None
    mode: BranchMode = BranchMode.LIVE
    deadline_mono: float | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class CapabilityResult:
    """Standardized result returned by capability executions (fails closed to UNKNOWN)."""

    capability_name: str
    status: str = CapabilityStatus.UNKNOWN
    output: Any = None
    abi_version: str = ABI_VERSION
    receipt_id: str = field(default_factory=lambda: f"rcpt_{uuid.uuid4().hex[:12]}")
    mutations: list[dict[str, Any]] = field(default_factory=list)
    effect_class: CapabilityEffectClass = CapabilityEffectClass.PURE_ALU
    evidence_ids: tuple[str, ...] = ()
    snapshot_digest: str | None = None
    error: str | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class CapabilityManifest:
    """Executable metadata describing capability authorization, owner, and sandboxing rules."""

    name: str
    owner: str = "HCIR"
    version: str = "1.0"
    authority: str = "cognitive"
    fallback_backend: str | None = None
    tenant_required: bool = True
    allowed_modes: list[BranchMode] = field(
        default_factory=lambda: [
            BranchMode.LIVE,
            BranchMode.SIMULATION,
            BranchMode.REPLAY,
            BranchMode.TRAINING,
        ]
    )
    effect_class: CapabilityEffectClass = CapabilityEffectClass.SCOPED_READ
    deterministic: bool = False
    max_timeout_s: float = 30.0
    sandbox: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)
