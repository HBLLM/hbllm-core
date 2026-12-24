"""
A12 — Cognitive Execution Model: Core Types & Protocol.

This module defines the execution contract for HBLLM's reasoning runtime.
It is the CPU of HBLLM cognition — the layer that makes reasoning
operators composable, deterministic, and resource-aware over immutable
HCIR state.

Architectural Invariants:
    1. A reasoning operator NEVER receives mutable references to HCIR
       state.  It receives frozen snapshots and returns proposed
       transitions.  Only the transaction layer commits.

    2. Given the same HCIR snapshot and the same ReasoningProblem, the
       runtime produces the same operator trace and equivalent cognitive
       result.  (Determinism.)

    3. Every CognitiveResult carries full provenance: evidence → operator
       → input state → inference.  There is no unattributed knowledge.

    4. Operators expose a multi-dimensional selection surface (applicability,
       prerequisites, cost, expected info gain, reliability) that A19 can
       eventually learn to optimize.

Design note (from roadmap):
    LLM-independent ≠ neural-network-free.  SNN, learned models, and
    differentiable components are welcome inside operators — provided they
    obey: model produces result → HCIR transaction proposal → commit.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from hbllm.hcir.workspace import HCIRWorkspaceState

from hbllm.hcir.graph import (
    CognitiveGraph,
    HCIREdge,
    HCIRNode,
    HCIRNodeType,
    NodeLifecycle,
)
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionOperation,
)
from hbllm.hcir.types import (
    Scope,
)

# ═══════════════════════════════════════════════════════════════════════════
# Reasoning Problem Types
# ═══════════════════════════════════════════════════════════════════════════


class ProblemType(StrEnum):
    """Classification of reasoning problems.

    Each type hints to the registry which operators are likely applicable,
    but operators self-select via ``can_handle()``.
    """

    EXPLANATION = "explanation"  # Why did X happen?
    PREDICTION = "prediction"  # What will happen if X?
    CONTRADICTION = "contradiction"  # X and Y conflict — resolve
    CLASSIFICATION = "classification"  # What category is X?
    PLANNING = "planning"  # How to achieve goal G?
    DIAGNOSIS = "diagnosis"  # What caused failure F?
    ANALOGY = "analogy"  # X is like Y because...
    CONSTRAINT = "constraint"  # Find X satisfying constraints C
    TEMPORAL = "temporal"  # What order did events occur?
    SPATIAL = "spatial"  # Where is X relative to Y?
    CAUSAL = "causal"  # Does X cause Y?
    COUNTERFACTUAL = "counterfactual"  # What if X had not happened?
    GENERALIZATION = "generalization"  # What pattern does X suggest?
    CUSTOM = "custom"  # Operator-specific


@dataclass(frozen=True)
class ReasoningProblem:
    """An immutable description of what needs to be reasoned about.

    Created by the cognitive loop when a reasoning need arises
    (e.g., contradiction detected, prediction needed, goal formed).

    Attributes:
        problem_id: Unique identifier for this problem instance.
        problem_type: Classification of the problem.
        description: Human-readable description (for trace/debug only).
        goal_node_ids: HCIR goal nodes this problem serves.
        evidence_node_ids: HCIR evidence nodes relevant to the problem.
        constraint_node_ids: HCIR constraints that must be respected.
        focus_node_ids: Primary nodes to reason about.
        parameters: Additional problem-specific parameters.
        originator: What subsystem created this problem.
        timestamp: When the problem was formulated.
    """

    problem_id: str = field(default_factory=lambda: f"prob_{uuid.uuid4().hex[:12]}")
    problem_type: ProblemType = ProblemType.CUSTOM
    description: str = ""
    goal_node_ids: tuple[str, ...] = ()
    evidence_node_ids: tuple[str, ...] = ()
    constraint_node_ids: tuple[str, ...] = ()
    focus_node_ids: tuple[str, ...] = ()
    parameters: tuple[tuple[str, Any], ...] = ()  # Immutable key-value pairs
    originator: str = ""
    timestamp: float = field(default_factory=time.time)

    @property
    def param_dict(self) -> dict[str, Any]:
        """Convenience accessor for parameters as a dict."""
        return dict(self.parameters)


# ═══════════════════════════════════════════════════════════════════════════
# Resource Budget
# ═══════════════════════════════════════════════════════════════════════════


def sanitize_unit_float(value: Any, *, default: float = 0.0, field_name: str = "value") -> float:
    """Validate and clamp a unit-interval scalar [0.0, 1.0], rejecting bools and NaN/Inf."""
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a real number, got bool")
    val = float(value) if value is not None else float(default)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    return max(0.0, min(1.0, val))


def is_finite_number(value: Any) -> bool:
    """Return True iff *value* is an int/float (not bool) and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def is_node_visible(
    node: HCIRNode | None,
    scope: Scope | None = None,
    *,
    principal_id: str | None = None,
    include_system: bool = True,
    include_default_tenant: bool = False,
) -> bool:
    """Canonical visibility gate checking lifecycle, tenant isolation, consent, and principal ACL.

    Used before freezing graph snapshots, expanding neighborhoods, or committing
    derived conclusions so forgotten/superseded/cross-tenant/private nodes never
    leak into reasoning.
    """
    if node is None:
        return False

    # 1. Lifecycle / tombstone check
    lc = getattr(node, "lifecycle", None)
    lc_val = str(getattr(lc, "value", lc) or "").strip().lower()
    if lc_val in (
        NodeLifecycle.FORGOTTEN.value,
        NodeLifecycle.ARCHIVED.value,
        "superseded",
    ):
        return False

    props = getattr(node, "properties", None)
    if isinstance(props, dict):
        if (
            props.get("forgotten")
            or props.get("superseded")
            or props.get("superseded_by")
            or props.get("consent_revoked")
        ):
            return False

    # 2. Principal / ACL / privacy check
    eff_principal = (principal_id or "").strip()
    if not eff_principal and scope is not None:
        uid = str(getattr(scope, "user_id", "") or "").strip()
        if uid and uid != "default":
            eff_principal = uid

    if isinstance(props, dict):
        acl = props.get("acl_principals") or props.get("acl") or props.get("allowed_principals")
        allowed_acl = (
            {str(p).strip() for p in acl if str(p).strip()}
            if isinstance(acl, (list, tuple, set)) and acl
            else set()
        )
        if allowed_acl and eff_principal not in allowed_acl:
            return False
        owner = str(props.get("owner_principal_id", "") or "").strip()
        is_private = bool(props.get("private_to_principal")) or (
            str(props.get("visibility", "")).strip().lower() == "private"
        )
        if is_private and ((owner and eff_principal != owner) or (not owner and not allowed_acl)):
            return False

    # 3. Tenant / Scope / canonical principal ACL check (CU-R02/CU-R03)
    node_scope = getattr(node, "scope", None)
    sec = getattr(node_scope, "security_level", None) if node_scope is not None else None
    sec_val = str(getattr(sec, "value", sec) or "").strip().lower()
    if sec_val == "system" and include_system:
        return True
    if scope is not None:
        req_tenant = str(getattr(scope, "tenant_id", "") or "").strip()
        if req_tenant and node_scope is not None:
            node_tenant = str(getattr(node_scope, "tenant_id", "") or "default").strip()
            eff_tenant_for_acl = (
                "default" if (include_default_tenant and node_tenant == "default") else req_tenant
            )
            allows_fn = getattr(node_scope, "allows_principal", None)
            if callable(allows_fn):
                if not allows_fn(
                    tenant_id=eff_tenant_for_acl,
                    principal_id=eff_principal or None,
                    properties=props if isinstance(props, dict) else None,
                    device_id=(
                        str(getattr(scope, "device_id", "") or "").strip() or None
                        if getattr(scope, "device_id", "default") not in ("", "default")
                        else None
                    ),
                    workspace_id=(
                        str(getattr(scope, "workspace_id", "") or "").strip() or None
                        if getattr(scope, "workspace_id", "default") not in ("", "default")
                        else None
                    ),
                ):
                    return False
            elif node_tenant != req_tenant:
                if not (include_default_tenant and node_tenant == "default"):
                    return False
    elif eff_principal and node_scope is not None:
        allows_fn = getattr(node_scope, "allows_principal", None)
        if callable(allows_fn) and not allows_fn(
            tenant_id="",
            principal_id=eff_principal,
            properties=props if isinstance(props, dict) else None,
        ):
            return False

    return True


def is_edge_visible(
    edge: HCIREdge | None,
    scope: Scope | None = None,
    *,
    principal_id: str | None = None,
    include_system: bool = True,
    include_default_tenant: bool = False,
) -> bool:
    """Canonical visibility gate for an edge's own lifecycle, ACL, consent, and Scope (CU-R02)."""
    if edge is None:
        return False
    lc = getattr(edge, "lifecycle", None)
    lc_val = str(getattr(lc, "value", lc) or "").strip().lower()
    if lc_val in (
        NodeLifecycle.FORGOTTEN.value,
        NodeLifecycle.ARCHIVED.value,
        "superseded",
    ):
        return False
    props = getattr(edge, "properties", None)
    if isinstance(props, dict):
        if (
            props.get("forgotten")
            or props.get("superseded")
            or props.get("superseded_by")
            or props.get("consent_revoked")
        ):
            return False
    eff_principal = (principal_id or "").strip()
    if not eff_principal and scope is not None:
        uid = str(getattr(scope, "user_id", "") or "").strip()
        if uid and uid != "default":
            eff_principal = uid
    if isinstance(props, dict):
        acl = props.get("acl_principals") or props.get("acl") or props.get("allowed_principals")
        allowed_acl = (
            {str(p).strip() for p in acl if str(p).strip()}
            if isinstance(acl, (list, tuple, set)) and acl
            else set()
        )
        if allowed_acl and eff_principal not in allowed_acl:
            return False
        owner = str(props.get("owner_principal_id", "") or "").strip()
        if owner and (not eff_principal or eff_principal != owner):
            return False
        is_private = bool(props.get("private_to_principal")) or (
            str(props.get("visibility", "")).strip().lower() == "private"
        )
        if is_private and not owner and not allowed_acl:
            return False

    edge_scope = getattr(edge, "scope", None)
    if edge_scope is None and isinstance(props, dict) and props.get("scope") is not None:
        raw_es = props["scope"]
        if isinstance(raw_es, Scope):
            edge_scope = raw_es
        elif isinstance(raw_es, dict):
            try:
                edge_scope = Scope.model_validate(raw_es)
            except Exception:
                return False
        else:
            return False
    sec = getattr(edge_scope, "security_level", None) if edge_scope is not None else None
    sec_val = str(getattr(sec, "value", sec) or "").strip().lower()
    if sec_val == "system" and include_system:
        return True
    if scope is not None and edge_scope is not None:
        req_tenant = str(getattr(scope, "tenant_id", "") or "").strip()
        edge_tenant = str(getattr(edge_scope, "tenant_id", "") or "default").strip()
        eff_tenant = (
            "default" if (include_default_tenant and edge_tenant == "default") else req_tenant
        )
        allows_fn = getattr(edge_scope, "allows_principal", None)
        if callable(allows_fn):
            if not allows_fn(
                tenant_id=eff_tenant,
                principal_id=eff_principal or None,
                properties=props if isinstance(props, dict) else None,
                device_id=(
                    str(getattr(scope, "device_id", "") or "").strip() or None
                    if getattr(scope, "device_id", "default") not in ("", "default")
                    else None
                ),
                workspace_id=(
                    str(getattr(scope, "workspace_id", "") or "").strip() or None
                    if getattr(scope, "workspace_id", "default") not in ("", "default")
                    else None
                ),
            ):
                return False
        elif req_tenant and edge_tenant != req_tenant:
            if not (include_default_tenant and edge_tenant == "default"):
                return False
    elif eff_principal and edge_scope is not None:
        allows_fn = getattr(edge_scope, "allows_principal", None)
        if callable(allows_fn) and not allows_fn(
            tenant_id="",
            principal_id=eff_principal,
            properties=props if isinstance(props, dict) else None,
        ):
            return False
    return True


@dataclass(frozen=True)
class ReasoningBudget:
    """Resource constraints for a reasoning execution.

    Eventually the system must choose between cheap deduction vs
    expensive simulation vs physical experiment vs waiting.
    A19 can learn these choices by optimizing over this surface.

    All limits are soft ceilings — operators should check remaining
    budget before expensive operations and gracefully degrade.

    Attributes:
        compute_ms: Maximum wall-clock time for operator execution.
        memory_bytes: Maximum memory budget (0 = unlimited).
        operator_depth: Maximum chain depth in a pipeline.
        simulation_steps: Max world-model simulation steps.
        uncertainty_tolerance: Accept results at this uncertainty
            level or better.  Higher = accept more uncertain results.
        max_operators: Maximum number of operators to invoke.
    """

    compute_ms: int = 5000
    memory_bytes: int = 0
    operator_depth: int = 10
    simulation_steps: int = 100
    uncertainty_tolerance: float = 0.7
    max_operators: int = 5

    def __post_init__(self) -> None:
        if isinstance(self.compute_ms, bool) or not math.isfinite(float(self.compute_ms)):
            raise ValueError(f"compute_ms must be finite, got {self.compute_ms!r}")
        if isinstance(self.memory_bytes, bool) or not math.isfinite(float(self.memory_bytes)):
            raise ValueError(f"memory_bytes must be finite, got {self.memory_bytes!r}")
        if isinstance(self.operator_depth, bool) or not math.isfinite(float(self.operator_depth)):
            raise ValueError(f"operator_depth must be finite, got {self.operator_depth!r}")
        if isinstance(self.simulation_steps, bool) or not math.isfinite(
            float(self.simulation_steps)
        ):
            raise ValueError(f"simulation_steps must be finite, got {self.simulation_steps!r}")
        if isinstance(self.max_operators, bool) or not math.isfinite(float(self.max_operators)):
            raise ValueError(f"max_operators must be finite, got {self.max_operators!r}")
        object.__setattr__(
            self,
            "uncertainty_tolerance",
            sanitize_unit_float(self.uncertainty_tolerance, field_name="uncertainty_tolerance"),
        )


# ═══════════════════════════════════════════════════════════════════════════
# Immutable Cognitive Context (frozen HCIR view)
# ═══════════════════════════════════════════════════════════════════════════


class FrozenGraphView:
    """An immutable, read-only snapshot of a CognitiveGraph.

    Operators receive this instead of the live graph.  All mutation
    methods are absent.  This makes it architecturally impossible for
    an operator to corrupt HCIR state.

    The snapshot is taken at a specific point in time.  The content_hash
    identifies the exact state for deterministic replay.

    Internals use deep-copied node/edge dicts so that even if an
    operator mutates the returned Pydantic models, the original graph
    is unaffected.
    """

    _nodes: MappingProxyType[str, HCIRNode]
    _edges: MappingProxyType[str, HCIREdge]
    _snapshot_sequence: int
    _content_hash: str
    _scope: Scope | None
    _frozen: bool

    def __init__(
        self,
        nodes: dict[str, HCIRNode],
        edges: dict[str, HCIREdge],
        snapshot_sequence: int = 0,
        *,
        scope: Scope | None = None,
    ) -> None:
        # Deep-copy via Pydantic serialization and wrap in MappingProxyType for true immutability
        copied_nodes = {nid: node.model_copy(deep=True) for nid, node in nodes.items()}
        copied_edges = {eid: edge.model_copy(deep=True) for eid, edge in edges.items()}
        object.__setattr__(self, "_nodes", MappingProxyType(copied_nodes))
        object.__setattr__(self, "_edges", MappingProxyType(copied_edges))
        object.__setattr__(self, "_snapshot_sequence", snapshot_sequence)
        object.__setattr__(
            self, "_scope", scope.model_copy(deep=True) if scope is not None else None
        )
        object.__setattr__(self, "_content_hash", self._compute_hash())
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            raise AttributeError("FrozenGraphView is immutable")
        super().__setattr__(name, value)

    @classmethod
    def from_graph(
        cls,
        graph: CognitiveGraph,
        node_ids: set[str] | None = None,
        snapshot_sequence: int = 0,
        *,
        scope: Scope | None = None,
        principal_id: str | None = None,
        include_default_tenant: bool | None = None,
        max_nodes: int | None = None,
    ) -> FrozenGraphView:
        """Create a deeply immutable, visibility-scoped frozen view from a live CognitiveGraph.

        Excludes forgotten, archived, superseded, consent-revoked, ACL-restricted,
        and out-of-tenant nodes, and retains hyperedges only when ALL source and
        target endpoints are visible in the snapshot.
        """
        eff_include_default = (
            (scope is None or str(getattr(scope, "tenant_id", "") or "default") == "default")
            if include_default_tenant is None
            else bool(include_default_tenant)
        )
        enforce_visibility = scope is not None or principal_id is not None

        if node_ids is not None:
            nodes: dict[str, HCIRNode] = {}
            for nid in sorted(node_ids):
                if max_nodes is not None and len(nodes) >= max_nodes:
                    break
                node = graph.get_node(nid)
                if node is None:
                    continue
                if not is_node_visible(
                    node,
                    scope,
                    principal_id=principal_id,
                    include_default_tenant=eff_include_default,
                ):
                    continue
                nodes[nid] = node
        else:
            nodes = {}
            for n in sorted(graph.all_nodes(), key=lambda item: item.id):
                if max_nodes is not None and len(nodes) >= max_nodes:
                    break
                if enforce_visibility:
                    if not is_node_visible(
                        n,
                        scope,
                        principal_id=principal_id,
                        include_default_tenant=eff_include_default,
                    ):
                        continue
                else:
                    # Even unscoped views never materialize forgotten/archived/superseded nodes
                    if not is_node_visible(n, None):
                        continue
                nodes[n.id] = n

        visible_ids = set(nodes.keys())
        relevant_edge_ids: set[str] = set()
        if node_ids is not None or enforce_visibility:
            for nid in visible_ids:
                for edge in graph.edges_from(nid):
                    if all(s in visible_ids for s in edge.sources) and all(
                        t in visible_ids for t in edge.targets
                    ):
                        relevant_edge_ids.add(edge.id)
                for edge in graph.edges_to(nid):
                    if all(s in visible_ids for s in edge.sources) and all(
                        t in visible_ids for t in edge.targets
                    ):
                        relevant_edge_ids.add(edge.id)
            edges = {
                eid: edge
                for eid in sorted(relevant_edge_ids)
                if (edge := graph.get_edge(eid)) is not None
                and is_edge_visible(
                    edge,
                    scope if enforce_visibility else None,
                    principal_id=principal_id if enforce_visibility else None,
                    include_default_tenant=eff_include_default,
                )
            }
        else:
            edges = {
                e.id: e
                for e in graph.all_edges()
                if all(s in visible_ids for s in e.sources)
                and all(t in visible_ids for t in e.targets)
                and is_edge_visible(e, None)
            }

        return cls(nodes, edges, snapshot_sequence, scope=scope)

    def _compute_hash(self) -> str:
        """Canonical, length-prefixed content-addressable hash of the graph state."""
        node_data = sorted(
            (
                nid,
                json.dumps(
                    n.model_dump(mode="json"),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8"),
            )
            for nid, n in self._nodes.items()
        )
        edge_data = sorted(
            (
                eid,
                json.dumps(
                    e.model_dump(mode="json"),
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                ).encode("utf-8"),
            )
            for eid, e in self._edges.items()
        )
        hasher = hashlib.sha256()
        for tag, items in ((b"NODE", node_data), (b"EDGE", edge_data)):
            hasher.update(tag)
            hasher.update(struct.pack(">I", len(items)))
            for item_id, payload in items:
                id_bytes = item_id.encode("utf-8")
                hasher.update(struct.pack(">II", len(id_bytes), len(payload)))
                hasher.update(id_bytes)
                hasher.update(payload)
        return hasher.hexdigest()

    # ── Read-only accessors ──────────────────────────────────────────

    @property
    def content_hash(self) -> str:
        """SHA-256 hash of the graph state at snapshot time."""
        return self._content_hash

    @property
    def snapshot_sequence(self) -> int:
        return self._snapshot_sequence

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        return len(self._edges)

    def get_node(self, node_id: str) -> HCIRNode | None:
        """Retrieve a deep-copied node by ID."""
        node = self._nodes.get(node_id)
        if node is not None:
            return node.model_copy(deep=True)
        return None

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    def get_edge(self, edge_id: str) -> HCIREdge | None:
        edge = self._edges.get(edge_id)
        if edge is not None:
            return edge.model_copy(deep=True)
        return None

    def all_node_ids(self) -> frozenset[str]:
        return frozenset(self._nodes.keys())

    def all_edge_ids(self) -> frozenset[str]:
        return frozenset(self._edges.keys())

    def all_nodes(self) -> list[HCIRNode]:
        """Return deep-copied snapshots of all visible nodes (CognitiveGraph read parity)."""
        return [n.model_copy(deep=True) for n in self._nodes.values()]

    def all_edges(self) -> list[HCIREdge]:
        """Return deep-copied snapshots of all visible edges (CognitiveGraph read parity)."""
        return [e.model_copy(deep=True) for e in self._edges.values()]

    def count_by_type(self, node_type: HCIRNodeType) -> int:
        """Count nodes of the given type without deep-copying."""
        return sum(1 for n in self._nodes.values() if n.node_type == node_type)

    def iter_nodes_by_type(self, node_type: HCIRNodeType):
        """Iterate over deep-copied nodes of the given type to prevent nested state mutation."""
        for n in self._nodes.values():
            if n.node_type == node_type:
                yield n.model_copy(deep=True)

    def nodes_by_type(self, node_type: HCIRNodeType) -> list[HCIRNode]:
        """Return deep-copied nodes of the given type."""
        return [n.model_copy(deep=True) for n in self._nodes.values() if n.node_type == node_type]

    def edges_from(self, node_id: str) -> list[HCIREdge]:
        """Edges where node_id is a source."""
        return [e.model_copy(deep=True) for e in self._edges.values() if node_id in e.sources]

    def edges_to(self, node_id: str) -> list[HCIREdge]:
        """Edges where node_id is a target."""
        return [e.model_copy(deep=True) for e in self._edges.values() if node_id in e.targets]

    def to_workspace(self, scope: Scope | None = None) -> HCIRWorkspaceState:
        """Construct an active HCIRWorkspaceState container initialized with the frozen graph content."""
        from hbllm.hcir.workspace import HCIRWorkspaceState

        g = CognitiveGraph()
        for nid in sorted(self.all_node_ids()):
            n = self.get_node(nid)
            if n is not None:
                g.add_node(n)
        for eid in sorted(self.all_edge_ids()):
            e = self.get_edge(eid)
            if e is not None:
                g.add_edge(e)
        eff_scope = scope or self._scope
        tenant = str(getattr(eff_scope, "tenant_id", "") or "default") if eff_scope else "default"
        return HCIRWorkspaceState(graph=g, tenant_id=tenant)

    def __repr__(self) -> str:
        return (
            f"FrozenGraphView(nodes={self.node_count}, "
            f"edges={self.edge_count}, "
            f"hash={self._content_hash[:12]}…)"
        )


@dataclass(frozen=True)
class CognitiveContext:
    """Immutable context provided to a reasoning operator.

    This is the ONLY interface through which operators access HCIR state.
    No mutable references.  No live graph access.

    Attributes:
        graph_view: Frozen, read-only snapshot of relevant HCIR state.
        problem: The reasoning problem to solve.
        budget: Resource constraints for this execution.
        scope: Tenant/workspace/user isolation context.
        cognitive_mode: Current reasoning mode (standard, discovery, etc.).
        timestamp: When this context was created.
        parent_trace_id: If this is a sub-invocation, the parent trace.
    """

    graph_view: FrozenGraphView
    problem: ReasoningProblem
    budget: ReasoningBudget = field(default_factory=ReasoningBudget)
    scope: Scope = field(default_factory=Scope)
    cognitive_mode: str = "standard"
    timestamp: float = field(default_factory=time.time)
    parent_trace_id: str = ""


# ═══════════════════════════════════════════════════════════════════════════
# Cognitive Result — operator output with provenance
# ═══════════════════════════════════════════════════════════════════════════


class ResultStatus(StrEnum):
    """Outcome of an operator execution."""

    SUCCESS = "success"
    PARTIAL = "partial"  # Some conclusions reached, not all
    NO_RESULT = "no_result"  # Operator could not produce conclusions
    BUDGET_EXCEEDED = "budget_exceeded"
    ERROR = "error"


class EpistemicTruthValue(StrEnum):
    """Four-valued epistemic truth classification (never collapses conflict or unknown)."""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"
    CONFLICTED = "conflicted"


class ConclusionKind(StrEnum):
    """Semantic distinction separating logical facts from hypotheses, heuristics, and utilities."""

    FACT = "fact"
    INFERENCE = "inference"
    HYPOTHESIS = "hypothesis"
    CAUSAL_CLAIM = "causal_claim"
    ACTION_RECOMMENDATION = "action_recommendation"
    SENSITIVITY = "sensitivity"
    INTERVENTION_OUTCOME = "intervention_outcome"
    ANALOGICAL_PROPOSAL = "analogical_proposal"
    RISK_ADVISORY = "risk_advisory"
    CONFLICT_RECORD = "conflict_record"


@dataclass(frozen=True)
class CanonicalConclusionIdentity:
    """Canonical semantic identity for a conclusion (never a raw string key)."""

    subject: str
    predicate: str
    object_value: str = ""
    role: str = ""
    direction: str = "forward"
    polarity: bool = True
    quantification: str = "ground"
    time_scope: str = ""
    context_scope: str = ""
    modality: str = "observed"
    authority: str = "inferred"

    def proposition_key_fields(self) -> tuple[str, ...]:
        """Return fields identifying the underlying proposition independent of polarity."""
        return (
            self.subject.strip(),
            self.predicate.strip(),
            self.object_value.strip(),
            self.role.strip(),
            self.direction.strip(),
            self.quantification.strip(),
            self.time_scope.strip(),
            self.context_scope.strip(),
        )

    def proposition_digest(self) -> str:
        """Length-framed canonical digest for conflict detection across polarities."""
        h = hashlib.sha256()
        for part in self.proposition_key_fields():
            b = part.encode("utf-8")
            h.update(struct.pack(">I", len(b)))
            h.update(b)
        return h.hexdigest()

    def canonical_digest(self) -> str:
        """Length-framed canonical SHA-256 digest of the complete typed conclusion identity."""
        h = hashlib.sha256()
        fields = (
            *self.proposition_key_fields(),
            "1" if self.polarity else "0",
            self.modality.strip(),
            self.authority.strip(),
        )
        for part in fields:
            b = part.encode("utf-8")
            h.update(struct.pack(">I", len(b)))
            h.update(b)
        return h.hexdigest()


@dataclass(frozen=True)
class TypedConclusion:
    """Conclusion-scoped truth, probability/confidence, evidence, and proposed transitions."""

    identity: CanonicalConclusionIdentity
    truth_value: EpistemicTruthValue = EpistemicTruthValue.TRUE
    kind: ConclusionKind = ConclusionKind.INFERENCE
    confidence: float = 0.5
    probability: float | None = None
    utility: float | None = None
    reliability: float | None = None
    applicability: float | None = None
    evidence_ids: tuple[str, ...] = ()
    observation_source_ids: tuple[str, ...] = ()
    derivation_ids: tuple[str, ...] = ()
    operator_id: str = ""
    alternatives: tuple[dict[str, Any], ...] = ()
    proposed_transitions: tuple[TransactionOperation, ...] = ()
    metadata: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "confidence",
            sanitize_unit_float(self.confidence, field_name="TypedConclusion.confidence"),
        )
        if self.probability is not None:
            object.__setattr__(
                self,
                "probability",
                sanitize_unit_float(self.probability, field_name="TypedConclusion.probability"),
            )
        if self.reliability is not None:
            object.__setattr__(
                self,
                "reliability",
                sanitize_unit_float(self.reliability, field_name="TypedConclusion.reliability"),
            )
        if self.applicability is not None:
            object.__setattr__(
                self,
                "applicability",
                sanitize_unit_float(self.applicability, field_name="TypedConclusion.applicability"),
            )
        if self.utility is not None and (
            isinstance(self.utility, bool) or not math.isfinite(float(self.utility))
        ):
            raise ValueError(f"TypedConclusion.utility must be finite, got {self.utility!r}")


@dataclass
class ProvenanceChain:
    """Full provenance for a single conclusion.

    Enables answering: "Why does HBLLM believe this?"

    Chain: evidence → operator → input state → intermediate inference
           → prediction → observation.
    """

    conclusion: str
    evidence_node_ids: list[str] = field(default_factory=list)
    input_node_ids: list[str] = field(default_factory=list)
    operator_id: str = ""
    reasoning_steps: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    confidence: float = 0.5

    def __post_init__(self) -> None:
        self.confidence = sanitize_unit_float(
            self.confidence, default=0.0, field_name="ProvenanceChain.confidence"
        )


@dataclass
class ResourceCost:
    """Actual resources consumed by an operator execution."""

    wall_clock_ms: float = 0.0
    operators_invoked: int = 0
    simulation_steps_used: int = 0
    nodes_read: int = 0
    edges_read: int = 0


@dataclass
class CognitiveResult:
    """The typed output of a reasoning operator or pipeline.

    Operators produce these; the runtime collects them and proposes
    HCIR transactions.  A CognitiveResult NEVER directly modifies HCIR.
    """

    result_id: str = field(default_factory=lambda: f"res_{uuid.uuid4().hex[:12]}")
    status: ResultStatus = ResultStatus.SUCCESS
    conclusions: dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.5
    evidence_refs: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    proposed_transitions: list[TransactionOperation] = field(default_factory=list)
    provenance_chains: list[ProvenanceChain] = field(default_factory=list)
    operator_id: str = ""
    resource_cost: ResourceCost = field(default_factory=ResourceCost)
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    typed_conclusions: list[TypedConclusion] = field(default_factory=list)
    conflicts: list[dict[str, Any]] = field(default_factory=list)
    status_detail: str = ""

    def __post_init__(self) -> None:
        self.confidence = sanitize_unit_float(
            self.confidence, default=0.0, field_name="CognitiveResult.confidence"
        )


# ═══════════════════════════════════════════════════════════════════════════
# Operator Trace — deterministic replay record
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class OperatorInvocation:
    """Record of a single operator's execution within a trace."""

    operator_id: str
    problem_id: str
    context_hash: str  # FrozenGraphView.content_hash at invocation time
    result: CognitiveResult
    started_at: float = 0.0
    finished_at: float = 0.0
    selection_score: float = 0.0


@dataclass
class OperatorTrace:
    """Complete deterministic trace of a reasoning execution.

    Given the same CognitiveContext, replaying through this trace
    should produce the same sequence of invocations and equivalent
    results.

    Attributes:
        trace_id: Unique trace identifier.
        problem: The original problem.
        context_hash: Content hash of the initial HCIR snapshot.
        invocations: Ordered list of operator invocations.
        final_result: Merged result from the pipeline.
        proposed_transaction: The HCIR transaction assembled from results.
        total_wall_clock_ms: Total execution time.
        timestamp: When the trace was created.
    """

    trace_id: str = field(default_factory=lambda: f"trace_{uuid.uuid4().hex[:12]}")
    problem: ReasoningProblem | None = None
    context_hash: str = ""
    invocations: list[OperatorInvocation] = field(default_factory=list)
    final_result: CognitiveResult | None = None
    proposed_transaction: HCIRTransaction | None = None
    total_wall_clock_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)


# ═══════════════════════════════════════════════════════════════════════════
# Operator Selection Score — multi-dimensional control surface
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class OperatorSelectionScore:
    """Multi-dimensional score for operator selection.

    A12 exposes this surface.  A19 eventually learns to optimize it.

    Final selection score:
        applicability × reliability × expected_info_gain
        × expected_utility × budget_fit × prerequisite_satisfaction

    Attributes:
        operator_id: Which operator this score is for.
        applicability: How well the operator matches the problem [0, 1].
        reliability: Historical success rate on similar problems [0, 1].
        expected_info_gain: How much uncertainty reduction is expected [0, 1].
        expected_utility: Expected usefulness of result [0, 1].
        budget_fit: How well the operator fits the resource budget [0, 1].
        prerequisite_satisfaction: How well prerequisites are met [0, 1].
        composite_score: Computed composite selection score.
    """

    operator_id: str = ""
    applicability: float = 0.0
    reliability: float = 0.5
    expected_info_gain: float = 0.5
    expected_utility: float = 0.5
    budget_fit: float = 1.0
    prerequisite_satisfaction: float = 1.0
    composite_score: float = 0.0

    def compute_composite(self) -> float:
        """Compute the composite selection score.

        Simple multiplicative model.  A19 can eventually learn custom
        weighting or a non-linear combination.
        """
        factors = (
            self.applicability,
            self.reliability,
            self.expected_info_gain,
            self.expected_utility,
            self.budget_fit,
            self.prerequisite_satisfaction,
        )
        if any(
            isinstance(v, bool) or not math.isfinite(float(v)) or float(v) < 0.0 for v in factors
        ):
            self.composite_score = 0.0
            return 0.0
        self.composite_score = (
            float(self.applicability)
            * float(self.reliability)
            * float(self.expected_info_gain)
            * float(self.expected_utility)
            * float(self.budget_fit)
            * float(self.prerequisite_satisfaction)
        )
        return self.composite_score


# ═══════════════════════════════════════════════════════════════════════════
# Reasoning Operator Protocol
# ═══════════════════════════════════════════════════════════════════════════


@runtime_checkable
class ReasoningOperator(Protocol):
    """Protocol for all cognitive reasoning operators.

    A reasoning operator:
    1. Receives an immutable CognitiveContext (frozen HCIR view).
    2. Produces a typed CognitiveResult with provenance.
    3. Proposes state transitions as TransactionOperations.
    4. NEVER directly mutates HCIR.

    Implementation notes:
    - ``can_handle`` returns a float applicability score [0.0, 1.0].
      Return 0.0 if the operator cannot handle this problem at all.
    - ``execute`` is deterministic given the same CognitiveContext.
    - ``prerequisites`` declares what other operators must run first.
    - ``estimated_cost`` helps the budget system make tradeoffs.
    """

    @property
    def operator_id(self) -> str:
        """Unique, stable identifier for this operator (e.g., 'deduction')."""
        ...

    @property
    def operator_name(self) -> str:
        """Human-readable name (e.g., 'Formal Deduction Engine')."""
        ...

    @property
    def prerequisites(self) -> tuple[str, ...]:
        """Operator IDs that must run before this operator.

        Empty tuple means no prerequisites.
        """
        ...

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        """Score how applicable this operator is to the problem.

        Returns:
            Applicability score [0.0, 1.0].
            0.0 = cannot handle at all.
            1.0 = ideal match.
        """
        ...

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        """Estimate resources this operator will consume.

        Used by the budget system to decide between cheap vs expensive
        approaches.  Operators should be conservative (overestimate).
        """
        ...

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        """Execute reasoning over immutable context.

        Must be deterministic: same context → same result.
        Must not have side effects beyond the returned CognitiveResult.
        """
        ...
