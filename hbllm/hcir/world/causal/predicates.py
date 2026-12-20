"""Pearl Causal Predicates, Logic Operators, and Belief Events."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, StrEnum
from typing import Any

logger = logging.getLogger(__name__)


class CausalOutcomeType(StrEnum):
    """Typed causal intervention outcome separating clean effects from noise/missing data."""

    OBSERVED_EFFECT = "observed_effect"
    NO_EFFECT = "no_effect"
    COUNTEREXAMPLE = "counterexample"
    AMBIGUOUS = "ambiguous"
    UNOBSERVED = "unobserved"


def _compute_payload_digest(
    *,
    target_id: str,
    intervention_id: str,
    outcome_type: CausalOutcomeType,
    observed_value: Any,
) -> str:
    """Compute canonical SHA-256 digest of immutable causal evidence payload fields."""
    canon = json.dumps(
        {
            "target_id": target_id,
            "intervention_id": intervention_id,
            "outcome_type": outcome_type.value,
            "observed_value": observed_value,
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


@dataclass(frozen=True)
class CausalEvidenceRecord:
    """Durable, tenant/world/principal-scoped causal evidence identity for replay-safe revision."""

    evidence_id: str
    tenant_id: str = "default"
    world_id: str = "default"
    principal_id: str = ""
    session_id: str = "default"
    target_id: str = ""
    intervention_id: str = ""
    outcome_type: CausalOutcomeType = CausalOutcomeType.UNOBSERVED
    outcome_confidence: float = 1.0
    observed_value: Any = None
    payload_digest: str = ""
    timestamp: float = field(default_factory=time.time)

    def __post_init__(self) -> None:
        if isinstance(self.outcome_confidence, bool) or not isinstance(
            self.outcome_confidence, (int, float)
        ):
            raise ValueError(
                f"CausalEvidenceRecord.outcome_confidence must be numeric, got {self.outcome_confidence!r}"
            )
        if not math.isfinite(float(self.outcome_confidence)) or not (
            0.0 <= float(self.outcome_confidence) <= 1.0
        ):
            raise ValueError(
                f"CausalEvidenceRecord.outcome_confidence out of [0, 1]: {self.outcome_confidence!r}"
            )
        if not self.payload_digest:
            object.__setattr__(
                self,
                "payload_digest",
                _compute_payload_digest(
                    target_id=self.target_id,
                    intervention_id=self.intervention_id,
                    outcome_type=self.outcome_type,
                    observed_value=self.observed_value,
                ),
            )

    @classmethod
    def from_probe(
        cls,
        probe_result: dict[str, Any],
        *,
        outcome_type: CausalOutcomeType,
        outcome_confidence: float = 1.0,
        tenant_id: str = "default",
        world_id: str = "default",
        principal_id: str = "",
        session_id: str = "default",
    ) -> CausalEvidenceRecord:
        """Build a deterministic authoritatively-scoped identity from a validated probe.

        Caller-provided scope fields inside ``probe_result`` may NOT override the
        authoritative scope arguments; mismatches raise ``ValueError``.
        """
        auth_tenant = str(tenant_id or "default")
        auth_world = str(world_id or "default")
        auth_principal = str(principal_id or "")

        if "tenant_id" in probe_result and probe_result["tenant_id"] is not None:
            if str(probe_result["tenant_id"]) != auth_tenant:
                raise ValueError(
                    f"Authoritative causal evidence scope mismatch: tenant_id "
                    f"{probe_result['tenant_id']!r} != {auth_tenant!r}"
                )
        if "world_id" in probe_result and probe_result["world_id"] is not None:
            if str(probe_result["world_id"]) != auth_world:
                raise ValueError(
                    f"Authoritative causal evidence scope mismatch: world_id "
                    f"{probe_result['world_id']!r} != {auth_world!r}"
                )
        if (
            auth_principal
            and "principal_id" in probe_result
            and probe_result["principal_id"] is not None
        ):
            if str(probe_result["principal_id"]) != auth_principal:
                raise ValueError(
                    f"Authoritative causal evidence scope mismatch: principal_id "
                    f"{probe_result['principal_id']!r} != {auth_principal!r}"
                )

        eff_session = str(probe_result.get("session_id") or session_id or "default")
        target_id = str(probe_result.get("target_id", "") or "")
        intervention_id = str(
            probe_result.get("intervention_id") or probe_result.get("experiment_id") or ""
        )
        explicit_id = str(probe_result.get("evidence_id", "") or "").strip()
        observed_value = probe_result.get("did_move")
        digest = _compute_payload_digest(
            target_id=target_id,
            intervention_id=intervention_id,
            outcome_type=outcome_type,
            observed_value=observed_value,
        )
        if explicit_id:
            ev_id = explicit_id
        else:
            # Exclude session_id from digest so cross-session replays collide deterministically.
            canon = json.dumps(
                {
                    "tenant_id": auth_tenant,
                    "world_id": auth_world,
                    "principal_id": auth_principal,
                    "target_id": target_id,
                    "intervention_id": intervention_id,
                    "payload_digest": digest,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            ev_id = f"cev_{hashlib.sha256(canon).hexdigest()[:16]}"
        return cls(
            evidence_id=ev_id,
            tenant_id=auth_tenant,
            world_id=auth_world,
            principal_id=auth_principal,
            session_id=eff_session,
            target_id=target_id,
            intervention_id=intervention_id,
            outcome_type=outcome_type,
            outcome_confidence=float(outcome_confidence),
            observed_value=observed_value,
            payload_digest=digest,
        )

    def scoped_key(self) -> str:
        """Return globally unique tenant+world+principal+evidence replay-protection key."""
        return f"{self.tenant_id}:{self.world_id}:{self.principal_id}:{self.evidence_id}"

    def storage_node_id(self) -> str:
        """Return collision-free HCIR EvidenceNode ID namespaced by authoritative scope."""
        digest = hashlib.sha256(self.scoped_key().encode("utf-8")).hexdigest()[:24]
        return f"causal_ev_{digest}"

    def conflicts_with(self, other: CausalEvidenceRecord) -> bool:
        """Return True if two records share identity but carry conflicting payloads."""
        return self.scoped_key() == other.scoped_key() and (
            self.payload_digest != other.payload_digest
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "tenant_id": self.tenant_id,
            "world_id": self.world_id,
            "principal_id": self.principal_id,
            "session_id": self.session_id,
            "target_id": self.target_id,
            "intervention_id": self.intervention_id,
            "outcome_type": self.outcome_type.value,
            "outcome_confidence": self.outcome_confidence,
            "observed_value": self.observed_value,
            "payload_digest": self.payload_digest,
            "timestamp": self.timestamp,
            "scoped_key": self.scoped_key(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CausalEvidenceRecord:
        """Reconstruct a validated ``CausalEvidenceRecord`` from persisted node properties."""
        raw_ot = data.get("outcome_type", CausalOutcomeType.UNOBSERVED.value)
        ot = raw_ot if isinstance(raw_ot, CausalOutcomeType) else CausalOutcomeType(str(raw_ot))
        return cls(
            evidence_id=str(data["evidence_id"]),
            tenant_id=str(data.get("tenant_id", "default")),
            world_id=str(data.get("world_id", "default")),
            principal_id=str(data.get("principal_id", "")),
            session_id=str(data.get("session_id", "default")),
            target_id=str(data.get("target_id", "")),
            intervention_id=str(data.get("intervention_id", "")),
            outcome_type=ot,
            outcome_confidence=float(data.get("outcome_confidence", 1.0)),
            observed_value=data.get("observed_value"),
            payload_digest=str(data.get("payload_digest", "")),
            timestamp=float(data.get("timestamp", 0.0)),
        )


class TruthValue(StrEnum):
    """Kleene three-valued truth for distinguishing missing evidence from proven falsehood."""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


_MAX_PREDICATE_DEPTH = 64
_ALLOWED_CAUSAL_STATUSES = frozenset(
    {"HYPOTHESISED", "TESTED", "CONFIRMED", "FALSIFIED", "REVOKED"}
)
_ALLOWED_ATOMIC_OPS = frozenset({"==", "!=", "in", "contains", "<", "<=", ">", ">="})


class BeliefTransitionType(str, Enum):
    """Immutable event types for event-sourced developmental belief logging."""

    HYPOTHESIS_CREATED = "hypothesis_created"
    HYPOTHESIS_TESTED = "hypothesis_tested"
    HYPOTHESIS_FALSIFIED = "hypothesis_falsified"
    HYPOTHESIS_CONFIRMED = "hypothesis_confirmed"
    CONFIDENCE_CHANGED = "confidence_changed"
    RULE_GENERALIZED = "rule_generalized"
    RULE_REVISED = "rule_revised"
    AFFORDANCE_DISCOVERED = "affordance_discovered"
    SPATIAL_SCHEMA_INDUCED = "spatial_schema_induced"
    TOOL_COMPOSED = "tool_composed"
    GOAL_SYNTHESIZED = "goal_synthesized"
    PLAN_EXECUTED = "plan_executed"
    PLAN_REPLANNED = "plan_replanned"
    CURIOSITY_EXPLORATION = "curiosity_exploration"
    CONCEPT_INDUCED = "concept_induced"
    LEXICON_GROUNDED = "lexicon_grounded"
    COMPOSITION_PARSED = "composition_parsed"
    MEMORY_CONSOLIDATED = "memory_consolidated"
    METACOGNITION_CALIBRATED = "metacognition_calibrated"
    CROSS_WORLD_TRANSFERRED = "cross_world_transferred"
    CROSS_DOMAIN_TRANSFERRED = "cross_domain_transferred"


class LogicOperator(str, Enum):
    """Boolean logic operators for composite causal preconditions."""

    AND = "AND"
    OR = "OR"
    NOT = "NOT"


@dataclass
class CausalPredicate:
    """Unified representation for atomic, relational, and composite causal preconditions."""

    # Atomic evaluation: e.g. variable="mass", operator="<", value=5.0
    variable: str = ""
    operator: str = "=="
    value: Any = None

    # Relational evaluation: e.g. relation="contained_in", target_entity="box_1"
    relation: str = ""
    target_entity: str = ""

    # Composite evaluation: e.g. logic_op=AND, children=[pred1, pred2]
    logic_op: LogicOperator | None = None
    children: list[CausalPredicate] = field(default_factory=list)

    # Causal lifecycle & confidence tracking (G8)
    causal_status: str = "HYPOTHESISED"
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_composite(self) -> bool:
        """True if predicate declares a logical operator."""
        return self.logic_op is not None

    def is_relational(self) -> bool:
        """True if predicate represents an inter-entity relational edge."""
        return bool(self.relation)

    @staticmethod
    def _values_equal(lhs: Any, rhs: Any) -> bool:
        """Type-safe equality distinguishing bools from ints and strings from numbers."""
        if isinstance(lhs, bool) or isinstance(rhs, bool):
            return type(lhs) is type(rhs) and lhs == rhs
        if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
            if not (math.isfinite(float(lhs)) and math.isfinite(float(rhs))):
                return False
            return float(lhs) == float(rhs)
        if type(lhs) is not type(rhs):
            return False
        return bool(lhs == rhs)

    @classmethod
    def _member_in(cls, needle: Any, haystack: Any) -> bool:
        if isinstance(haystack, (list, tuple, set, frozenset)):
            return any(cls._values_equal(needle, item) for item in haystack)
        if isinstance(haystack, str) and isinstance(needle, str):
            return bool(needle) and needle in haystack
        return False

    def evaluate_trivalent(
        self,
        features: dict[str, Any],
        context: dict[str, Any] | None = None,
        *,
        _depth: int = 0,
        _seen: set[int] | None = None,
    ) -> TruthValue:
        """Three-valued Kleene evaluation returning TRUE, FALSE, or UNKNOWN."""
        if _depth > _MAX_PREDICATE_DEPTH:
            raise ValueError("CausalPredicate evaluation exceeded maximum recursion depth")
        visited = _seen if _seen is not None else set()
        self_id = id(self)
        if self_id in visited:
            raise ValueError("Cycle detected in CausalPredicate children")
        visited.add(self_id)
        try:
            # 1. Composite boolean evaluation
            if self.logic_op is not None:
                if not isinstance(self.logic_op, LogicOperator):
                    raise ValueError(f"Unsupported logic_op: {self.logic_op!r}")
                if self.logic_op == LogicOperator.NOT:
                    if len(self.children) != 1:
                        raise ValueError(
                            f"LogicOperator.NOT requires exactly 1 child, got {len(self.children)}"
                        )
                    child_tv = self.children[0].evaluate_trivalent(
                        features, context, _depth=_depth + 1, _seen=visited
                    )
                    if child_tv is TruthValue.TRUE:
                        return TruthValue.FALSE
                    if child_tv is TruthValue.FALSE:
                        return TruthValue.TRUE
                    return TruthValue.UNKNOWN
                if self.logic_op == LogicOperator.AND:
                    if not self.children:
                        raise ValueError("LogicOperator.AND requires at least 1 child")
                    has_unknown = False
                    for child in self.children:
                        tv = child.evaluate_trivalent(
                            features, context, _depth=_depth + 1, _seen=visited
                        )
                        if tv is TruthValue.FALSE:
                            return TruthValue.FALSE
                        if tv is TruthValue.UNKNOWN:
                            has_unknown = True
                    return TruthValue.UNKNOWN if has_unknown else TruthValue.TRUE
                if self.logic_op == LogicOperator.OR:
                    if not self.children:
                        raise ValueError("LogicOperator.OR requires at least 1 child")
                    has_unknown = False
                    for child in self.children:
                        tv = child.evaluate_trivalent(
                            features, context, _depth=_depth + 1, _seen=visited
                        )
                        if tv is TruthValue.TRUE:
                            return TruthValue.TRUE
                        if tv is TruthValue.UNKNOWN:
                            has_unknown = True
                    return TruthValue.UNKNOWN if has_unknown else TruthValue.FALSE
                raise ValueError(f"Unsupported logic_op: {self.logic_op!r}")

            # 2. Relational evaluation (or atomic fallback if variable is set without relation in context)
            if self.is_relational():
                rel_vals: list[Any] = []
                if self.relation in features and features[self.relation] is not None:
                    rel_vals.append(features[self.relation])
                elif context:
                    if self.relation in context and context[self.relation] is not None:
                        rel_vals.append(context[self.relation])
                    elif "relations" in context:
                        relations = context["relations"]
                        if isinstance(relations, dict) and self.relation in relations:
                            if relations[self.relation] is not None:
                                rel_vals.append(relations[self.relation])
                        elif isinstance(relations, list):
                            for item in relations:
                                if (
                                    isinstance(item, (tuple, list))
                                    and len(item) == 2
                                    and item[0] == self.relation
                                    and item[1] is not None
                                ):
                                    rel_vals.append(item[1])
                if not rel_vals:
                    # Only fall back to variable if it wasn't missing relation metadata
                    return TruthValue.UNKNOWN

                target = self.target_entity if self.target_entity != "" else self.value
                if self.operator == "==":
                    ok = any(self._values_equal(rv, target) for rv in rel_vals)
                    return TruthValue.TRUE if ok else TruthValue.FALSE
                if self.operator == "!=":
                    ok = all(not self._values_equal(rv, target) for rv in rel_vals)
                    return TruthValue.TRUE if ok else TruthValue.FALSE
                if self.operator == "in":
                    ok = any(self._member_in(rv, target) for rv in rel_vals)
                    return TruthValue.TRUE if ok else TruthValue.FALSE
                if self.operator == "contains":
                    ok = any(self._member_in(target, rv) for rv in rel_vals)
                    return TruthValue.TRUE if ok else TruthValue.FALSE
                return TruthValue.UNKNOWN

            # 3. Atomic attribute evaluation
            if self.operator not in _ALLOWED_ATOMIC_OPS:
                raise ValueError(f"Unsupported CausalPredicate operator: {self.operator!r}")
            if self.variable not in features:
                return TruthValue.UNKNOWN
            val = features[self.variable]
            if val is None:
                return TruthValue.UNKNOWN
            if self.operator == "==":
                return TruthValue.TRUE if self._values_equal(val, self.value) else TruthValue.FALSE
            if self.operator == "!=":
                return TruthValue.FALSE if self._values_equal(val, self.value) else TruthValue.TRUE
            if self.operator == "in":
                return TruthValue.TRUE if self._member_in(val, self.value) else TruthValue.FALSE
            if self.operator == "contains":
                return TruthValue.TRUE if self._member_in(self.value, val) else TruthValue.FALSE

            if (
                isinstance(val, bool)
                or isinstance(self.value, bool)
                or not isinstance(val, (int, float))
                or not isinstance(self.value, (int, float))
            ):
                return TruthValue.FALSE
            fval = float(val)
            fthresh = float(self.value)
            if not (math.isfinite(fval) and math.isfinite(fthresh)):
                return TruthValue.UNKNOWN
            if self.operator == "<":
                return TruthValue.TRUE if fval < fthresh else TruthValue.FALSE
            if self.operator == "<=":
                return TruthValue.TRUE if fval <= fthresh else TruthValue.FALSE
            if self.operator == ">":
                return TruthValue.TRUE if fval > fthresh else TruthValue.FALSE
            if self.operator == ">=":
                return TruthValue.TRUE if fval >= fthresh else TruthValue.FALSE
            return TruthValue.UNKNOWN
        finally:
            visited.discard(self_id)

    def evaluate(
        self,
        features: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Fail-closed boolean view of Kleene evaluation: True only when proven TRUE."""
        return self.evaluate_trivalent(features, context) is TruthValue.TRUE

    def describe(self) -> str:
        """Generate human-readable and formal logical description."""
        if self.logic_op == LogicOperator.AND:
            parts = [
                f"({c.describe()})" if c.is_composite() else c.describe() for c in self.children
            ]
            return " ∧ ".join(parts)
        elif self.logic_op == LogicOperator.OR:
            parts = [
                f"({c.describe()})" if c.is_composite() else c.describe() for c in self.children
            ]
            return " ∨ ".join(parts)
        elif self.logic_op == LogicOperator.NOT:
            child_desc = self.children[0].describe() if self.children else "true"
            return f"¬({child_desc})"
        elif self.is_relational():
            target = self.target_entity if self.target_entity != "" else self.value
            if self.operator == "==":
                return f"{self.relation}(x, {target})"
            return f"{self.relation}(x, {target}) {self.operator} true"
        return f"{self.variable} {self.operator} {self.value}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize predicate tree to a versioned dictionary preserving epistemic metadata."""
        return {
            "schema_version": 2,
            "variable": self.variable,
            "operator": self.operator,
            "value": copy.deepcopy(self.value),
            "relation": self.relation,
            "target_entity": self.target_entity,
            "logic_op": self.logic_op.value if self.logic_op else None,
            "children": [c.to_dict() for c in self.children],
            "causal_status": self.causal_status,
            "confidence": float(self.confidence),
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, _depth: int = 0) -> CausalPredicate:
        """Deserialize dictionary into predicate tree preserving falsification & confidence state."""
        if _depth > _MAX_PREDICATE_DEPTH:
            raise ValueError("CausalPredicate payload exceeded maximum nesting depth")
        if not isinstance(data, dict):
            raise ValueError(f"CausalPredicate payload must be a dict, got {type(data).__name__}")

        raw_lop = data.get("logic_op")
        lop = LogicOperator(raw_lop) if raw_lop is not None else None

        raw_children = data.get("children", [])
        if raw_children is None or not isinstance(raw_children, list):
            raise ValueError("CausalPredicate 'children' must be a list")
        children = [cls.from_dict(c, _depth=_depth + 1) for c in raw_children]

        raw_op = data.get("operator", "==")
        if not isinstance(raw_op, str) or raw_op not in _ALLOWED_ATOMIC_OPS:
            raise ValueError(f"Invalid CausalPredicate operator: {raw_op!r}")

        is_v2 = "schema_version" in data and int(data["schema_version"]) >= 2
        if "confidence" in data and data["confidence"] is not None:
            raw_conf = data["confidence"]
            if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
                raise ValueError(f"Invalid confidence type: {type(raw_conf).__name__}")
            confidence = float(raw_conf)
            if not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
                raise ValueError(f"Confidence out of [0.0, 1.0] bounds: {confidence}")
        else:
            # Unversioned legacy payloads without explicit confidence do not auto-upgrade to 1.0
            confidence = 0.5 if not is_v2 else 1.0

        causal_status = data.get("causal_status", "HYPOTHESISED")
        if not isinstance(causal_status, str) or causal_status not in _ALLOWED_CAUSAL_STATUSES:
            raise ValueError(f"Invalid causal_status: {causal_status!r}")

        raw_meta = data.get("metadata", {})
        if raw_meta is None or not isinstance(raw_meta, dict):
            raise ValueError("CausalPredicate 'metadata' must be a dict")

        return cls(
            variable=str(data.get("variable", "")),
            operator=raw_op,
            value=copy.deepcopy(data.get("value")),
            relation=str(data.get("relation", "")),
            target_entity=str(data.get("target_entity", "")),
            logic_op=lop,
            children=children,
            causal_status=causal_status,
            confidence=confidence,
            metadata=copy.deepcopy(raw_meta),
        )


@dataclass
class BeliefTransitionEvent:
    """An immutable record of a developmental or cognitive belief transition."""

    event_id: str = field(default_factory=lambda: f"bte_{uuid.uuid4().hex[:8]}")
    event_type: BeliefTransitionType = BeliefTransitionType.HYPOTHESIS_CREATED
    step_index: int = 0
    hypothesis_id: str = ""
    variable: str = ""  # e.g. "color", "mass", "shape", "feature_x"
    condition: str = ""  # e.g. "color == 'red'", "mass < 5.0"
    prior_confidence: float = 0.0
    posterior_confidence: float = 0.0
    is_falsified: bool = False
    evidence: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


@dataclass
class CausalHypothesis:
    """State tracker for candidate causal relationships."""

    hypothesis_id: str = field(default_factory=lambda: f"hyp_{uuid.uuid4().hex[:6]}")
    action: Any = "PUSH"
    variable: str = "color"
    operator: str = "=="
    value: Any = "red"
    consequence: str = "MOVES"
    confidence: float = 0.5
    interventions_tested: int = 0
    falsified: bool = False
    confirmed: bool = False
    supporting_episodes: list[str] = field(default_factory=list)
    counterexamples: list[str] = field(default_factory=list)
    predicate: CausalPredicate | None = None
    alpha_support: float = 1.0
    beta_against: float = 1.0
    seen_evidence_keys: set[str] = field(default_factory=set)
    evidence_records: list[dict[str, Any]] = field(default_factory=list)
    version: int = 0
    owner_principal: str = ""
    shared: bool = False

    @property
    def epistemic_uncertainty(self) -> float:
        """Beta posterior standard deviation scaled to ``[0.0, 1.0]`` (0.5 at max uncertainty)."""
        a = max(1e-6, float(self.alpha_support))
        b = max(1e-6, float(self.beta_against))
        s = a + b
        var = (a * b) / (s * s * (s + 1.0))
        return max(0.0, min(1.0, 2.0 * math.sqrt(var)))

    def snapshot_state(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of mutable revision state for atomic commit."""
        return {
            "hypothesis_id": self.hypothesis_id,
            "confidence": float(self.confidence),
            "interventions_tested": int(self.interventions_tested),
            "falsified": bool(self.falsified),
            "confirmed": bool(self.confirmed),
            "alpha_support": float(self.alpha_support),
            "beta_against": float(self.beta_against),
            "supporting_episodes": list(self.supporting_episodes),
            "counterexamples": list(self.counterexamples),
            "seen_evidence_keys": sorted(self.seen_evidence_keys),
            "evidence_records": copy.deepcopy(self.evidence_records),
            "version": int(self.version),
            "owner_principal": str(self.owner_principal),
            "shared": bool(self.shared),
        }

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore hypothesis revision state from a durable snapshot dictionary."""
        self.confidence = float(state.get("confidence", self.confidence))
        self.interventions_tested = int(
            state.get("interventions_tested", self.interventions_tested)
        )
        self.falsified = bool(state.get("falsified", self.falsified))
        self.confirmed = bool(state.get("confirmed", self.confirmed))
        self.alpha_support = float(state.get("alpha_support", self.alpha_support))
        self.beta_against = float(state.get("beta_against", self.beta_against))
        self.supporting_episodes = list(state.get("supporting_episodes", self.supporting_episodes))
        self.counterexamples = list(state.get("counterexamples", self.counterexamples))
        self.seen_evidence_keys = set(state.get("seen_evidence_keys", self.seen_evidence_keys))
        self.evidence_records = copy.deepcopy(state.get("evidence_records", self.evidence_records))
        self.version = int(state.get("version", self.version))
        self.owner_principal = str(state.get("owner_principal", self.owner_principal))
        self.shared = bool(state.get("shared", self.shared))

    def get_predicate(self) -> CausalPredicate:
        """Return existing predicate or synthesize atomic CausalPredicate."""
        if self.predicate is not None:
            return self.predicate
        return CausalPredicate(
            variable=self.variable,
            operator=self.operator,
            value=self.value,
        )

    def describe(self) -> str:
        """Format causal hypothesis into symbolic statement."""
        act_val = self.action.value if isinstance(self.action, Enum) else str(self.action)
        if self.predicate is not None:
            return f"{act_val}(x) ∧ ({self.predicate.describe()}) => {self.consequence}"
        return (
            f"{act_val}(x) ∧ ({self.variable} {self.operator} {self.value}) => {self.consequence}"
        )
