"""Verification Gate — Safety Filter Validating Real-World Confirmations Before Learning Promotion.

Constitutional and epistemic safety gate ensuring all candidate world model rules,
predictions, and state transformations pass strict validation standards before
being promoted into reality belief stores or dispatched to execution layers.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate

logger = logging.getLogger(__name__)


class VerificationStatus(StrEnum):
    """Categorical outcome of a verification evaluation."""

    APPROVED = "approved"
    REJECTED_CONFIRMATIONS = "rejected_confirmations"
    REJECTED_CONFIDENCE = "rejected_confidence"
    REJECTED_RISK = "rejected_risk"


class RiskLevel(StrEnum):
    """Operational risk classifications."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


_RISK_RANK: dict[RiskLevel, int] = {
    RiskLevel.LOW: 0,
    RiskLevel.MEDIUM: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}


def _parse_risk_level(value: RiskLevel | str) -> RiskLevel | None:
    if isinstance(value, RiskLevel):
        return value
    if not isinstance(value, str):
        return None
    normalized = value.strip().upper()
    for member in RiskLevel:
        if member.value == normalized:
            return member
    return None


def _is_valid_probability(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    val = float(value)
    return math.isfinite(val) and 0.0 <= val <= 1.0


@dataclass(frozen=True)
class VerificationResult:
    """Structured decision output from VerificationGate."""

    status: VerificationStatus
    is_approved: bool
    confidence: float
    confirmations: int
    reason: str

    def to_causal_predicate(self) -> CausalPredicate:
        """Export verification result as a declarative HCIR CausalPredicate."""
        return CausalPredicate(
            variable="verification_gate",
            operator="==",
            value=self.is_approved,
            relation=str(self.status),
            target_entity="reality",
        )


@dataclass
class VerificationGate:
    """Safety gate evaluating eligibility of simulation predictions for reality-verified learning promotion."""

    min_confirmations: int = 1
    min_confidence: float = 0.80
    max_risk_level: RiskLevel | str = RiskLevel.LOW

    def evaluate_verification(
        self,
        confirmations: int,
        confidence: float,
        risk_level: RiskLevel | str = RiskLevel.LOW,
    ) -> VerificationResult:
        """Evaluate prediction promotion under formal constitutional safety criteria."""
        if (
            isinstance(self.min_confirmations, bool)
            or not isinstance(self.min_confirmations, int)
            or self.min_confirmations < 0
        ):
            reason = f"invalid gate min_confirmations threshold: {self.min_confirmations!r}"
            logger.info("VerificationGate rejected: %s", reason)
            return VerificationResult(
                status=VerificationStatus.REJECTED_CONFIRMATIONS,
                is_approved=False,
                confidence=0.0,
                confirmations=0,
                reason=reason,
            )

        if (
            isinstance(confirmations, bool)
            or not isinstance(confirmations, int)
            or confirmations < 0
        ):
            reason = f"invalid confirmations count: {confirmations!r}"
            logger.info("VerificationGate rejected: %s", reason)
            return VerificationResult(
                status=VerificationStatus.REJECTED_CONFIRMATIONS,
                is_approved=False,
                confidence=0.0,
                confirmations=0,
                reason=reason,
            )

        if confirmations < self.min_confirmations:
            reason = f"confirmations {confirmations} < required {self.min_confirmations}"
            logger.info("VerificationGate rejected: %s", reason)
            return VerificationResult(
                status=VerificationStatus.REJECTED_CONFIRMATIONS,
                is_approved=False,
                confidence=float(confidence) if _is_valid_probability(confidence) else 0.0,
                confirmations=confirmations,
                reason=reason,
            )

        if not _is_valid_probability(self.min_confidence) or not _is_valid_probability(confidence):
            reason = f"invalid or non-finite confidence {confidence!r} (threshold {self.min_confidence!r})"
            logger.info("VerificationGate rejected: %s", reason)
            return VerificationResult(
                status=VerificationStatus.REJECTED_CONFIDENCE,
                is_approved=False,
                confidence=0.0,
                confirmations=confirmations,
                reason=reason,
            )

        conf_val = float(confidence)
        min_conf_val = float(self.min_confidence)
        if conf_val < min_conf_val:
            reason = f"confidence {conf_val:.2f} < required {min_conf_val:.2f}"
            logger.info("VerificationGate rejected: %s", reason)
            return VerificationResult(
                status=VerificationStatus.REJECTED_CONFIDENCE,
                is_approved=False,
                confidence=conf_val,
                confirmations=confirmations,
                reason=reason,
            )

        parsed_max_risk = _parse_risk_level(self.max_risk_level)
        parsed_risk = _parse_risk_level(risk_level)
        if parsed_max_risk is None or parsed_risk is None:
            reason = f"invalid risk level {risk_level!r} or ceiling {self.max_risk_level!r}"
            logger.info("VerificationGate rejected: %s", reason)
            return VerificationResult(
                status=VerificationStatus.REJECTED_RISK,
                is_approved=False,
                confidence=conf_val,
                confirmations=confirmations,
                reason=reason,
            )

        if _RISK_RANK[parsed_risk] > _RISK_RANK[parsed_max_risk]:
            reason = f"risk {parsed_risk.value} exceeds max allowed {parsed_max_risk.value}"
            logger.info("VerificationGate rejected: %s", reason)
            return VerificationResult(
                status=VerificationStatus.REJECTED_RISK,
                is_approved=False,
                confidence=conf_val,
                confirmations=confirmations,
                reason=reason,
            )

        reason = "All promotion safety criteria satisfied."
        logger.info(
            "VerificationGate APPROVED promotion: confirmations=%d, confidence=%.2f, risk=%s",
            confirmations,
            conf_val,
            parsed_risk.value,
        )
        return VerificationResult(
            status=VerificationStatus.APPROVED,
            is_approved=True,
            confidence=conf_val,
            confirmations=confirmations,
            reason=reason,
        )

    def evaluate_eligibility(
        self,
        confirmations: int,
        confidence: float,
        risk_level: RiskLevel | str = "LOW",
    ) -> bool:
        """Return True if prediction meets all verification gate safety criteria."""
        return self.evaluate_verification(confirmations, confidence, risk_level).is_approved

    def verify_transactions(self, operations: list[TransactionOperation]) -> tuple[bool, list[str]]:
        """Verify proposed state transactions against constitutional invariants."""
        violations: list[str] = []
        if not operations:
            return True, []

        seen_nodes: set[str] = set()
        for i, op in enumerate(operations):
            if op.node_id is None:
                violations.append(f"Operation {i} missing required node_id.")
            elif op.op == TransactionOp.ADD_NODE and op.node_id in seen_nodes:
                violations.append(
                    f"Operation {i} attempts duplicate insertion of node {op.node_id}."
                )
            elif op.node_id:
                seen_nodes.add(op.node_id)

        return len(violations) == 0, violations

    @staticmethod
    def verify_internal_consistency(rules: list[dict[str, Any]]) -> tuple[bool, list[str]]:
        """W151: Internal world-model consistency check between co-existing transition rules."""
        conflicts: list[str] = []
        seen_conditions: dict[str, Any] = {}
        for r in rules:
            cond = str(r.get("condition"))
            eff = r.get("effect")
            if cond in seen_conditions and seen_conditions[cond] != eff:
                conflicts.append(
                    f"Contradictory effect for condition '{cond}': {seen_conditions[cond]} vs {eff}"
                )
            else:
                seen_conditions[cond] = eff

        return len(conflicts) == 0, conflicts

    @staticmethod
    def verify_constraint_satisfaction(
        state: dict[str, Any],
        constraints: list[Callable[[dict[str, Any]], bool]],
    ) -> tuple[bool, list[str]]:
        """W152: Constraint satisfaction verification ensuring invariant physical/topological invariants."""
        violations: list[str] = []
        for i, c in enumerate(constraints):
            try:
                if not c(state):
                    violations.append(f"Constraint {i} violated by state")
            except Exception as e:
                violations.append(f"Constraint {i} evaluation error: {e}")

        return len(violations) == 0, violations

    @staticmethod
    def detect_contradictory_transitions(
        transitions: list[tuple[Any, Any, Any]],
    ) -> list[tuple[Any, Any, Any, Any]]:
        """W153: Contradictory transition detection ((s, a) -> s1 vs (s, a) -> s2)."""
        seen: dict[tuple[Any, Any], Any] = {}
        contradictions = []
        for s, a, next_s in transitions:
            key = (str(s), str(a))
            if key in seen and seen[key] != str(next_s):
                contradictions.append((s, a, seen[key], next_s))
            else:
                seen[key] = str(next_s)
        return contradictions

    @staticmethod
    def compare_simulation_to_observation(
        simulated_state: dict[str, Any],
        observed_state: dict[str, Any],
    ) -> dict[str, Any]:
        """W154: Simulation-versus-observation comparison measuring empirical prediction error."""
        all_keys = set(simulated_state.keys()) | set(observed_state.keys())
        matches = 0
        mismatches: dict[str, tuple[Any, Any]] = {}

        for k in all_keys:
            sim_val = simulated_state.get(k)
            obs_val = observed_state.get(k)
            if sim_val == obs_val:
                matches += 1
            else:
                mismatches[k] = (sim_val, obs_val)

        total = len(all_keys) or 1
        accuracy = matches / total
        return {
            "accuracy": accuracy,
            "is_exact_match": len(mismatches) == 0,
            "mismatch_count": len(mismatches),
            "mismatches": mismatches,
        }

    @staticmethod
    def reject_falsified_hypothesis(
        hypothesis_id: str,
        counterexample: dict[str, Any],
        active_hypotheses: dict[str, Any],
    ) -> bool:
        """W155: Failed hypothesis rejection upon empirical Popperian falsification."""
        if hypothesis_id in active_hypotheses:
            del active_hypotheses[hypothesis_id]
            logger.info(
                "Hypothesis %s rejected upon counterexample %s", hypothesis_id, counterexample
            )
            return True
        return False

    @staticmethod
    def minimal_change_model_revision(
        base_model: dict[str, Any],
        failed_rule_key: str,
        patched_value: Any,
    ) -> dict[str, Any]:
        """W156: Minimal-change model revision preserving all non-falsified invariants."""
        revised = dict(base_model)
        revised[failed_rule_key] = patched_value
        return revised

    @staticmethod
    def compare_alternative_models(
        candidate_models: list[dict[str, Any]],
        validation_pairs: list[tuple[dict[str, Any], Any]],
    ) -> dict[str, Any]:
        """W157: Alternative model comparison selecting the hypothesis with highest empirical accuracy and MDL simplicity."""
        scored: list[dict[str, Any]] = []
        for i, model in enumerate(candidate_models):
            correct = 0
            for x, y_true in validation_pairs:
                predict_fn = model.get("predict_fn", lambda s: s)
                y_pred = predict_fn(x)
                if y_pred == y_true:
                    correct += 1
            acc = correct / len(validation_pairs) if validation_pairs else 1.0
            complexity = float(model.get("complexity", 1.0))
            score = acc - 0.05 * complexity
            scored.append({"model_idx": i, "model": model, "accuracy": acc, "score": score})

        scored.sort(key=lambda s: s["score"], reverse=True)
        return scored[0] if scored else {}

    @staticmethod
    def verify_replay_reproducibility(
        seed: int,
        action_history: list[int],
        simulator_fn: Callable[[int, list[int]], Any],
    ) -> bool:
        """W158: Deterministic replay and reproducibility verification."""
        run1 = simulator_fn(seed, action_history)
        run2 = simulator_fn(seed, action_history)
        return bool(run1 == run2)

    @staticmethod
    def validate_final_prediction(
        prediction: Any,
        confidence: float,
        min_confidence: float = 0.75,
    ) -> tuple[bool, str]:
        """W160: Final prediction validation asserting confidence safety threshold before action dispatch."""
        if prediction is None:
            return False, "null_prediction"
        if not _is_valid_probability(confidence):
            return False, f"invalid_confidence_{confidence!r}"
        if not _is_valid_probability(min_confidence):
            return False, f"invalid_min_confidence_{min_confidence!r}"
        conf_val = float(confidence)
        min_val = float(min_confidence)
        if conf_val < min_val:
            return False, f"insufficient_confidence_{conf_val:.2f}_below_{min_val:.2f}"
        return True, "validated"


@dataclass
class ModelVersionRecord:
    """W159: Model versioning metadata capturing lineage and provenance."""

    version_id: str
    parent_version_id: str | None
    author_faculty: str
    timestamp_iso: str
    description: str
    checkpoint_hash: str
    is_active: bool = True

    def to_causal_predicate(self) -> CausalPredicate:
        """Export version provenance record into a formal declarative CausalPredicate."""
        return CausalPredicate(
            variable="model_version",
            operator="==",
            value=self.version_id,
            relation=self.parent_version_id or "root",
            target_entity="provenance",
        )


class ModelProvenanceTracker:
    """W159: Tracks world-model versioning, lineage DAGs, and empirical provenance."""

    def __init__(self) -> None:
        self.versions: dict[str, ModelVersionRecord] = {}
        self.active_version_id: str | None = None

    def register_version(
        self,
        version_id: str,
        parent_version_id: str | None = None,
        author_faculty: str = "HCIR_COGNITIVE_CORE",
        description: str = "",
        checkpoint_hash: str | None = None,
        artifact_state: Any | None = None,
    ) -> ModelVersionRecord:
        """Register a new world-model version in the provenance DAG."""
        if not isinstance(version_id, str) or not version_id.strip():
            raise ValueError("version_id must be a non-empty string")
        if version_id in self.versions:
            raise ValueError(f"Model version '{version_id}' is already registered")
        if parent_version_id is not None:
            if parent_version_id == version_id:
                raise ValueError(f"Model version '{version_id}' cannot be its own parent")
            if parent_version_id not in self.versions:
                raise ValueError(f"Unknown parent_version_id '{parent_version_id}'")

        timestamp_iso = datetime.now(UTC).isoformat()
        resolved_hash = (checkpoint_hash or "").strip()
        if not resolved_hash:
            digest_payload = {
                "version_id": version_id,
                "parent_version_id": parent_version_id,
                "author_faculty": author_faculty,
                "description": description,
                "timestamp_iso": timestamp_iso,
                "artifact_state": artifact_state,
            }
            canonical = json.dumps(
                digest_payload, sort_keys=True, separators=(",", ":"), default=str
            )
            resolved_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

        if self.active_version_id and self.active_version_id in self.versions:
            self.versions[self.active_version_id].is_active = False

        record = ModelVersionRecord(
            version_id=version_id,
            parent_version_id=parent_version_id,
            author_faculty=author_faculty,
            timestamp_iso=timestamp_iso,
            description=description,
            checkpoint_hash=resolved_hash,
            is_active=True,
        )
        self.versions[version_id] = record
        self.active_version_id = version_id
        return record

    def get_lineage(self, version_id: str) -> list[str]:
        """Trace lineage path from the given version back to root ancestor."""
        lineage: list[str] = []
        visited: set[str] = set()
        curr: str | None = version_id
        max_steps = len(self.versions) + 1
        while curr is not None and len(lineage) < max_steps:
            if curr in visited:
                raise ValueError(f"Cycle detected in model provenance lineage at '{curr}'")
            visited.add(curr)
            lineage.append(curr)
            curr = self.versions[curr].parent_version_id if curr in self.versions else None
        return lineage

    def export_causal_predicates(self) -> list[CausalPredicate]:
        """Export complete lineage DAG as declarative causal predicates."""
        return [ver.to_causal_predicate() for ver in self.versions.values()]

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transactions for version tracking."""
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=f"provenance_{ver.version_id}",
                node_data={
                    "id": f"provenance_{ver.version_id}",
                    "node_type": "model_version",
                    "category": "provenance",
                    "version_id": ver.version_id,
                    "parent_version_id": ver.parent_version_id,
                    "author_faculty": ver.author_faculty,
                    "checkpoint_hash": ver.checkpoint_hash,
                },
            )
            for ver in self.versions.values()
        ]
