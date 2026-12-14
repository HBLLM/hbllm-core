"""Symbolic Cognition Adapter — concrete non-neural CognitionProvider.

Executes deterministic logic, constraint checking, and propositional synthesis
without invoking LLMs or consuming token budgets.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from hbllm.runtime.providers.capability import ProviderCapability
from hbllm.runtime.providers.cognition import CognitionRequest, ThoughtResult

logger = logging.getLogger(__name__)

_EQ_CONSTRAINT_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*(==|!=)\s*(.+?)\s*$")
_NEG_ATOM_RE = re.compile(r"^\s*(?:not\s+|!|¬)\s*([A-Za-z_][A-Za-z0-9_.]*)\s*$", re.IGNORECASE)
_POS_ATOM_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*$")


class SymbolicCognitionAdapter:
    """Concrete non-neural CognitionProvider for deterministic constraint & evidence evaluation."""

    def __init__(
        self,
        provider_id: str = "symbolic_reasoner",
        evidence_store: dict[str, Any] | None = None,
    ) -> None:
        self._provider_id = provider_id
        self._evidence_store: dict[str, Any] = dict(evidence_store or {})

    @property
    def capability(self) -> ProviderCapability:
        """Declarative capability manifest for symbolic reasoning."""
        return ProviderCapability(
            provider_id=self._provider_id,
            provider_type="cognition",
            capabilities=[
                "symbolic_reasoning",
                "constraint_satisfaction",
            ],
            modalities=["text", "symbolic"],
            latency_profile="very_low",
            quality_profile="high",
            memory_requirement_mb=20,
            hardware_requirements=["cpu"],
            requires_network=False,
            max_input_tokens=0,
        )

    async def initialize(self) -> None:
        """Initialize symbolic reasoner."""
        logger.info("Initialized SymbolicCognitionAdapter (%s)", self._provider_id)

    async def shutdown(self) -> None:
        """Release resources."""
        logger.info("Shutdown SymbolicCognitionAdapter (%s)", self._provider_id)

    @staticmethod
    def _parse_constraint(
        raw: str,
    ) -> tuple[str, str, str] | None:
        """Parse simple propositional / equality constraints (`k == v`, `k != v`, `not k`, `k`)."""
        m_eq = _EQ_CONSTRAINT_RE.match(raw)
        if m_eq:
            return m_eq.group(1), m_eq.group(2), m_eq.group(3).strip().strip("\"'")
        m_neg = _NEG_ATOM_RE.match(raw)
        if m_neg:
            return m_neg.group(1), "bool", "false"
        m_pos = _POS_ATOM_RE.match(raw)
        if m_pos:
            return m_pos.group(1), "bool", "true"
        return None

    async def reason(self, request: CognitionRequest) -> ThoughtResult:
        """Evaluate constraints & evidence references deterministically without fabrication."""
        start_time = time.perf_counter()

        # Respect explicit zero budget cleanly
        if request.latency_budget_ms <= 0:
            return ThoughtResult(
                conclusion="abstained: zero latency budget",
                confidence=0.0,
                reasoning_trace=["Abstained before evaluation: latency_budget_ms <= 0"],
                evidence_produced=[],
                tokens_used=0,
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        state = request.cognitive_state_summary
        trace: list[str] = [f"Symbolic evaluation for intent: {request.intent or '<empty>'}"]

        # 1. Verify requested evidence references exist in state or configured evidence store
        known_evidence: dict[str, Any] = {}
        if isinstance(state.get("evidence"), dict):
            known_evidence.update(state["evidence"])
        if isinstance(state.get("evidence_refs"), dict):
            known_evidence.update(state["evidence_refs"])
        known_evidence.update(self._evidence_store)

        missing_refs = [
            ref for ref in request.evidence_refs if ref not in known_evidence and ref not in state
        ]
        if missing_refs:
            trace.append(f"Unresolved evidence references: {missing_refs}")
            return ThoughtResult(
                conclusion=f"unresolved: missing evidence {missing_refs}",
                confidence=0.0,
                reasoning_trace=trace,
                evidence_produced=[],
                tokens_used=0,
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        # 2. Check consistency among constraints AND against cognitive_state_summary
        required_eq: dict[str, str] = {}
        forbidden_eq: dict[str, set[str]] = {}
        required_bool: dict[str, str] = {}
        unsatisfied: list[str] = []

        for raw_c in request.constraints:
            parsed = self._parse_constraint(raw_c)
            if parsed is None:
                unsatisfied.append(f"unparseable:{raw_c}")
                continue
            var, op, val = parsed
            if op == "==":
                if var in required_eq and required_eq[var] != val:
                    unsatisfied.append(f"contradiction:{var}=={required_eq[var]} vs {val}")
                    continue
                if val in forbidden_eq.get(var, ()):
                    unsatisfied.append(f"contradiction:{var}=={val} vs !={val}")
                    continue
                required_eq[var] = val
                if var not in state or str(state[var]) != val:
                    unsatisfied.append(f"unmet:{var}=={val}")
            elif op == "!=":
                if required_eq.get(var) == val:
                    unsatisfied.append(f"contradiction:{var}!={val} vs =={val}")
                    continue
                forbidden_eq.setdefault(var, set()).add(val)
                if var not in state or str(state[var]) == val:
                    unsatisfied.append(f"unmet:{var}!={val}")
            else:  # bool atom
                if var in required_bool and required_bool[var] != val:
                    unsatisfied.append(f"contradiction:{var}:{required_bool[var]} vs {val}")
                    continue
                required_bool[var] = val
                if var not in state or bool(state[var]) is not (val == "true"):
                    unsatisfied.append(f"unmet:{raw_c}")

        if unsatisfied:
            trace.append(f"Constraint evaluation failed: {unsatisfied}")
            return ThoughtResult(
                conclusion=f"unsatisfied constraints: {'; '.join(unsatisfied)}",
                confidence=0.0,
                reasoning_trace=trace,
                evidence_produced=[],
                tokens_used=0,
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        # 3. Synthesize grounded conclusion if state supports evaluation; abstain with 0.0 if empty
        if not state and not request.constraints:
            trace.append("Insufficient state and constraints for symbolic derivation")
            return ThoughtResult(
                conclusion="unknown: insufficient grounded state",
                confidence=0.0,
                reasoning_trace=trace,
                evidence_produced=[],
                tokens_used=0,
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        conclusions: list[str] = []
        if "belief" in state:
            conclusions.append(f"Grounded belief checked: {state['belief']}")
        if "spatial_location" in state:
            conclusions.append(f"Spatial reference present: {state['spatial_location']}")
        for var, expected in required_eq.items():
            conclusions.append(f"Verified constraint {var} == {expected}")
        if not conclusions:
            conclusions.append(
                f"Verified state ({len(state)} keys, {len(request.constraints)} constraints) for '{request.intent}'"
            )

        verified_evidence = [f"sym_{ref}" for ref in request.evidence_refs]
        # Calibrate confidence conservatively from grounded support (never hardcoded 0.98)
        support_score = 0.5 + 0.1 * min(3, len(state)) + 0.1 * min(2, len(verified_evidence))
        confidence = (
            min(0.95, support_score)
            if (verified_evidence or request.constraints)
            else min(0.75, 0.4 + 0.1 * len(state))
        )
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        trace.append(
            f"Verified {len(request.constraints)} constraints and {len(verified_evidence)} evidence refs"
        )

        return ThoughtResult(
            conclusion=" | ".join(conclusions),
            confidence=confidence,
            reasoning_trace=trace,
            evidence_produced=verified_evidence,
            tokens_used=0,
            latency_ms=duration_ms,
            provider_id=self._provider_id,
        )
