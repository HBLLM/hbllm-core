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
    def _strip_single_quotes(raw_val: str) -> tuple[str, bool]:
        s = raw_val.strip()
        if len(s) >= 2 and ((s[0] == "'" and s[-1] == "'") or (s[0] == '"' and s[-1] == '"')):
            return s[1:-1], True
        return s, False

    @classmethod
    def _parse_typed_literal(cls, raw_val: str) -> Any:
        unquoted, was_quoted = cls._strip_single_quotes(raw_val)
        if was_quoted:
            return unquoted
        low = unquoted.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        if low in ("none", "null"):
            return None
        try:
            if re.fullmatch(r"[+-]?\d+", unquoted):
                return int(unquoted)
            if re.fullmatch(
                r"[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d+[eE][+-]?\d+)", unquoted
            ):
                return float(unquoted)
        except ValueError:
            pass
        return unquoted

    @classmethod
    def _parse_constraint(
        cls,
        raw: str,
    ) -> tuple[str, str, Any] | None:
        """Parse propositional/equality constraints (`k == v`, `k != v`, `not k`, `k`)."""
        m_eq = _EQ_CONSTRAINT_RE.match(raw)
        if m_eq:
            return m_eq.group(1), m_eq.group(2), cls._parse_typed_literal(m_eq.group(3))
        m_neg = _NEG_ATOM_RE.match(raw)
        if m_neg:
            return m_neg.group(1), "bool", False
        m_pos = _POS_ATOM_RE.match(raw)
        if m_pos:
            return m_pos.group(1), "bool", True
        return None

    @staticmethod
    def _resolve_state_value(state: dict[str, Any], var: str) -> tuple[bool, Any]:
        if var in state:
            return True, state[var]
        if "." in var:
            cur: Any = state
            for part in var.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    return False, None
            return True, cur
        return False, None

    @staticmethod
    def _coerce_bool(val: Any) -> bool | None:
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return val != 0
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in ("true", "1", "yes", "on"):
                return True
            if norm in ("false", "0", "no", "off", ""):
                return False
            return None
        if val is None:
            return False
        return bool(val)

    @staticmethod
    def _typed_equals(actual: Any, expected: Any) -> bool:
        if isinstance(expected, bool):
            return isinstance(actual, bool) and actual is expected
        if isinstance(actual, bool):
            return False
        if isinstance(expected, (int, float)):
            return (
                isinstance(actual, (int, float))
                and not isinstance(actual, bool)
                and actual == expected
            )
        if isinstance(actual, (int, float)):
            return False
        if expected is None:
            return actual is None
        if isinstance(expected, str):
            return isinstance(actual, str) and actual == expected
        return bool(actual == expected)

    @classmethod
    def _classify_evidence(
        cls,
        val: Any,
        *,
        request: CognitionRequest,
        state: dict[str, Any],
        now_ts: float,
    ) -> str:
        """Classify an evidence item as 'supports', 'refutes', or 'irrelevant'."""
        if val is False or val is None:
            return "refutes"
        if isinstance(val, bool):
            return "supports"
        if isinstance(val, str):
            norm = val.strip().lower()
            if norm in ("false", "refuted", "contradicted", "denied", ""):
                return "refutes"
            if norm in ("true", "verified", "supported", "confirmed", "ok", "valid", "approved"):
                return "supports"
            return "irrelevant"
        if isinstance(val, dict):
            if val.get("refutes") is True or val.get("supports") is False:
                return "refutes"
            if val.get("verified") is False or val.get("ok") is False or val.get("valid") is False:
                return "refutes"
            verdict = str(val.get("verdict", val.get("status", ""))).strip().lower()
            if verdict in ("refuted", "contradicted", "false", "denied", "rejected"):
                return "refutes"

            # Expiration / freshness check
            exp = val.get("expires_at", val.get("valid_until"))
            if isinstance(exp, (int, float)) and not isinstance(exp, bool) and float(exp) < now_ts:
                return "irrelevant"
            if exp is not None and not isinstance(exp, (int, float)):
                return "irrelevant"
            ts_val = val.get("timestamp")
            ttl_val = val.get("ttl_s")
            if (
                isinstance(ts_val, (int, float))
                and not isinstance(ts_val, bool)
                and isinstance(ttl_val, (int, float))
                and not isinstance(ttl_val, bool)
                and (float(ts_val) + float(ttl_val)) < now_ts
            ):
                return "irrelevant"

            # Provenance / trust check
            if val.get("trusted") is False or str(val.get("origin", "")).strip().lower() in (
                "untrusted",
                "unknown",
                "synthetic_placeholder",
            ):
                return "irrelevant"

            # Tenant & scope binding check
            req_tenant = state.get("tenant_id")
            ev_tenant = val.get("tenant_id")
            if (
                ev_tenant is not None
                and req_tenant is not None
                and str(ev_tenant) != str(req_tenant)
            ):
                return "irrelevant"
            req_scope = state.get("scope")
            ev_scope = val.get("scope")
            if ev_scope is not None and req_scope is not None and str(ev_scope) != str(req_scope):
                return "irrelevant"

            # Relevance binding against intent / proposition / subject / constraints
            req_intent = (request.intent or "").strip().lower()
            ev_intent = val.get("intent")
            if ev_intent is not None:
                if not req_intent or str(ev_intent).strip().lower() != req_intent:
                    return "irrelevant"

            ev_prop = val.get("proposition", val.get("subject", val.get("target")))
            if ev_prop is not None:
                ev_prop_str = str(ev_prop).strip().lower()
                if not ev_prop_str:
                    return "irrelevant"
                candidates: set[str] = set()
                if req_intent:
                    candidates.add(req_intent)
                for g in request.goals:
                    if isinstance(g, str) and g.strip():
                        candidates.add(g.strip().lower())
                if isinstance(state.get("proposition"), str):
                    candidates.add(state["proposition"].strip().lower())
                if isinstance(state.get("belief"), str):
                    candidates.add(state["belief"].strip().lower())
                for c in request.constraints:
                    parsed = cls._parse_constraint(c)
                    if parsed is not None:
                        candidates.add(parsed[0].strip().lower())
                if ev_prop_str not in candidates and not any(
                    ev_prop_str in cand for cand in candidates
                ):
                    return "irrelevant"

            # Explicit positive affirmation required — {} or {"foo": "bar"} cannot count as support
            has_positive = (
                val.get("supports") is True
                or val.get("verified") is True
                or val.get("ok") is True
                or val.get("confirmed") is True
                or val.get("valid") is True
                or verdict in ("verified", "supported", "confirmed", "true", "valid", "approved")
            )
            return "supports" if has_positive else "irrelevant"
        return "irrelevant"

    async def reason(self, request: CognitionRequest) -> ThoughtResult:
        """Evaluate typed constraints & evidence references without inflation or fabrication."""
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

        # 1. Verify deduplicated evidence references exist AND support (not refute) conclusion
        authoritative_evidence = dict(self._evidence_store)
        state_evidence: dict[str, Any] = {}
        if isinstance(state.get("evidence"), dict):
            state_evidence.update(state["evidence"])
        if isinstance(state.get("evidence_refs"), dict):
            state_evidence.update(state["evidence_refs"])

        unique_refs: list[str] = []
        seen_refs: set[str] = set()
        for raw_ref in request.evidence_refs:
            if not isinstance(raw_ref, str) or not raw_ref.strip():
                return ThoughtResult(
                    conclusion="unresolved: invalid empty evidence reference",
                    confidence=0.0,
                    reasoning_trace=[*trace, f"Rejected empty evidence ref: {raw_ref!r}"],
                    evidence_produced=[],
                    tokens_used=0,
                    latency_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )
            if raw_ref not in seen_refs:
                seen_refs.add(raw_ref)
                unique_refs.append(raw_ref)

        missing_refs: list[str] = []
        refuting_refs: list[str] = []
        irrelevant_refs: list[str] = []
        auth_verified_refs: list[str] = []
        state_verified_refs: list[str] = []
        now_ts = time.time()

        for ref in unique_refs:
            if ref in authoritative_evidence:
                ev_val = authoritative_evidence[ref]
                verdict_cls = self._classify_evidence(
                    ev_val, request=request, state=state, now_ts=now_ts
                )
                if verdict_cls == "refutes":
                    refuting_refs.append(ref)
                elif verdict_cls == "supports":
                    auth_verified_refs.append(ref)
                else:
                    irrelevant_refs.append(ref)
            elif ref in state_evidence:
                ev_val = state_evidence[ref]
                verdict_cls = self._classify_evidence(
                    ev_val, request=request, state=state, now_ts=now_ts
                )
                if verdict_cls == "refutes":
                    refuting_refs.append(ref)
                elif verdict_cls == "supports":
                    state_verified_refs.append(ref)
                else:
                    irrelevant_refs.append(ref)
            elif ref in state:
                ev_val = state[ref]
                verdict_cls = self._classify_evidence(
                    ev_val, request=request, state=state, now_ts=now_ts
                )
                if verdict_cls == "refutes":
                    refuting_refs.append(ref)
                elif verdict_cls == "supports":
                    state_verified_refs.append(ref)
                else:
                    irrelevant_refs.append(ref)
            else:
                missing_refs.append(ref)

        if missing_refs:
            trace.append(f"Unresolved evidence references: {missing_refs}")
            return ThoughtResult(
                conclusion=f"unknown: missing evidence {missing_refs}",
                confidence=0.0,
                reasoning_trace=trace,
                evidence_produced=[],
                tokens_used=0,
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        if refuting_refs:
            trace.append(f"Refuting evidence observed: {refuting_refs}")
            return ThoughtResult(
                conclusion=f"contradicted: refuting evidence {refuting_refs}",
                confidence=0.0,
                reasoning_trace=trace,
                evidence_produced=[],
                tokens_used=0,
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        if irrelevant_refs:
            trace.append(f"Unverified, expired, or irrelevant evidence: {irrelevant_refs}")
            return ThoughtResult(
                conclusion=f"unknown: unverified or irrelevant evidence {irrelevant_refs}",
                confidence=0.0,
                reasoning_trace=trace,
                evidence_produced=[],
                tokens_used=0,
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                provider_id=self._provider_id,
            )

        # 2. Check cross-constraint consistency AND typed evaluation against state
        required_eq: dict[str, Any] = {}
        forbidden_eq: dict[str, list[Any]] = {}
        required_bool: dict[str, bool] = {}
        unsatisfied: list[str] = []

        for raw_c in request.constraints:
            if (time.perf_counter() - start_time) * 1000.0 > request.latency_budget_ms:
                return ThoughtResult(
                    conclusion="abstained: latency budget exceeded",
                    confidence=0.0,
                    reasoning_trace=[*trace, "Stopped evaluation: elapsed > latency_budget_ms"],
                    evidence_produced=[],
                    tokens_used=0,
                    latency_ms=(time.perf_counter() - start_time) * 1000.0,
                    provider_id=self._provider_id,
                )

            parsed = self._parse_constraint(raw_c)
            if parsed is None:
                unsatisfied.append(f"unparseable:{raw_c}")
                continue
            var, op, expected = parsed

            if op == "==":
                if var in required_eq and not self._typed_equals(required_eq[var], expected):
                    unsatisfied.append(f"contradiction:{var}=={required_eq[var]!r} vs {expected!r}")
                    continue
                if any(self._typed_equals(fval, expected) for fval in forbidden_eq.get(var, ())):
                    unsatisfied.append(f"contradiction:{var}=={expected!r} vs !={expected!r}")
                    continue
                if (
                    var in required_bool
                    and isinstance(expected, bool)
                    and required_bool[var] is not expected
                ):
                    unsatisfied.append(
                        f"contradiction:{var}=={expected!r} vs bool={required_bool[var]}"
                    )
                    continue
                required_eq[var] = expected
                found, actual = self._resolve_state_value(state, var)
                if not found or not self._typed_equals(actual, expected):
                    unsatisfied.append(f"unmet:{var}=={expected!r}")
            elif op == "!=":
                if var in required_eq and self._typed_equals(required_eq[var], expected):
                    unsatisfied.append(f"contradiction:{var}!={expected!r} vs =={expected!r}")
                    continue
                if (
                    var in required_bool
                    and isinstance(expected, bool)
                    and required_bool[var] is expected
                ):
                    unsatisfied.append(
                        f"contradiction:{var}!={expected!r} vs bool={required_bool[var]}"
                    )
                    continue
                forbidden_eq.setdefault(var, []).append(expected)
                found, actual = self._resolve_state_value(state, var)
                if not found or self._typed_equals(actual, expected):
                    unsatisfied.append(f"unmet:{var}!={expected!r}")
            else:  # bool atom
                if not isinstance(expected, bool):
                    unsatisfied.append(f"unparseable:{raw_c}")
                    continue
                if var in required_bool and required_bool[var] is not expected:
                    unsatisfied.append(
                        f"contradiction:{var}:bool {required_bool[var]} vs {expected}"
                    )
                    continue
                if (
                    var in required_eq
                    and isinstance(required_eq[var], bool)
                    and required_eq[var] is not expected
                ):
                    unsatisfied.append(
                        f"contradiction:{var}=={required_eq[var]} vs bool={expected}"
                    )
                    continue
                if any(
                    isinstance(fval, bool) and fval is expected
                    for fval in forbidden_eq.get(var, ())
                ):
                    unsatisfied.append(f"contradiction:{var}!={expected} vs bool={expected}")
                    continue
                required_bool[var] = expected
                found, actual = self._resolve_state_value(state, var)
                coerced = self._coerce_bool(actual) if found else None
                if not found or coerced is None or coerced is not expected:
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

        # 3. Synthesize grounded conclusion ONLY when positive verification occurred
        norm_intent = (request.intent or "").strip().lower()
        has_valid_intent = bool(norm_intent) and norm_intent not in ("unknown", "none", "n/a")
        has_evaluable_work = bool(
            request.constraints or auth_verified_refs or state_verified_refs
        ) and (has_valid_intent or bool(request.constraints))
        if not has_evaluable_work:
            trace.append("No positively verified evidence or evaluable constraints")
            return ThoughtResult(
                conclusion="unknown: no evaluable constraints or verified support",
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
            conclusions.append(f"Verified constraint {var} == {expected!r}")
        for var, expected_b in required_bool.items():
            conclusions.append(f"Verified boolean constraint {var} is {expected_b}")
        if auth_verified_refs:
            conclusions.append(f"Authoritative evidence confirmed ({len(auth_verified_refs)})")
        elif state_verified_refs and not conclusions:
            conclusions.append(
                f"Caller-supplied state evidence checked ({len(state_verified_refs)})"
            )
        if not conclusions:
            conclusions.append(
                f"Checked {len(request.constraints)} constraints for '{request.intent}'"
            )

        verified_evidence = [f"sym_{ref}" for ref in unique_refs]
        # Calibrate confidence from proposition-relevant checks & provenance ONLY (invariant to irrelevant state keys / duplicates)
        base = 0.50
        if auth_verified_refs:
            base += 0.25
        elif state_verified_refs:
            base += 0.15
        if request.constraints:
            base += 0.15
        confidence = min(0.95, base) if (verified_evidence or request.constraints) else 0.50

        duration_ms = (time.perf_counter() - start_time) * 1000.0
        trace.append(
            f"Verified {len(request.constraints)} constraints, "
            f"{len(auth_verified_refs)} store evidence, {len(state_verified_refs)} state evidence"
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
