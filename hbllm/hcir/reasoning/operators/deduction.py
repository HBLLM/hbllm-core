"""
Deduction Operator — formal logical deduction over HCIR.

Implements modus ponens, quantified variable unification, conjunctive
antecedents, defeasible exceptions, SI-unit quantitative comparisons,
negation-scope consistency, and proof-DAG verification over the frozen HCIR
graph view.

This operator reads beliefs, facts, and constraints from the frozen HCIR
view and derives new conclusions through sound inference without ever
mutating state directly.

Independence Level: L1 (no LLM execution)
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.fuzzy import FuzzyProfileId, get_fuzzy_profile
from hbllm.hcir.graph import (
    BeliefNode,
    FactNode,
    HCIRNodeType,
)
from hbllm.hcir.language.core.meaning_reasoning import normalize_measurement
from hbllm.hcir.reasoning.operators.base import (
    CanonicalConclusionIdentity,
    CognitiveContext,
    CognitiveResult,
    ConclusionKind,
    EpistemicTruthValue,
    ProblemType,
    ProvenanceChain,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
    TypedConclusion,
    sanitize_unit_float,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Structured Proposition & Rule Representations
# ═══════════════════════════════════════════════════════════════════════════

_VAR_RE = re.compile(r"\?[a-zA-Z_][a-zA-Z0-9_]*")
_SYNTAX_CONDITIONAL_RE = re.compile(
    r"(?:^\s*(?:if|when|whenever|all|every|no)\b|\bimplies\b|\bthen\b|→|⟹)",
    re.IGNORECASE,
)
_EXISTENTIAL_RE = re.compile(r"^\s*some\s+", re.IGNORECASE)
_CMP_RE = re.compile(
    r"^(.+?)\s*(>=|<=|>|<|==|=|\bis\b)\s*([-+]?\d+(?:\.\d+)?)\s*([a-zA-Z°/²³]+)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Proposition:
    """Normalized structured proposition preserving relation, polarity, and SI quantity."""

    subject: str
    predicate: str
    object_value: str
    polarity: bool
    raw: str
    quantifier: str = "ground"  # ground | universal | existential
    measurement_attr: str = ""
    measurement_op: str = ""
    measurement_dim: str = ""
    measurement_si: float = 0.0

    def canonical_signature(self) -> tuple[str, str, str, bool]:
        return (self.subject, self.predicate, self.object_value, self.polarity)

    def core_signature(self) -> tuple[str, str, str]:
        return (self.subject, self.predicate, self.object_value)

    def has_variables(self) -> bool:
        return bool(
            _VAR_RE.search(self.subject)
            or _VAR_RE.search(self.predicate)
            or _VAR_RE.search(self.object_value)
        )

    def negated_claim_text(self) -> str:
        if self.predicate in ("is", "are", "can", "has") and self.object_value:
            neg_rel = {
                "is": "is not",
                "are": "are not",
                "can": "cannot",
                "has": "has no",
            }[self.predicate]
            return f"{self.subject} {neg_rel} {self.object_value}".strip()
        if self.raw.startswith("not "):
            return self.raw[4:].strip()
        return f"not ({self.raw})"


def _normalize_category_token(text: str) -> str:
    clean = text.strip().lower().rstrip(".")
    if clean.startswith(("a ", "an ")):
        clean = clean.split(" ", 1)[1].strip()
    for suffix in (" objects", " object", " entities", " entity", " items", " item", " things"):
        if clean.endswith(suffix) and len(clean) > len(suffix):
            return clean[: -len(suffix)].strip()
    if clean.endswith("s") and len(clean) > 3 and not clean.endswith("ss"):
        return clean[:-1]
    return clean


def _parse_proposition(raw_claim: str) -> _Proposition:
    """Parse natural/structured claim into canonical proposition with explicit polarity & SI units."""
    text = re.sub(r"\s+", " ", (raw_claim or "").strip().lower()).rstrip(".")
    polarity = True
    quantifier = "ground"

    if _EXISTENTIAL_RE.match(text):
        quantifier = "existential"
        text = _EXISTENTIAL_RE.sub("", text, count=1).strip()

    if text.startswith("¬"):
        polarity = not polarity
        text = text[1:].strip()
    elif text.startswith("not (") and text.endswith(")"):
        polarity = not polarity
        text = text[5:-1].strip()
    elif text.startswith("not "):
        polarity = not polarity
        text = text[4:].strip()

    # Check quantitative SI measurement e.g. "box mass = 1500 g", "mass > 1 kg"
    cmp_m = _CMP_RE.match(text)
    if cmp_m:
        attr = cmp_m.group(1).strip()
        op = cmp_m.group(2).strip().lower()
        if op in ("is", "="):
            op = "=="
        val = float(cmp_m.group(3))
        unit = cmp_m.group(4).strip()
        norm = normalize_measurement(val, unit)
        if norm is not None:
            return _Proposition(
                subject=attr,
                predicate="quantity" if op == "==" else f"cmp:{op}",
                object_value=f"{norm.si_value:.6g} {norm.si_unit}",
                polarity=polarity,
                raw=text,
                quantifier=quantifier,
                measurement_attr=attr,
                measurement_op=op,
                measurement_dim=norm.dimension,
                measurement_si=norm.si_value,
            )

    # Check explicit negative relational verbs
    for neg_pat, pos_rel in (
        (" is not ", "is"),
        (" are not ", "are"),
        (" cannot ", "can"),
        (" can not ", "can"),
        (" does not have ", "has"),
        (" has no ", "has"),
    ):
        if neg_pat in text:
            subj, obj = text.split(neg_pat, 1)
            return _Proposition(
                subject=subj.strip(),
                predicate=pos_rel,
                object_value=obj.strip(),
                polarity=not polarity,
                raw=text,
                quantifier=quantifier,
            )

    for rel in (" is ", " are ", " can ", " has ", " causes "):
        if rel in text:
            subj, obj = text.split(rel, 1)
            return _Proposition(
                subject=subj.strip(),
                predicate=rel.strip(),
                object_value=obj.strip(),
                polarity=polarity,
                raw=text,
                quantifier=quantifier,
            )

    return _Proposition(
        subject=text,
        predicate="holds",
        object_value="true",
        polarity=polarity,
        raw=text,
        quantifier=quantifier,
    )


def _split_conjunction(clause: str) -> tuple[str, ...]:
    parts = [p.strip() for p in re.split(r"\s+(?:and|∧)\s+", clause.strip()) if p.strip()]
    return tuple(parts)


class _Rule:
    """A sound directional rule extracted from HCIR beliefs.

    Supports conjunctive antecedents, explicit exceptions, quantified variable
    unification, universal/negative categorical rules, and SI measurement thresholds.
    """

    __slots__ = (
        "antecedents",
        "consequent",
        "confidence",
        "semantic_degree",
        "source_id",
        "exceptions",
        "rule_kind",
        "universal_category",
        "universal_polarity",
        "parsed_antecedents",
        "parsed_consequent",
        "parsed_exceptions",
    )

    def __init__(
        self,
        antecedents: frozenset[str],
        consequent: str,
        confidence: float,
        source_id: str,
        semantic_degree: float = 1.0,
        *,
        exceptions: frozenset[str] = frozenset(),
        rule_kind: str = "conditional",
        universal_category: str = "",
        universal_polarity: bool = True,
    ) -> None:
        self.antecedents = antecedents
        self.consequent = consequent
        self.confidence = sanitize_unit_float(confidence, default=0.0, field_name="rule.confidence")
        self.semantic_degree = sanitize_unit_float(
            semantic_degree, default=1.0, field_name="rule.semantic_degree"
        )
        self.source_id = source_id
        self.exceptions = exceptions
        self.rule_kind = rule_kind
        self.universal_category = universal_category
        self.universal_polarity = universal_polarity
        self.parsed_antecedents: tuple[_Proposition, ...] = tuple(
            _parse_proposition(a) for a in sorted(antecedents)
        )
        self.parsed_consequent: _Proposition = _parse_proposition(consequent)
        self.parsed_exceptions: tuple[_Proposition, ...] = tuple(
            _parse_proposition(e) for e in sorted(exceptions)
        )

    def __repr__(self) -> str:
        ants = " ∧ ".join(sorted(self.antecedents))
        exc = f" UNLESS {' ∨ '.join(sorted(self.exceptions))}" if self.exceptions else ""
        return (
            f"({ants}{exc}) → {self.consequent} "
            f"[conf={self.confidence:.2f}, deg={self.semantic_degree:.2f}]"
        )


def _match_atom(
    pattern: _Proposition, fact: _Proposition, bindings: dict[str, str]
) -> dict[str, str] | None:
    """Unify a pattern proposition (with optional ?variables or SI measurements) against a fact."""
    if fact.quantifier == "existential":
        return None
    if pattern.polarity != fact.polarity:
        return None

    # Quantitative measurement threshold comparison
    if pattern.measurement_dim and fact.measurement_dim:
        if (
            pattern.measurement_dim != fact.measurement_dim
            or pattern.measurement_attr != fact.measurement_attr
        ):
            return None
        lhs, rhs = fact.measurement_si, pattern.measurement_si
        op = pattern.measurement_op
        if op == ">" and not (lhs > rhs):
            return None
        if op == ">=" and not (lhs >= rhs):
            return None
        if op == "<" and not (lhs < rhs):
            return None
        if op == "<=" and not (lhs <= rhs):
            return None
        if op == "==" and abs(lhs - rhs) > 1e-6:
            return None
        return dict(bindings)

    new_bindings = dict(bindings)

    def _unify_slot(p_slot: str, f_slot: str) -> bool:
        if _VAR_RE.fullmatch(p_slot):
            if p_slot in new_bindings:
                return new_bindings[p_slot] == f_slot
            new_bindings[p_slot] = f_slot
            return True
        # Substitute existing bindings inside compound terms
        resolved = p_slot
        for var_name, val in new_bindings.items():
            resolved = resolved.replace(var_name, val)
        if _VAR_RE.search(resolved):
            # Fallback token alignment for mixed variable expressions
            return False
        return resolved == f_slot

    if pattern.predicate == "holds" and fact.predicate == "holds":
        if _unify_slot(pattern.subject, fact.subject):
            return new_bindings
        return None

    if pattern.predicate != fact.predicate:
        return None
    if not _unify_slot(pattern.subject, fact.subject):
        return None
    if not _unify_slot(pattern.object_value, fact.object_value):
        return None
    return new_bindings


def _substitute_claim(template: _Proposition, bindings: dict[str, str], raw_fallback: str) -> str:
    if not bindings:
        return raw_fallback
    out = template.raw
    for var_name, val in bindings.items():
        out = out.replace(var_name, val)
    return out


def verify_proof_dag(
    proof_steps: list[dict[str, Any]],
    initial_fact_claims: set[str],
) -> tuple[bool, str]:
    """Independently verify proof DAG acyclicity, premise grounding, and exception consistency."""
    established = set(initial_fact_claims)
    seen_targets: set[str] = set()
    for idx, step in enumerate(proof_steps):
        target = str(step.get("conclusion", "")).strip()
        antecedents = [str(a).strip() for a in step.get("antecedents", ())]
        conf = step.get("confidence", 0.0)
        deg = step.get("semantic_degree", 1.0)
        if not target or not antecedents:
            return False, f"step_{idx}_missing_fields"
        if target in seen_targets:
            return False, f"step_{idx}_duplicate_cycle"
        if not isinstance(conf, (int, float)) or isinstance(conf, bool) or conf <= 0.0:
            return False, f"step_{idx}_invalid_confidence"
        if not isinstance(deg, (int, float)) or isinstance(deg, bool) or deg <= 0.0:
            return False, f"step_{idx}_invalid_degree"
        if any(a == target for a in antecedents):
            return False, f"step_{idx}_self_loop"
        for ant in antecedents:
            if ant not in established:
                return False, f"step_{idx}_ungrounded_antecedent:{ant}"
        for exc in step.get("active_exceptions", ()):
            if str(exc).strip() in established:
                return False, f"step_{idx}_blocked_by_exception:{exc}"
        established.add(target)
        seen_targets.add(target)
    return True, "verified"


# ═══════════════════════════════════════════════════════════════════════════
# Deduction Engine
# ═══════════════════════════════════════════════════════════════════════════


class DeductionOperator:
    """Formal deduction via forward-chaining over HCIR beliefs and facts.

    Extracts directional conditionals, quantified/universal rules, and SI
    measurement rules, runs bounded forward chaining with exception and
    contradiction checking, verifies the resulting proof DAG, and returns
    TypedConclusions + proposed TransactionOperations without mutating HCIR.
    """

    def __init__(
        self,
        *,
        enable_fuzzy: bool = False,
        profile_id: str | FuzzyProfileId = FuzzyProfileId.LUKASIEWICZ,
    ) -> None:
        self._enable_fuzzy = bool(enable_fuzzy)
        self._profile_id = FuzzyProfileId(profile_id)

    @property
    def operator_id(self) -> str:
        return "deduction"

    @property
    def operator_name(self) -> str:
        return "Formal Deduction Engine"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        """Score applicability for deduction."""
        type_scores: dict[ProblemType, float] = {
            ProblemType.EXPLANATION: 0.7,
            ProblemType.CLASSIFICATION: 0.6,
            ProblemType.CONSTRAINT: 0.8,
            ProblemType.CAUSAL: 0.5,
            ProblemType.GENERALIZATION: 0.3,
            ProblemType.PREDICTION: 0.4,
        }
        base = type_scores.get(problem.problem_type, 0.2)
        view = context.graph_view
        n_beliefs = len(view.nodes_by_type(HCIRNodeType.BELIEF))
        n_facts = len(view.nodes_by_type(HCIRNodeType.FACT))
        if n_beliefs + n_facts == 0:
            return 0.0
        premise_boost = min(0.3, (n_beliefs + n_facts) * 0.02)
        return min(1.0, base + premise_boost)

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        """Deduction is cheap — pure logic, no simulation."""
        view = context.graph_view
        n_nodes = view.node_count
        return ResourceCost(
            wall_clock_ms=max(1.0, n_nodes * 0.1),
            nodes_read=n_nodes,
            edges_read=view.edge_count,
        )

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        """Run forward-chaining deduction over HCIR beliefs and facts."""
        start = time.time()
        view = context.graph_view

        try:
            rules, known_facts, source_map, fact_degrees, fact_confs = self._extract_knowledge(
                view, enable_fuzzy=self._enable_fuzzy
            )
        except ValueError as exc:
            return CognitiveResult(
                status=ResultStatus.ERROR,
                operator_id=self.operator_id,
                confidence=0.0,
                metadata={"error": f"Invalid numeric certainty in view: {exc}"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        if not rules and not known_facts:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                metadata={"reason": "No rules or facts found in view"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        (
            new_conclusions,
            derivation_chains,
            proof_dag,
            conflicts,
            source_clusters,
        ) = self._forward_chain(
            rules,
            known_facts,
            source_map,
            max_iterations=max(1, context.budget.operator_depth),
            fact_degrees=fact_degrees,
            fact_confs=fact_confs,
            profile_id=self._profile_id,
        )

        # Independently verify proof DAG before claiming formal deduction success
        dag_ok, dag_err = verify_proof_dag(proof_dag, set(known_facts))
        if not dag_ok:
            return CognitiveResult(
                status=ResultStatus.ERROR,
                status_detail="proof_verification_failed",
                operator_id=self.operator_id,
                confidence=0.0,
                conflicts=conflicts,
                metadata={"error": f"Proof DAG verification failed: {dag_err}"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                    edges_read=view.edge_count,
                ),
            )

        if not new_conclusions and conflicts:
            return CognitiveResult(
                status=ResultStatus.PARTIAL,
                status_detail="conflicted",
                operator_id=self.operator_id,
                confidence=0.0,
                conclusions={
                    "derived_count": 0,
                    "derived_claims": [],
                    "derived_degrees": {},
                    "conflicts": conflicts,
                    "proof_dag": proof_dag,
                },
                typed_conclusions=[
                    TypedConclusion(
                        identity=CanonicalConclusionIdentity(
                            subject=c["subject"],
                            predicate=c["predicate"],
                            object_value=c["object_value"],
                            polarity=True,
                        ),
                        truth_value=EpistemicTruthValue.CONFLICTED,
                        kind=ConclusionKind.CONFLICT_RECORD,
                        confidence=0.0,
                        evidence_ids=tuple(c.get("evidence_ids", ())),
                        operator_id=self.operator_id,
                        alternatives=(
                            {
                                "claim": c.get("existing_claim", ""),
                                "polarity": not c["derived_polarity"],
                            },
                            {
                                "claim": c.get("derived_claim", ""),
                                "polarity": c["derived_polarity"],
                            },
                        ),
                    )
                    for c in conflicts
                ],
                conflicts=conflicts,
                metadata={"reason": "Derived conclusions conflicted with existing beliefs"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                    edges_read=view.edge_count,
                ),
            )

        if not new_conclusions:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                conclusions={"derived_count": 0},
                metadata={"reason": "No new conclusions derivable"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        proposed_ops: list[TransactionOperation] = []
        provenance_chains: list[ProvenanceChain] = []
        evidence_refs: list[str] = []
        typed_conclusions: list[TypedConclusion] = []

        for conclusion in sorted(new_conclusions.keys()):
            conf, deg, chain = new_conclusions[conclusion]
            parsed = _parse_proposition(conclusion)
            new_belief = BeliefNode(
                claim=conclusion,
                belief_type="factual",
                evidence_sources=list(chain),
                properties={
                    "semantic_degree": round(float(deg), 4),
                    "profile_id": self._profile_id.value,
                    "proof_steps": derivation_chains.get(conclusion, []),
                    "alternative_derivations": source_clusters.get(conclusion, []),
                },
                provenance=Provenance(
                    created_by=self.operator_id,
                    source_type="inferred",
                    reason=f"Deduced via forward chaining: {' -> '.join(chain)}",
                ),
            )
            new_belief.uncertainty.confidence = conf

            tx_op = TransactionOperation(
                op=TransactionOp.ADD_NODE,
                node_data=new_belief.model_dump(),
            )
            proposed_ops.append(tx_op)

            typed_conclusions.append(
                TypedConclusion(
                    identity=CanonicalConclusionIdentity(
                        subject=parsed.subject,
                        predicate=parsed.predicate,
                        object_value=parsed.object_value,
                        polarity=parsed.polarity,
                        quantification=parsed.quantifier,
                        modality="deductive",
                        authority="inferred",
                    ),
                    truth_value=(
                        EpistemicTruthValue.TRUE if parsed.polarity else EpistemicTruthValue.FALSE
                    ),
                    kind=ConclusionKind.INFERENCE,
                    confidence=conf,
                    evidence_ids=tuple(chain),
                    observation_source_ids=tuple(chain),
                    derivation_ids=tuple(derivation_chains.get(conclusion, ())),
                    operator_id=self.operator_id,
                    proposed_transitions=(tx_op,),
                )
            )

            provenance_chains.append(
                ProvenanceChain(
                    conclusion=conclusion,
                    evidence_node_ids=list(chain),
                    operator_id=self.operator_id,
                    reasoning_steps=derivation_chains.get(conclusion, []),
                    confidence=conf,
                )
            )
            evidence_refs.extend(chain)

        for c in conflicts:
            typed_conclusions.append(
                TypedConclusion(
                    identity=CanonicalConclusionIdentity(
                        subject=c["subject"],
                        predicate=c["predicate"],
                        object_value=c["object_value"],
                        polarity=True,
                    ),
                    truth_value=EpistemicTruthValue.CONFLICTED,
                    kind=ConclusionKind.CONFLICT_RECORD,
                    confidence=0.0,
                    evidence_ids=tuple(c.get("evidence_ids", ())),
                    operator_id=self.operator_id,
                )
            )

        evidence_refs = list(dict.fromkeys(evidence_refs))
        elapsed_ms = (time.time() - start) * 1000
        derived_claims = sorted(new_conclusions.keys())

        return CognitiveResult(
            status=ResultStatus.SUCCESS,
            status_detail="conflicted" if conflicts else "complete",
            conclusions={
                "derived_count": len(new_conclusions),
                "derived_claims": derived_claims,
                "derived_degrees": {k: round(new_conclusions[k][1], 4) for k in derived_claims},
                "proof_dag": proof_dag,
                "conflicts": conflicts,
            },
            typed_conclusions=typed_conclusions,
            conflicts=conflicts,
            confidence=min(
                (conf for conf, _, _ in new_conclusions.values()),
                default=0.5,
            ),
            evidence_refs=evidence_refs,
            assumptions=["Closed-world exception check on visible beliefs"],
            proposed_transitions=proposed_ops,
            provenance_chains=provenance_chains,
            operator_id=self.operator_id,
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                nodes_read=view.node_count,
                edges_read=view.edge_count,
            ),
        )

    # ── Internal Methods ─────────────────────────────────────────────

    @staticmethod
    def _extract_knowledge(
        view: Any,
        *,
        enable_fuzzy: bool = False,
    ) -> tuple[list[_Rule], set[str], dict[str, str], dict[str, float], dict[str, float]]:
        """Extract typed rules and facts from the frozen view in deterministic sorted order."""
        rules: list[_Rule] = []
        known_facts: set[str] = set()
        source_map: dict[str, str] = {}
        fact_degrees: dict[str, float] = {}
        fact_confs: dict[str, float] = {}

        beliefs = sorted(
            (n for n in view.nodes_by_type(HCIRNodeType.BELIEF) if isinstance(n, BeliefNode)),
            key=lambda n: n.id,
        )
        for node in beliefs:
            claim = re.sub(r"\s+", " ", node.claim.strip().lower())
            if not claim:
                continue
            props = node.properties if isinstance(node.properties, dict) else {}
            raw_sem = props.get("semantic_degree", 1.0)
            has_sem_deg = raw_sem is not None and "semantic_degree" in props
            sem_deg = sanitize_unit_float(raw_sem, default=1.0, field_name="semantic_degree")
            conf = sanitize_unit_float(
                node.uncertainty.confidence, default=0.0, field_name="belief.confidence"
            )
            if conf <= 0.0 or sem_deg <= 0.0:
                continue

            if _EXISTENTIAL_RE.match(claim):
                # Keep existential statements distinct; never promote "some X are Y" to universal rules
                known_facts.add(claim)
                fact_degrees[claim] = sem_deg
                fact_confs[claim] = conf
                source_map[claim] = node.id
                continue

            is_rule_syntax = bool(_SYNTAX_CONDITIONAL_RE.search(claim))
            parsed_rule = (
                DeductionOperator._parse_rule(claim, node, semantic_degree=sem_deg, confidence=conf)
                if is_rule_syntax
                else None
            )
            if parsed_rule is not None:
                rules.append(parsed_rule)
                continue
            if is_rule_syntax:
                # Malformed conditional syntax (e.g., dangling "if ...") must not become an unconditional fact
                continue

            if ((enable_fuzzy or has_sem_deg) and sem_deg > 0.0 and conf >= 0.3) or conf >= 0.6:
                if claim not in fact_confs or conf > fact_confs[claim]:
                    known_facts.add(claim)
                    fact_degrees[claim] = sem_deg
                    fact_confs[claim] = conf
                    source_map[claim] = node.id

        facts = sorted(
            (n for n in view.nodes_by_type(HCIRNodeType.FACT) if isinstance(n, FactNode)),
            key=lambda n: n.id,
        )
        for node in facts:
            claim = re.sub(r"\s+", " ", node.claim.strip().lower())
            if not claim:
                continue
            props = node.properties if isinstance(node.properties, dict) else {}
            sem_deg = sanitize_unit_float(
                props.get("semantic_degree", 1.0), default=1.0, field_name="semantic_degree"
            )
            raw_conf = getattr(node, "confidence", None)
            if raw_conf is None:
                raw_conf = getattr(getattr(node, "uncertainty", None), "confidence", 1.0)
            conf = sanitize_unit_float(raw_conf, default=1.0, field_name="fact.confidence")
            if conf <= 0.0 or sem_deg <= 0.0:
                continue
            if claim not in fact_confs or conf > fact_confs[claim]:
                known_facts.add(claim)
                fact_degrees[claim] = sem_deg
                fact_confs[claim] = conf
                source_map[claim] = node.id

        return rules, known_facts, source_map, fact_degrees, fact_confs

    @staticmethod
    def _parse_rule(
        claim: str,
        node: BeliefNode,
        *,
        semantic_degree: float = 1.0,
        confidence: float | None = None,
    ) -> _Rule | None:
        """Attempt to parse a conditional, quantified, or categorical statement into a _Rule."""
        eff_conf = sanitize_unit_float(
            node.uncertainty.confidence if confidence is None else confidence,
            default=0.0,
            field_name="rule.confidence",
        )
        if eff_conf <= 0.0:
            return None

        clean = re.sub(r"\s+", " ", claim.strip().lower()).rstrip(".")

        # Check explicit conditionals: if/when/whenever ... [unless ...] then ... [unless ...]
        cond_m = re.match(r"^(?:if|when|whenever)\s+(.+?)\s+then\s+(.+)$", clean)
        if cond_m:
            ant_raw, cons_raw = cond_m.group(1).strip(), cond_m.group(2).strip()
            exceptions: set[str] = set()
            if " unless " in ant_raw:
                ant_raw, exc_raw = ant_raw.split(" unless ", 1)
                exceptions.update(_split_conjunction(exc_raw))
            if " unless " in cons_raw:
                cons_raw, exc_raw = cons_raw.split(" unless ", 1)
                exceptions.update(_split_conjunction(exc_raw))
            ants = _split_conjunction(ant_raw)
            if ants and cons_raw.strip():
                return _Rule(
                    antecedents=frozenset(ants),
                    consequent=cons_raw.strip(),
                    confidence=eff_conf,
                    source_id=node.id,
                    semantic_degree=semantic_degree,
                    exceptions=frozenset(exceptions),
                )

        # Universal categorical rules: "all X are Y" / "every X is Y"
        univ_m = re.match(r"^(?:all|every)\s+(.+?)\s+(?:are|is)\s+(.+)$", clean)
        if univ_m:
            subj_cat = univ_m.group(1).strip()
            pred_target = univ_m.group(2).strip()
            if subj_cat and pred_target:
                return _Rule(
                    antecedents=frozenset({subj_cat}),
                    consequent=pred_target,
                    confidence=eff_conf,
                    source_id=node.id,
                    semantic_degree=semantic_degree,
                    rule_kind="universal",
                    universal_category=_normalize_category_token(subj_cat),
                    universal_polarity=True,
                )

        # Negative universal rules: "no X are Y" / "no X is Y"
        no_m = re.match(r"^no\s+(.+?)\s+(?:are|is)\s+(.+)$", clean)
        if no_m:
            subj_cat = no_m.group(1).strip()
            pred_target = no_m.group(2).strip()
            if subj_cat and pred_target:
                return _Rule(
                    antecedents=frozenset({subj_cat}),
                    consequent=f"not {pred_target}",
                    confidence=eff_conf,
                    source_id=node.id,
                    semantic_degree=semantic_degree,
                    rule_kind="universal",
                    universal_category=_normalize_category_token(subj_cat),
                    universal_polarity=False,
                )

        # Direct implication operators
        for sep in (" implies ", " → ", " ⟹ "):
            if sep in clean:
                parts = clean.split(sep, 1)
                if len(parts) == 2 and parts[0].strip() and parts[1].strip():
                    ants = _split_conjunction(parts[0])
                    if ants:
                        return _Rule(
                            antecedents=frozenset(ants),
                            consequent=parts[1].strip(),
                            confidence=eff_conf,
                            source_id=node.id,
                            semantic_degree=semantic_degree,
                        )

        return None

    @staticmethod
    def _build_polarity_index(
        parsed_facts: dict[str, _Proposition],
    ) -> dict[tuple[str, str, str], set[tuple[bool, str]]]:
        idx: dict[tuple[str, str, str], set[tuple[bool, str]]] = {}
        for claim, prop in parsed_facts.items():
            if prop.quantifier == "existential":
                continue
            idx.setdefault(prop.core_signature(), set()).add((prop.polarity, claim))
        return idx

    @staticmethod
    def _find_unifications(
        patterns: tuple[_Proposition, ...],
        fact_items: list[tuple[str, _Proposition]],
        bindings: dict[str, str],
        idx: int = 0,
        matched: list[str] | None = None,
    ) -> list[tuple[list[str], dict[str, str]]]:
        if matched is None:
            matched = []
        if idx >= len(patterns):
            return [(list(matched), dict(bindings))]
        pat = patterns[idx]
        results: list[tuple[list[str], dict[str, str]]] = []
        for fact_claim, fact_prop in fact_items:
            next_b = _match_atom(pat, fact_prop, bindings)
            if next_b is not None:
                results.extend(
                    DeductionOperator._find_unifications(
                        patterns,
                        fact_items,
                        next_b,
                        idx + 1,
                        [*matched, fact_claim],
                    )
                )
        return results

    @staticmethod
    def _forward_chain(
        rules: list[_Rule],
        known_facts: set[str],
        source_map: dict[str, str],
        max_iterations: int = 20,
        *,
        fact_degrees: dict[str, float] | None = None,
        fact_confs: dict[str, float] | None = None,
        profile_id: str | FuzzyProfileId = FuzzyProfileId.LUKASIEWICZ,
    ) -> tuple[
        dict[str, tuple[float, float, list[str]]],
        dict[str, list[str]],
        list[dict[str, Any]],
        list[dict[str, Any]],
        dict[str, list[list[str]]],
    ]:
        """Forward chaining with variable unification, exceptions, SI measurements, and conflict checks."""
        prof = get_fuzzy_profile(profile_id)
        f_degs = dict(fact_degrees or {})
        f_confs = dict(fact_confs or {})
        working_set = set(known_facts)
        parsed_facts: dict[str, _Proposition] = {
            c: _parse_proposition(c) for c in sorted(working_set)
        }
        polarity_idx = DeductionOperator._build_polarity_index(parsed_facts)

        new_conclusions: dict[str, tuple[float, float, list[str]]] = {}
        derivation_chains: dict[str, list[str]] = {}
        proof_dag: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        conflict_keys: set[tuple[str, str, str, str]] = set()
        source_clusters: dict[str, list[list[str]]] = {}
        max_derivations = max(64, len(rules) * 16)

        sorted_rules = sorted(
            rules, key=lambda r: (r.source_id, r.consequent, tuple(sorted(r.antecedents)))
        )

        # Check pre-existing direct contradictions among initial facts
        for core_sig, pol_entries in sorted(polarity_idx.items()):
            pols = {p for p, _ in pol_entries}
            if len(pols) > 1:
                claims = sorted(c for _, c in pol_entries)
                conflicts.append(
                    {
                        "type": "direct_contradiction",
                        "subject": core_sig[0],
                        "predicate": core_sig[1],
                        "object_value": core_sig[2],
                        "existing_claim": claims[0],
                        "derived_claim": claims[1],
                        "derived_polarity": True,
                        "evidence_ids": [source_map.get(c, c) for c in claims],
                    }
                )

        # Sound Barbara syllogism over explicit universal rules ("all A are B" + "all B are C")
        # Strictly forbids combining universal rules with existential ("some") premises.
        universal_rules = [
            r for r in sorted_rules if r.rule_kind == "universal" and r.universal_polarity
        ]
        seen_univ_pairs: set[tuple[str, str]] = {
            (r.universal_category, _normalize_category_token(r.consequent)) for r in universal_rules
        }
        extended_rules = list(sorted_rules)
        # Direct universal rule opposition ("all X are Y" vs "no X are Y")
        neg_universal_rules = [
            r for r in sorted_rules if r.rule_kind == "universal" and not r.universal_polarity
        ]
        for rp in universal_rules:
            rp_target = _normalize_category_token(rp.consequent)
            for rn in neg_universal_rules:
                rn_raw = (
                    rn.consequent[4:].strip() if rn.consequent.startswith("not ") else rn.consequent
                )
                rn_target = _normalize_category_token(rn_raw)
                if rp.universal_category == rn.universal_category and rp_target == rn_target:
                    ckey = (rp.universal_category, "universal_is", rp_target, rp.consequent)
                    if ckey not in conflict_keys:
                        conflict_keys.add(ckey)
                        conflicts.append(
                            {
                                "type": "universal_contradiction",
                                "subject": rp.universal_category,
                                "predicate": "is",
                                "object_value": rp_target,
                                "existing_claim": f"all {rp.universal_category} are {rp_target}",
                                "derived_claim": f"no {rn.universal_category} are {rn_target}",
                                "derived_polarity": False,
                                "evidence_ids": [rp.source_id, rn.source_id],
                            }
                        )

        # Bounded transitive closure over positive universal rules
        for _ in range(max(1, max_iterations)):
            added_univ = False
            cur_univ = [
                r for r in extended_rules if r.rule_kind == "universal" and r.universal_polarity
            ]
            for r1 in cur_univ:
                mid = _normalize_category_token(r1.consequent)
                for r2 in universal_rules:
                    if r1.source_id == r2.source_id:
                        continue
                    if r2.universal_category == mid:
                        target_norm = _normalize_category_token(r2.consequent)
                        pair = (r1.universal_category, target_norm)
                        if pair not in seen_univ_pairs and r1.universal_category != target_norm:
                            seen_univ_pairs.add(pair)
                            added_univ = True
                            extended_rules.append(
                                _Rule(
                                    antecedents=r1.antecedents,
                                    consequent=r2.consequent,
                                    confidence=min(r1.confidence, r2.confidence),
                                    source_id=f"{r1.source_id}+{r2.source_id}",
                                    semantic_degree=prof.t_norm(
                                        r1.semantic_degree, r2.semantic_degree
                                    ),
                                    rule_kind="universal",
                                    universal_category=r1.universal_category,
                                    universal_polarity=True,
                                )
                            )
            if not added_univ:
                break

        for iteration in range(max_iterations):
            if len(new_conclusions) >= max_derivations:
                break
            newly_derived: list[str] = []
            fact_items = sorted(parsed_facts.items(), key=lambda kv: kv[0])

            for rule in extended_rules:
                if len(new_conclusions) >= max_derivations:
                    break
                candidate_bindings: list[tuple[list[str], str, dict[str, str]]] = []

                if rule.rule_kind == "universal":
                    # Apply universal rule "all/no <cat> are <target>" ONLY to non-existential ground subjects
                    for fact_claim, fact_prop in fact_items:
                        if fact_prop.quantifier == "existential" or not fact_prop.polarity:
                            continue
                        obj_norm = _normalize_category_token(fact_prop.object_value)
                        subj_cat = rule.universal_category
                        if fact_prop.predicate in ("is", "are") and (
                            obj_norm == subj_cat
                            or fact_prop.object_value == subj_cat
                            or obj_norm.startswith(subj_cat + " ")
                        ):
                            target_txt = (
                                rule.consequent[4:].strip()
                                if rule.consequent.startswith("not ")
                                else rule.consequent
                            )
                            derived_txt = (
                                f"{fact_prop.subject} is {target_txt}"
                                if rule.universal_polarity
                                else f"{fact_prop.subject} is not {target_txt}"
                            )
                            candidate_bindings.append(([fact_claim], derived_txt, {}))
                else:
                    unifs = DeductionOperator._find_unifications(
                        rule.parsed_antecedents, fact_items, {}
                    )
                    for matched_ants, binds in unifs:
                        # Check exceptions with current variable bindings
                        blocked = False
                        for exc_pat in rule.parsed_exceptions:
                            if DeductionOperator._find_unifications((exc_pat,), fact_items, binds):
                                blocked = True
                                break
                        if blocked:
                            continue
                        derived_txt = _substitute_claim(
                            rule.parsed_consequent, binds, rule.consequent
                        )
                        candidate_bindings.append((matched_ants, derived_txt, binds))

                for matched_ants, derived_txt, _binds in candidate_bindings:
                    derived_prop = _parse_proposition(derived_txt)
                    ant_deg = prof.t_norm_many(f_degs.get(a, 1.0) for a in matched_ants)
                    cons_deg = prof.t_norm(rule.semantic_degree, ant_deg)
                    if cons_deg <= 0.0:
                        continue
                    cons_conf = min([rule.confidence, *(f_confs.get(a, 1.0) for a in matched_ants)])
                    if cons_conf <= 0.0:
                        continue

                    sources = [rule.source_id]
                    for ant in matched_ants:
                        if ant in source_map:
                            sources.append(source_map[ant])
                    sources = list(dict.fromkeys(sources))

                    # Contradiction detection against opposite polarity
                    existing_pols = polarity_idx.get(derived_prop.core_signature(), set())
                    opposite_entries = [
                        (p, c) for (p, c) in existing_pols if p != derived_prop.polarity
                    ]
                    if opposite_entries:
                        opp_claim = opposite_entries[0][1]
                        ckey = (*derived_prop.core_signature(), derived_txt)
                        if ckey not in conflict_keys:
                            conflict_keys.add(ckey)
                            conflicts.append(
                                {
                                    "type": "derived_contradiction",
                                    "subject": derived_prop.subject,
                                    "predicate": derived_prop.predicate,
                                    "object_value": derived_prop.object_value,
                                    "existing_claim": opp_claim,
                                    "derived_claim": derived_txt,
                                    "derived_polarity": derived_prop.polarity,
                                    "evidence_ids": [
                                        *sources,
                                        *(
                                            [source_map[opp_claim]]
                                            if opp_claim in source_map
                                            else []
                                        ),
                                    ],
                                }
                            )
                        continue

                    # Preserve multi-source provenance even if claim already derived
                    if derived_txt in working_set:
                        if derived_txt in new_conclusions:
                            clusters = source_clusters.setdefault(derived_txt, [])
                            if sources not in clusters:
                                clusters.append(sources)
                            prev_conf, prev_deg, prev_sources = new_conclusions[derived_txt]
                            merged_sources = list(dict.fromkeys([*prev_sources, *sources]))
                            new_conclusions[derived_txt] = (
                                max(prev_conf, cons_conf),
                                max(prev_deg, cons_deg),
                                merged_sources,
                            )
                            derivation_chains[derived_txt].append(f"iteration {iteration}: {rule}")
                        continue

                    working_set.add(derived_txt)
                    newly_derived.append(derived_txt)
                    parsed_facts[derived_txt] = derived_prop
                    polarity_idx.setdefault(derived_prop.core_signature(), set()).add(
                        (derived_prop.polarity, derived_txt)
                    )
                    f_degs[derived_txt] = cons_deg
                    f_confs[derived_txt] = cons_conf

                    new_conclusions[derived_txt] = (cons_conf, cons_deg, sources)
                    source_clusters[derived_txt] = [sources]
                    derivation_chains[derived_txt] = [f"iteration {iteration}: {rule}"]
                    proof_dag.append(
                        {
                            "step": len(proof_dag),
                            "iteration": iteration,
                            "rule_id": rule.source_id,
                            "antecedents": list(matched_ants),
                            "conclusion": derived_txt,
                            "confidence": cons_conf,
                            "semantic_degree": cons_deg,
                            "sources": list(sources),
                            "active_exceptions": [],
                        }
                    )

            if not newly_derived:
                break

            for fact in newly_derived:
                if fact not in source_map:
                    source_map[fact] = f"derived:iter_{iteration}"

        return new_conclusions, derivation_chains, proof_dag, conflicts, source_clusters
