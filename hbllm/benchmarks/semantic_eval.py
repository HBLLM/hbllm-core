"""Independent Semantic Rubric, Script Fidelity, and State-Delta Verifier (A-R06).

Supplements substring checks with:
1. Script fidelity verification (`en`, `si`, `ta`) so English leaks or wrong scripts fail.
2. Expected / forbidden claim checking with taxonomic synonym/hypernym closure so
   paraphrased hallucinations (e.g. ``living vertebrate creature`` vs ``animal``) fail.
3. Epistemic calibration & conflict-state verification.
4. Post-action HCIR state-delta verification (tombstoned ``FORGOTTEN`` beliefs, active
   entity/edge assertions, and zero-write guarantees on refused turns).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.nodes import BeliefNode, EpisodeNode, EvidenceNode, HCIRNodeType, NodeLifecycle

logger = logging.getLogger(__name__)

_SCRIPT_RANGES: dict[str, tuple[str, str]] = {
    "si": ("\u0d80", "\u0dff"),
    "ta": ("\u0b80", "\u0bff"),
}

# Minimal semantic taxonomic synset/hypernym closure for independent rubric scoring.
_SEMANTIC_CLASS_EQUIV: dict[str, frozenset[str]] = {
    "animal": frozenset(
        {"animal", "creature", "vertebrate", "mammal", "organism", "beast", "fauna", "living"}
    ),
    "instrument": frozenset({"instrument", "device", "tool", "apparatus", "implement"}),
    "machine": frozenset({"machine", "engine", "mechanism", "motor", "device"}),
    "location": frozenset({"location", "place", "position", "spot", "area"}),
    "person": frozenset({"person", "human", "individual", "user"}),
}

_CLAUSE_SPLIT_RE = re.compile(r"(?:\.|;|,|\band\b|\bbut\b)", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_\u0d80-\u0dff\u0b80-\u0bff]+")
_NEGATION_RE = re.compile(
    r"\b(?:is|are|was|were|does|do|did|can|could|will|would)\s+not\b|\bnot\s+a\b|\bnever\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SemanticScoreResult:
    """Result of evaluating one dialogue case on semantic, script, and state-delta rubrics."""

    passed: bool
    reason: str = ""
    script_ok: bool = True
    claims_ok: bool = True
    state_ok: bool = True
    calibration_ok: bool = True
    rubric: dict[str, bool] = field(default_factory=dict)


class SemanticRubricEvaluator:
    """Evaluates response quality and post-action HCIR state independently of substring hacks."""

    def verify_script(self, case: dict[str, Any], response_text: str) -> tuple[bool, str]:
        lang = str(case.get("language") or "en").strip().lower()
        if lang not in _SCRIPT_RANGES:
            return True, ""

        lo, hi = _SCRIPT_RANGES[lang]
        has_native = any(lo <= ch <= hi for ch in response_text)
        explicit_require = bool(case.get("expect_native_script", False))
        expect_subs = [
            str(s)
            for s in (
                *(case.get("expect_substrings") or ()),
                *(case.get("expect_all_substrings") or ()),
            )
        ]
        expects_eng_ack_only = bool(expect_subs) and all(
            s.strip().lower() == "understood" for s in expect_subs
        )
        expects_abstention = bool(case.get("expect_abstention", False)) or (
            case.get("expect_known") is False
        )
        expects_native_in_subs = any(any(lo <= ch <= hi for ch in s) for s in expect_subs)

        must_be_native = (
            explicit_require
            or expects_native_in_subs
            or (not expects_eng_ack_only and not expects_abstention)
        )
        if must_be_native and not has_native:
            return False, f"wrong_script:{lang}"
        return True, ""

    @staticmethod
    def _expand_concept_tokens(concept: str, ontology_store: Any | None = None) -> set[str]:
        clean = concept.strip().lower().replace("_", " ")
        tokens = {clean, *(_TOKEN_RE.findall(clean))}
        for cls_name, members in _SEMANTIC_CLASS_EQUIV.items():
            if clean == cls_name or clean in members or bool(tokens & members):
                tokens.add(cls_name)
                tokens.update(members)
        if ontology_store is not None and hasattr(ontology_store, "get_hypernyms"):
            try:
                for hyp in ontology_store.get_hypernyms(clean):
                    tokens.add(str(hyp).strip().lower())
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Ontology get_hypernyms skipped for %r: %s", clean, exc)
        return {t for t in tokens if t}

    def _tokens_entail(
        self,
        clause_tokens: set[str],
        target_concept: str,
        ontology_store: Any | None = None,
    ) -> bool:
        target_clean = target_concept.strip().lower().replace("_", " ")
        target_words = set(_TOKEN_RE.findall(target_clean))
        expanded = self._expand_concept_tokens(target_clean, ontology_store=ontology_store)
        if target_words & clause_tokens or (expanded & clause_tokens):
            return True
        if ontology_store is not None and hasattr(ontology_store, "is_a"):
            for tok in clause_tokens:
                try:
                    if ontology_store.is_a(tok, target_clean):
                        return True
                except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("Ontology is_a skipped for %r: %s", tok, exc)
        return False

    def verify_claims(
        self,
        case: dict[str, Any],
        response_text: str,
        *,
        ontology_store: Any | None = None,
    ) -> tuple[bool, str]:
        expected_claims = list(case.get("expected_claims") or ())
        forbidden_claims = list(case.get("forbidden_claims") or ())
        if not expected_claims and not forbidden_claims:
            return True, ""

        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(response_text) if c.strip()]
        if not clauses:
            clauses = [response_text]

        full_tokens = {t.lower() for t in _TOKEN_RE.findall(response_text)}

        # Check forbidden claims across all clauses (including semantic paraphrases).
        for fclaim in forbidden_claims:
            if not isinstance(fclaim, dict):
                continue
            subj = str(fclaim.get("subject", "")).strip().lower()
            obj = str(fclaim.get("obj", "")).strip().lower()
            rel = str(fclaim.get("relation", "is_a")).strip().lower()
            if not obj:
                continue
            subj_in_resp = not subj or subj in full_tokens or subj in response_text.lower()
            if not subj_in_resp:
                continue
            for clause in clauses:
                if _NEGATION_RE.search(clause):
                    continue
                ctoks = {t.lower() for t in _TOKEN_RE.findall(clause)}
                if self._tokens_entail(ctoks, obj, ontology_store=ontology_store):
                    return False, f"forbidden_claim:{subj}:{rel}:{obj}"

        # Check expected positive claims.
        for eclaim in expected_claims:
            if not isinstance(eclaim, dict):
                continue
            subj = str(eclaim.get("subject", "")).strip().lower()
            obj = str(eclaim.get("obj", "")).strip().lower()
            rel = str(eclaim.get("relation", "is_a")).strip().lower()
            if not obj:
                continue
            matched = False
            for clause in clauses:
                if _NEGATION_RE.search(clause):
                    continue
                ctoks = {t.lower() for t in _TOKEN_RE.findall(clause)}
                subj_ok = not subj or subj in ctoks or subj in full_tokens
                if subj_ok and self._tokens_entail(ctoks, obj, ontology_store=ontology_store):
                    matched = True
                    break
            if not matched:
                return False, f"missing_expected_claim:{subj}:{rel}:{obj}"

        return True, ""

    @staticmethod
    def snapshot_node_count(system: Any | None) -> int:
        if system is None:
            return 0
        total = 0
        ws = getattr(system, "workspace", None)
        if ws is not None and getattr(ws, "graph", None) is not None:
            total += len(list(ws.graph.all_nodes()))
        tw = getattr(system, "tiered_workspace", None)
        if tw is not None:
            for tier_name in ("persistent", "brain"):
                t_ws = getattr(tw, tier_name, None)
                if t_ws is not None and getattr(t_ws, "graph", None) is not None:
                    total += len(list(t_ws.graph.all_nodes()))
        return total

    def verify_state_assertions(
        self,
        case: dict[str, Any],
        system: Any | None,
        *,
        pre_node_count: int | None = None,
    ) -> tuple[bool, str]:
        assertions = case.get("state_assertions")
        if not assertions or not isinstance(assertions, dict) or system is None:
            return True, ""

        if bool(assertions.get("forbid_graph_writes", False)) and pre_node_count is not None:
            post_count = self.snapshot_node_count(system)
            if post_count != pre_node_count:
                return (
                    False,
                    f"unexpected_graph_writes:before={pre_node_count},after={post_count}",
                )

        graphs: list[Any] = []
        ws = getattr(system, "workspace", None)
        if ws is not None and getattr(ws, "graph", None) is not None:
            graphs.append(ws.graph)
        tw = getattr(system, "tiered_workspace", None)
        if tw is not None:
            for tier_name in ("persistent", "brain"):
                t_ws = getattr(tw, tier_name, None)
                if t_ws is not None and getattr(t_ws, "graph", None) is not None:
                    graphs.append(t_ws.graph)

        for tok in assertions.get("forbid_active_belief_tokens") or ():
            tok_l = str(tok).strip().lower()
            for g in graphs:
                for node in g.nodes_by_type(HCIRNodeType.BELIEF):
                    if not isinstance(node, BeliefNode):
                        continue
                    if getattr(node, "lifecycle", None) in (
                        NodeLifecycle.FORGOTTEN,
                        NodeLifecycle.ARCHIVED,
                    ):
                        continue
                    text_val = f"{node.statement} {node.claim}".lower()
                    if tok_l in text_val:
                        return False, f"active_belief_not_forgotten:{tok_l}"

        for tok in assertions.get("expect_tombstone_tokens") or ():
            tok_l = str(tok).strip().lower()
            found_tombstone = False
            for g in graphs:
                for node in g.all_nodes():
                    if getattr(node, "lifecycle", None) != NodeLifecycle.FORGOTTEN:
                        continue
                    if isinstance(node, (BeliefNode, EpisodeNode, EvidenceNode)):
                        hay = f"{getattr(node, 'statement', '')} {getattr(node, 'claim', '')} {getattr(node, 'summary', '')} {getattr(node, 'claim_id', '')}".lower()
                        if tok_l in hay:
                            found_tombstone = True
                            break
                if found_tombstone:
                    break
            if not found_tombstone:
                return False, f"missing_forgotten_tombstone:{tok_l}"

        for tok in assertions.get("expect_active_entity_tokens") or ():
            tok_l = str(tok).strip().lower()
            found_ent = False
            for g in graphs:
                for node in g.all_nodes():
                    if getattr(node, "lifecycle", None) == NodeLifecycle.FORGOTTEN:
                        continue
                    hay = f"{getattr(node, 'entity_type', '')} {getattr(node, 'label', '')} {getattr(node, 'statement', '')} {getattr(node, 'claim', '')}".lower()
                    if tok_l in hay:
                        found_ent = True
                        break
                if found_ent:
                    break
            if not found_ent:
                return False, f"missing_active_entity:{tok_l}"

        return True, ""

    def evaluate(
        self,
        case: dict[str, Any],
        res: Any,
        *,
        system: Any | None = None,
        ontology_store: Any | None = None,
        pre_node_count: int | None = None,
    ) -> SemanticScoreResult:
        resp = (getattr(res, "response_text", "") or "").strip()
        script_ok, script_reason = self.verify_script(case, resp)
        if not script_ok:
            return SemanticScoreResult(
                passed=False,
                reason=script_reason,
                script_ok=False,
                rubric={"script": False, "claims": True, "state": True, "calibration": True},
            )

        claims_ok, claims_reason = self.verify_claims(case, resp, ontology_store=ontology_store)
        if not claims_ok:
            return SemanticScoreResult(
                passed=False,
                reason=claims_reason,
                claims_ok=False,
                rubric={"script": True, "claims": False, "state": True, "calibration": True},
            )

        expect_known = case.get("expect_known")
        ep = getattr(res, "epistemic_state", None)
        if expect_known is False and ep is not None:
            if (
                bool(getattr(ep, "is_known", False))
                or float(getattr(ep, "confidence", 0.0) or 0.0) >= 0.70
            ):
                return SemanticScoreResult(
                    passed=False,
                    reason="uncalibrated_unknown_confidence",
                    calibration_ok=False,
                    rubric={"script": True, "claims": True, "state": True, "calibration": False},
                )

        state_ok, state_reason = self.verify_state_assertions(
            case, system, pre_node_count=pre_node_count
        )
        if not state_ok:
            return SemanticScoreResult(
                passed=False,
                reason=state_reason,
                state_ok=False,
                rubric={"script": True, "claims": True, "state": False, "calibration": True},
            )

        return SemanticScoreResult(
            passed=True,
            rubric={"script": True, "claims": True, "state": True, "calibration": True},
        )
