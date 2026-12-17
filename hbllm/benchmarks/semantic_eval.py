"""Independent Semantic Rubric, Script Fidelity, and Canonical State-Digest Verifier (A-R06 / A-G04).

Evaluates surface outputs independently of substring matching and verifies HCIR state deltas
against canonical graph digests rather than node counts alone:
1. Script fidelity verification (`en`, `si`, `ta`).
2. Syntactic typed claim extraction `(subject, relation, object, polarity)` verifying
   relation family, argument direction, negation scope, and one-way hypernym entailment.
3. Epistemic calibration & conflict-state verification.
4. Canonical node+edge+lifecycle state digest comparison (`capture_state_snapshot`) that
   catches same-count upserts, edge-only mutations, delete+add swaps, and missing instrumentation.
"""

from __future__ import annotations

import hashlib
import json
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

# One-way taxonomic child -> direct hypernym parents (never symmetric!).
_DIRECTED_HYPERNYMS: dict[str, tuple[str, ...]] = {
    "creature": ("animal", "organism"),
    "vertebrate": ("animal",),
    "mammal": ("vertebrate", "animal"),
    "dog": ("mammal",),
    "cat": ("mammal",),
    "whale": ("mammal",),
    "prism": ("instrument", "device"),
    "compass": ("instrument", "device"),
    "telescope": ("instrument", "device"),
    "turbine": ("machine", "engine"),
    "engine": ("machine",),
    "copper": ("metal",),
    "iron": ("metal",),
    "vanadium": ("metal",),
    "osmium": ("metal",),
    "rhodium": ("metal",),
    "cobalt": ("metal",),
    "silicon": ("metalloid",),
    "living": ("organism", "animal"),
}

_STRICT_SYNONYMS: dict[str, frozenset[str]] = {
    "animal": frozenset({"animal", "fauna"}),
    "instrument": frozenset({"instrument", "apparatus"}),
    "machine": frozenset({"machine", "mechanism"}),
    "location": frozenset({"location", "place", "position"}),
    "person": frozenset({"person", "human", "individual"}),
}

_CLAUSE_SPLIT_RE = re.compile(r"(?:\.|;|!|\?)")
_COORD_SPLIT_RE = re.compile(r"\b(?:and|but)\b", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-zA-Z0-9_\u0d80-\u0dff\u0b80-\u0bff]+")
_NEGATION_RE = re.compile(
    r"\b(?:is|are|was|were|does|do|did|can|could|will|would)\s+not\b|\bnot\s+a\b|\bnever\b",
    re.IGNORECASE,
)

# Syntactic relation patterns preserving argument order: (relation_family, regex)
# Group 1 = left (subject) span, Group 2 = right (object) span
_RELATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "is_a",
        re.compile(
            r"^\s*(.+?)\s+(?:is|are|was|were)(?:\s+not)?\s+(?:(?:an|a|the)\s+)?"
            r"(?:(?:type|kind|form|sort|class)\s+of\s+)?(.+?)\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "causes",
        re.compile(
            r"^\s*(.+?)\s+(?:does\s+not\s+|do\s+not\s+)?(?:causes?|triggers?|leads?\s+to|produces?|results?\s+in|drives?)\s+(.+?)\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "requires",
        re.compile(
            r"^\s*(.+?)\s+(?:does\s+not\s+|do\s+not\s+)?(?:requires?|needs?|depends?\s+on|relies?\s+on)\s+(.+?)\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "located_on",
        re.compile(
            r"^\s*(.+?)\s+(?:is|are)(?:\s+not)?\s+(?:on|upon|atop|in|inside|under|below|above|near|beside)\s+(.+?)\s*$",
            re.IGNORECASE,
        ),
    ),
)

_GENERIC_VERBS_RE = re.compile(
    r"^\s*(.+?)\s+([a-zA-Z]+(?:s|es|ed)?)\s+(?:the\s+|a\s+|an\s+)?(.+?)\s*$",
    re.IGNORECASE,
)
_COPULA_VERBS = frozenset({"is", "are", "was", "were", "be", "am"})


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


@dataclass(frozen=True)
class StateSnapshot:
    """Canonical node+edge digest across active HCIR workspaces for zero-write checks."""

    node_count: int
    edge_count: int
    digest: str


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
    def _normalize_relation(rel: str) -> str:
        low = rel.strip().lower()
        if low in ("is_a", "type_of", "kind_of", "has_property", "is"):
            return "is_a"
        if low in ("causes", "enables", "triggers", "produces"):
            return "causes"
        if low in ("requires", "needs", "depends_on"):
            return "requires"
        if low.startswith("located_") or low in ("on", "in", "under", "above", "near"):
            return "located_on"
        return low

    @staticmethod
    def _is_a_entails(
        child_term: str,
        parent_term: str,
        ontology_store: Any | None = None,
    ) -> bool:
        """One-way taxonomic entailment: True iff child_term == parent_term or child_term ->* parent_term."""
        c = child_term.strip().lower().replace("_", " ")
        p = parent_term.strip().lower().replace("_", " ")
        if not c or not p:
            return False
        if c == p:
            return True
        if c in _STRICT_SYNONYMS.get(p, ()):
            return True

        visited: set[str] = {c}
        queue: list[str] = [c]
        while queue:
            cur = queue.pop(0)
            for parent in _DIRECTED_HYPERNYMS.get(cur, ()):
                if parent == p or parent in _STRICT_SYNONYMS.get(p, ()):
                    return True
                if parent not in visited:
                    visited.add(parent)
                    queue.append(parent)
            if ontology_store is not None and hasattr(ontology_store, "get_hypernyms"):
                try:
                    for hyp in ontology_store.get_hypernyms(cur):
                        hyp_l = str(hyp).strip().lower().replace("_", " ")
                        if hyp_l == p or hyp_l in _STRICT_SYNONYMS.get(p, ()):
                            return True
                        if hyp_l not in visited:
                            visited.add(hyp_l)
                            queue.append(hyp_l)
                except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                    logger.debug("Ontology get_hypernyms skipped for %r: %s", cur, exc)
        if ontology_store is not None and hasattr(ontology_store, "is_a"):
            try:
                if ontology_store.is_a(c, p):
                    return True
            except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
                logger.debug("Ontology is_a skipped for %r -> %r: %s", c, p, exc)
        return False

    @classmethod
    def _extract_clause_triples(cls, text: str) -> list[tuple[str, str, str, bool]]:
        """Extract directional ``(left_span, relation_family, right_span, polarity)`` triples."""
        triples: list[tuple[str, str, str, bool]] = []
        for raw_sent in _CLAUSE_SPLIT_RE.split(text):
            sent = raw_sent.strip()
            if not sent:
                continue
            parts = [p.strip() for p in _COORD_SPLIT_RE.split(sent) if p.strip()]
            inherited_subj = ""
            inherited_verb = ""
            for idx, part in enumerate(parts):
                neg = bool(_NEGATION_RE.search(part))
                matched_pattern = False
                for rel_family, pat in _RELATION_PATTERNS:
                    m = pat.match(part)
                    if not m:
                        continue
                    left, right = m.group(1).strip(), m.group(2).strip()
                    triples.append((left, rel_family, right, not neg))
                    if idx == 0:
                        inherited_subj = left
                        inherited_verb = rel_family
                    matched_pattern = True
                    break
                if matched_pattern:
                    continue
                # Elliptical coordinated predicate sharing prior subject + copula (e.g. "... and a living vertebrate creature")
                if idx > 0 and inherited_subj and inherited_verb == "is_a":
                    cleaned_np = re.sub(r"^(?:an|a|the)\s+", "", part, flags=re.IGNORECASE).strip()
                    starts_with_article = bool(
                        re.match(r"^(?:an|a|the)\s+", part, flags=re.IGNORECASE)
                    )
                    m_gv = _GENERIC_VERBS_RE.match(part)
                    has_own_verb = bool(
                        not starts_with_article
                        and m_gv
                        and m_gv.group(2).lower() not in _COPULA_VERBS
                        and " " not in m_gv.group(1)
                    )
                    if cleaned_np and not has_own_verb:
                        triples.append((inherited_subj, "is_a", cleaned_np, not neg))
                        continue
                m_gv = _GENERIC_VERBS_RE.match(part)
                if m_gv:
                    v_tok = m_gv.group(2).lower()
                    if v_tok not in _COPULA_VERBS:
                        triples.append(
                            (m_gv.group(1).strip(), f"verb:{v_tok}", m_gv.group(3).strip(), not neg)
                        )
        return triples

    def _side_matches_object(
        self,
        right_span: str,
        rel_family: str,
        expected_obj: str,
        ontology_store: Any | None = None,
    ) -> bool:
        right_tokens = [t.lower() for t in _TOKEN_RE.findall(right_span)]
        exp_clean = expected_obj.strip().lower().replace("_", " ")
        exp_tokens = {t.lower() for t in _TOKEN_RE.findall(exp_clean)}
        if not exp_tokens:
            return False
        if exp_clean in right_span.lower() or exp_tokens.issubset(set(right_tokens)):
            return True
        if rel_family == "is_a":
            # Check head noun (last token) and content noun tokens against one-way hypernyms -> expected_obj
            for tok in reversed(right_tokens):
                if self._is_a_entails(tok, exp_clean, ontology_store=ontology_store):
                    return True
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

        triples = self._extract_clause_triples(response_text)

        # Reject forbidden directional claims (negative polarity responses asserting NOT F are allowed).
        for fclaim in forbidden_claims:
            if not isinstance(fclaim, dict):
                continue
            subj = str(fclaim.get("subject", "")).strip().lower()
            obj = str(fclaim.get("obj", "")).strip().lower()
            rel = self._normalize_relation(str(fclaim.get("relation", "is_a")))
            if not obj:
                continue
            for left, t_rel, right, pol in triples:
                if not pol:
                    continue
                if rel != "any" and t_rel != rel:
                    continue
                left_toks = {t.lower() for t in _TOKEN_RE.findall(left)}
                subj_ok = not subj or subj in left_toks or subj in left.lower()
                if subj_ok and self._side_matches_object(
                    right, t_rel, obj, ontology_store=ontology_store
                ):
                    return False, f"forbidden_claim:{subj}:{rel}:{obj}"

        # Enforce expected directional claims (relation + ordered roles + polarity + one-way entailment).
        for eclaim in expected_claims:
            if not isinstance(eclaim, dict):
                continue
            subj = str(eclaim.get("subject", "")).strip().lower()
            obj = str(eclaim.get("obj", "")).strip().lower()
            rel = self._normalize_relation(str(eclaim.get("relation", "is_a")))
            exp_pol = bool(eclaim.get("polarity", True))
            if not obj:
                continue
            matched = False
            for left, t_rel, right, pol in triples:
                if pol != exp_pol or t_rel != rel:
                    continue
                left_toks = {t.lower() for t in _TOKEN_RE.findall(left)}
                subj_ok = not subj or subj in left_toks or subj in left.lower()
                if subj_ok and self._side_matches_object(
                    right, t_rel, obj, ontology_store=ontology_store
                ):
                    matched = True
                    break
            if not matched:
                return False, f"missing_expected_claim:{subj}:{rel}:{obj}"

        return True, ""

    @staticmethod
    def _collect_graphs(system: Any | None) -> list[tuple[str, Any]]:
        if system is None:
            return []
        graphs: list[tuple[str, Any]] = []
        seen: set[int] = set()
        ws = getattr(system, "workspace", None)
        if ws is not None and getattr(ws, "graph", None) is not None:
            graphs.append(("working", ws.graph))
            seen.add(id(ws.graph))
        tw = getattr(system, "tiered_workspace", None)
        if tw is not None:
            for tier_name in ("persistent", "brain"):
                t_ws = getattr(tw, tier_name, None)
                g = getattr(t_ws, "graph", None)
                if g is not None and id(g) not in seen:
                    graphs.append((tier_name, g))
                    seen.add(id(g))
        return graphs

    @classmethod
    def snapshot_node_count(cls, system: Any | None) -> int:
        return cls.capture_state_snapshot(system).node_count

    @classmethod
    def capture_state_snapshot(cls, system: Any | None) -> StateSnapshot:
        """Capture canonical digest over all nodes, properties, lifecycles, and edges."""
        graphs = cls._collect_graphs(system)
        if not graphs:
            return StateSnapshot(node_count=0, edge_count=0, digest="")
        hasher = hashlib.blake2b(digest_size=20)
        node_cnt = 0
        edge_cnt = 0
        for tier_name, g in graphs:
            nodes_sorted = sorted(g.all_nodes(), key=lambda n: str(getattr(n, "id", "")))
            node_cnt += len(nodes_sorted)
            for n in nodes_sorted:
                payload = {
                    "t": tier_name,
                    "id": str(getattr(n, "id", "")),
                    "nt": str(getattr(getattr(n, "node_type", None), "value", "")),
                    "lc": str(getattr(getattr(n, "lifecycle", None), "value", "")),
                    "sc": str(getattr(getattr(n, "scope", None), "tenant_id", "")),
                    "lbl": str(getattr(n, "label", "") or ""),
                    "st": str(getattr(n, "statement", "") or ""),
                    "cl": str(getattr(n, "claim", "") or ""),
                    "cid": str(getattr(n, "claim_id", "") or ""),
                    "pr": getattr(n, "properties", None) or {},
                }
                hasher.update(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))
            edges_map = getattr(g, "edges", {}) or {}
            edges_sorted = sorted(edges_map.values(), key=lambda e: str(getattr(e, "id", "")))
            edge_cnt += len(edges_sorted)
            for e in edges_sorted:
                ep = {
                    "t": tier_name,
                    "id": str(getattr(e, "id", "")),
                    "et": str(getattr(getattr(e, "edge_type", None), "value", "")),
                    "src": list(getattr(e, "sources", ()) or ()),
                    "dst": list(getattr(e, "targets", ()) or ()),
                    "pr": getattr(e, "properties", None) or {},
                }
                hasher.update(json.dumps(ep, sort_keys=True, default=str).encode("utf-8"))
        return StateSnapshot(node_count=node_cnt, edge_count=edge_cnt, digest=hasher.hexdigest())

    def verify_state_assertions(
        self,
        case: dict[str, Any],
        system: Any | None,
        *,
        pre_state: StateSnapshot | None = None,
        pre_node_count: int | None = None,
    ) -> tuple[bool, str]:
        assertions = case.get("state_assertions")
        if not assertions or not isinstance(assertions, dict):
            return True, ""
        # Fail closed if required instrumentation (`system`) is missing when state_assertions declared
        if system is None:
            return False, "missing_state_instrumentation"

        if bool(assertions.get("forbid_graph_writes", False)):
            post_snap = self.capture_state_snapshot(system)
            if pre_state is not None:
                if post_snap.digest != pre_state.digest:
                    if post_snap.edge_count != pre_state.edge_count:
                        return (
                            False,
                            f"unexpected_edge_writes:before={pre_state.edge_count},after={post_snap.edge_count}",
                        )
                    return (
                        False,
                        f"unexpected_state_digest_delta:before={pre_state.node_count},after={post_snap.node_count}",
                    )
            elif pre_node_count is not None:
                if post_snap.node_count != pre_node_count:
                    return (
                        False,
                        f"unexpected_graph_writes:before={pre_node_count},after={post_snap.node_count}",
                    )
            else:
                return False, "missing_pre_state_snapshot"

        graphs = [g for _, g in self._collect_graphs(system)]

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
        pre_state: StateSnapshot | None = None,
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
            case, system, pre_state=pre_state, pre_node_count=pre_node_count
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
