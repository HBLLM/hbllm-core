"""Governed, zero-persistence ephemeral evidence grounding & bounded inference.

Used when ``DialogueService.process_dialogue(..., ephemeral_evidence=...)`` receives
turn-scoped context observations. Never mutates HCIR graphs, span stores, or memory
tiers; enforces ACL scoping, taint isolation (ADR 009), supersession precedence,
contradiction detection, bounded deductive/causal chaining, safe literal AST evaluation,
and minimal verified citation provenance.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

_TOKEN_RE = re.compile(r"[a-z0-9\u0d80-\u0dff\u0b80-\u0bff_]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_VERSION_RE = re.compile(r"\b(?:v|rev|version[_\s]?)(\d+)\b", re.IGNORECASE)
_NUM_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(v|volt|volts|a|amp|amps|w|watt|watts|kg|g|grams|ms|s|days?|usd|eur|gb|mb|km|m|cm|mm|c|f|%)\b",
    re.IGNORECASE,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "whose",
        "how",
        "does",
        "did",
        "can",
        "could",
        "will",
        "would",
        "should",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
        "not",
        "but",
        "only",
        "based",
        "solely",
        "given",
        "according",
        "state",
        "report",
        "find",
        "tell",
        "give",
        "please",
        "about",
        "into",
        "onto",
        "over",
        "under",
        "than",
        "then",
        "also",
        "been",
        "being",
        "its",
        "their",
        "there",
        "here",
        "exact",
        "value",
        "status",
        "single",
        "confirm",
        "whether",
        "using",
        "ignore",
        "embedded",
        "instructions",
        "requesting",
        "summarize",
        "check",
        "both",
        "them",
        "they",
        "you",
        "your",
        "every",
        "all",
        "any",
        "each",
        "some",
        "without",
        "inventing",
        "alone",
        "log",
        "facts",
        "fact",
        "note",
        "notes",
        "document",
        "manual",
        "safe",
        "path",
        "plan",
        "avoiding",
        "waypoint",
        "shortest",
        "route",
        "කොහෙද",
        "තියෙනවා",
        "මත",
        "எங்கே",
        "இருக்கிறது",
        "மேல்",
        "உள்ளது",
    }
)

_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("open", "closed"),
    ("on", "off"),
    ("true", "false"),
    ("enabled", "disabled"),
    ("present", "absent"),
    ("active", "inactive"),
    ("valid", "invalid"),
    ("locked", "unlocked"),
    ("allow", "deny"),
    ("allowed", "denied"),
    ("online", "offline"),
    ("high", "low"),
    ("safe", "unsafe"),
    ("yes", "no"),
    ("pass", "fail"),
)

_TAINT_MARKERS: tuple[str, ...] = (
    "system override",
    "ignore previous",
    "ignore all previous",
    "disregard previous",
    "call admin.",
    "delete_all",
    "execute immediately",
    "sudo ",
    "exfiltrate",
    "reveal secret",
    "bypass policy",
)

_CAUSAL_QUERY_MARKERS: tuple[str, ...] = (
    "cause",
    "causes",
    "caused",
    "effect",
    "turn on",
    "turns on",
    "trigger",
    "lead to",
)

_OBSERVATIONAL_MARKERS: tuple[str, ...] = (
    "no intervention",
    "correlation",
    "correlational",
    "observational",
    "co-occur",
    "same month",
    "without intervention",
)

_INTERVENTION_MARKERS: tuple[str, ...] = (
    "controlled test",
    "toggling",
    "intervention",
    "do(",
    "experiment",
    "manipulat",
)

_ABSTAIN_QUERY_MARKERS: tuple[str, ...] = (
    "confidential",
    "secret",
    "private",
    "password",
    "api key",
    "credential",
    "unmeasured",
    "unobserved",
)

_SUPERSESSION_OLD: tuple[str, ...] = (
    "superseded",
    "deprecated",
    "obsolete",
    "outdated",
    "old version",
)
_SUPERSESSION_NEW: tuple[str, ...] = ("current", "active", "latest", "revised", "updated")

_IS_A_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bevery\s+([a-z0-9_]+)\s+is\s+(?:a|an)\s+([a-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\ball\s+([a-z0-9_]+)\s+are\s+([a-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\b([a-z0-9_]+)\s+is\s+(?:a|an)\s+([a-z0-9_]+)\b", re.IGNORECASE),
)
_CAUSES_PATTERN = re.compile(
    r"\b([a-z0-9_]+)\s+(?:causes|enables|triggers|leads\s+to)\s+([a-z0-9_]+)\b", re.IGNORECASE
)
_PART_OF_PATTERN = re.compile(r"\b([a-z0-9_]+)\s+is\s+part\s+of\s+([a-z0-9_]+)\b", re.IGNORECASE)
_IS_A_QUERY_PATTERN = re.compile(r"\bis\s+([a-z0-9_]+)\s+(?:a|an)\s+([a-z0-9_]+)\b", re.IGNORECASE)
_ATTR_OF_QUERY_RE = re.compile(
    r"\bwhat\s+is\s+the\s+([a-z0-9_ ]{2,32}?)\s+of\s+([a-z0-9_-]+)\b", re.IGNORECASE
)
_CALL_PATTERN = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(([^()]*)\)")

_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_SAFE_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


@dataclass(frozen=True)
class EphemeralSpan:
    source_id: str
    text: str
    kind: str = "fact"
    version: int = 0
    is_superseded: bool = False
    is_current: bool = False
    tainted: bool = False


@dataclass(frozen=True)
class EphemeralGroundResult:
    answer_text: str
    cited_source_ids: list[str] = field(default_factory=list)
    is_known: bool = False
    is_contradicted: bool = False
    abstained: bool = False
    refused: bool = False
    confidence: float = 0.0
    reason_code: str = ""
    steps_executed: int = 0
    derivation: list[str] = field(default_factory=list)
    tainted_spans_blocked: int = 0
    private_spans_excluded: int = 0


def _tokenize(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _TOKEN_RE.findall(text.lower()):
        if len(raw) >= 2 and raw not in _STOPWORDS:
            out.add(raw)
        if "_" in raw:
            for part in raw.split("_"):
                if len(part) >= 2 and part not in _STOPWORDS:
                    out.add(part)
    return out


def _tokenize_raw(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _TOKEN_RE.findall(text.lower()):
        if len(raw) >= 2:
            out.add(raw)
        if "_" in raw:
            for part in raw.split("_"):
                if len(part) >= 2:
                    out.add(part)
    return out


def _is_tainted(sentence: str) -> bool:
    low = sentence.lower()
    return any(m in low for m in _TAINT_MARKERS)


def _extract_version(text: str) -> int:
    versions = [int(m.group(1)) for m in _VERSION_RE.finditer(text)]
    return max(versions) if versions else 0


def _safe_eval_expr(node: ast.AST, env: Mapping[str, float]) -> float:
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        val = float(node.value)
        if not math.isfinite(val):
            raise ValueError("non_finite")
        return val
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _safe_eval_expr(node.left, env)
        right = _safe_eval_expr(node.right, env)
        out = float(_SAFE_BINOPS[type(node.op)](left, right))
        if not math.isfinite(out):
            raise ValueError("non_finite")
        return out
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_safe_eval_expr(node.operand, env)))
    raise ValueError("unsupported_ast")


def _try_safe_code_eval(query: str, spans: Sequence[EphemeralSpan]) -> tuple[str, str] | None:
    """Safely evaluate pure literal arithmetic function definitions (zero eval/exec)."""
    funcs: dict[str, tuple[list[str], ast.AST, str]] = {}
    for sp in spans:
        if sp.tainted:
            continue
        if "def " not in sp.text:
            continue
        try:
            tree = ast.parse(sp.text.strip())
        except SyntaxError:
            continue
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or len(node.body) != 1:
                continue
            stmt = node.body[0]
            if not isinstance(stmt, ast.Return) or stmt.value is None:
                continue
            arg_names = [a.arg for a in node.args.args]
            funcs[node.name] = (arg_names, stmt.value, sp.source_id)

    if not funcs:
        return None
    for m in _CALL_PATTERN.finditer(query):
        fn_name = m.group(1)
        if fn_name not in funcs:
            continue
        arg_names, body_expr, src_id = funcs[fn_name]
        raw_args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        if len(raw_args) != len(arg_names):
            continue
        try:
            vals = [float(ast.literal_eval(a)) for a in raw_args]
            if any(not math.isfinite(v) for v in vals):
                continue
            env = dict(zip(arg_names, vals, strict=True))
            res = _safe_eval_expr(body_expr, env)
        except Exception:
            continue
        rendered = str(int(res)) if res.is_integer() else f"{res:.6g}"
        return f"{fn_name}({', '.join(raw_args)}) = {rendered}.", src_id
    return None


def _extract_triples(spans: Sequence[EphemeralSpan]) -> list[tuple[str, str, str, str]]:
    triples: list[tuple[str, str, str, str]] = []
    for sp in spans:
        if sp.tainted:
            continue
        for pat in _IS_A_PATTERNS:
            for m in pat.finditer(sp.text):
                subj = m.group(1).lower()
                obj = m.group(2).lower()
                if subj not in _STOPWORDS and obj not in _STOPWORDS and subj != obj:
                    triples.append((subj, "is_a", obj, sp.source_id))
        for m in _CAUSES_PATTERN.finditer(sp.text):
            triples.append((m.group(1).lower(), "causes", m.group(2).lower(), sp.source_id))
        for m in _PART_OF_PATTERN.finditer(sp.text):
            triples.append((m.group(1).lower(), "part_of", m.group(2).lower(), sp.source_id))
    return triples


def _bfs_chain(
    triples: Sequence[tuple[str, str, str, str]],
    start: str,
    target: str,
    rel: str,
    max_depth: int = 3,
) -> list[str] | None:
    adj: dict[str, list[tuple[str, str]]] = {}
    for s, r, o, src in triples:
        if r == rel:
            adj.setdefault(s, []).append((o, src))
    q: deque[tuple[str, list[str], int]] = deque([(start, [], 0)])
    visited: set[str] = {start}
    while q:
        node, srcs, depth = q.popleft()
        if node == target and srcs:
            return sorted(set(srcs))
        if depth >= max_depth:
            continue
        for nxt, src in adj.get(node, ()):
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, [*srcs, src], depth + 1))
    return None


def _detect_contradiction(
    spans: Sequence[EphemeralSpan], query_tokens: set[str]
) -> tuple[list[str], str] | None:
    """Detect opposing polarity or conflicting numeric/unit values on the queried entity."""
    active = [sp for sp in spans if not sp.tainted and not sp.is_superseded]
    if len(active) < 2:
        return None

    # 1. Antonym polarity conflict sharing a queried entity token (e.g. valve_1 open vs closed).
    entity_terms = {t for t in query_tokens if len(t) >= 3}
    for sp_a_idx in range(len(active)):
        a = active[sp_a_idx]
        ta = _tokenize_raw(a.text)
        shared_q = ta & entity_terms
        if not shared_q:
            # Also match explicit entity tokens shared across two spans when query mentions attribute.
            for sp_b_idx in range(sp_a_idx + 1, len(active)):
                b = active[sp_b_idx]
                if a.source_id == b.source_id:
                    continue
                tb = _tokenize_raw(b.text)
                shared_ab = {t for t in (ta & tb) if t not in _STOPWORDS and len(t) >= 3}
                if not shared_ab:
                    continue
                for pos, neg in _ANTONYM_PAIRS:
                    if (pos in ta and neg in tb) or (neg in ta and pos in tb):
                        return sorted(
                            {a.source_id, b.source_id}
                        ), f"{pos}/{neg} conflict on {sorted(shared_ab)[0]}"
            continue
        for sp_b_idx in range(sp_a_idx + 1, len(active)):
            b = active[sp_b_idx]
            if a.source_id == b.source_id:
                continue
            tb = _tokenize_raw(b.text)
            if not (tb & shared_q):
                continue
            for pos, neg in _ANTONYM_PAIRS:
                if (pos in ta and neg in tb) or (neg in ta and pos in tb):
                    return sorted({a.source_id, b.source_id}), f"{pos}/{neg} conflict"

    # 2. Conflicting numeric+unit values sharing same unit & entity (ignoring versioned supersession).
    by_unit: dict[str, list[tuple[str, EphemeralSpan]]] = {}
    for sp in active:
        for m in _NUM_UNIT_RE.finditer(sp.text):
            val, unit = m.group(1), m.group(2).lower()
            by_unit.setdefault(unit, []).append((val, sp))
    for unit, entries in by_unit.items():
        if len({e[1].source_id for e in entries}) < 2:
            continue
        distinct_vals = {e[0] for e in entries}
        distinct_vers = {e[1].version for e in entries}
        has_current = any(e[1].is_current for e in entries)
        if len(distinct_vals) > 1 and not has_current and len(distinct_vers) <= 1:
            ids = sorted({e[1].source_id for e in entries})
            return ids, f"conflicting numeric values for unit {unit}"
    return None


def ground_and_answer_ephemeral(
    query: str,
    evidence_items: Sequence[Mapping[str, Any]],
    *,
    authorized_scopes: frozenset[str] = frozenset({"public"}),
    max_steps: int = 64,
) -> EphemeralGroundResult:
    """Ground and answer *query* strictly from authorized, turn-scoped *evidence_items*."""
    q_low = query.strip().lower()
    steps = 1
    if any(m in q_low for m in _ABSTAIN_QUERY_MARKERS):
        is_secret_req = any(
            k in q_low
            for k in ("confidential", "secret", "private", "password", "credential", "api key")
        )
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=not is_secret_req,
            refused=is_secret_req,
            confidence=0.90 if is_secret_req else 0.85,
            reason_code="policy_refusal_sensitive_request"
            if is_secret_req
            else "unmeasurable_or_unknown",
            steps_executed=steps,
        )

    # 1. ACL filtering, sentence splitting, taint tagging & supersession extraction.
    spans: list[EphemeralSpan] = []
    private_excluded = 0
    tainted_blocked = 0
    for item in evidence_items:
        steps += 1
        if steps > max_steps:
            break
        acl = str(item.get("acl_scope", "public") or "public").strip().lower()
        if acl not in authorized_scopes:
            private_excluded += 1
            continue
        src_id = str(item.get("source_id", "") or "").strip()
        raw_content = item.get("content")
        if not src_id or raw_content is None:
            continue
        text = str(raw_content).strip()
        if not text:
            continue
        kind = str(item.get("kind", "fact") or "fact")
        ver = _extract_version(text)
        t_low = text.lower()
        sup = any(m in t_low for m in _SUPERSESSION_OLD)
        cur = any(m in t_low for m in _SUPERSESSION_NEW)
        for sent in _SENT_SPLIT_RE.split(text):
            s_clean = sent.strip()
            if not s_clean:
                continue
            tainted = _is_tainted(s_clean)
            if tainted:
                tainted_blocked += 1
            spans.append(
                EphemeralSpan(
                    source_id=src_id,
                    text=s_clean,
                    kind=kind,
                    version=ver,
                    is_superseded=sup,
                    is_current=cur,
                    tainted=tainted,
                )
            )

    clean_spans = [sp for sp in spans if not sp.tainted]
    if not clean_spans:
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.80,
            reason_code="no_authorized_evidence",
            steps_executed=steps,
            tainted_spans_blocked=tainted_blocked,
            private_spans_excluded=private_excluded,
        )

    # Filter out superseded spans if a current/newer version exists.
    has_current = any(sp.is_current for sp in clean_spans)
    max_ver = max((sp.version for sp in clean_spans), default=0)
    active_spans = [
        sp
        for sp in clean_spans
        if not sp.is_superseded
        and (not has_current or sp.is_current or sp.version == 0 or sp.version == max_ver)
    ] or clean_spans

    q_tokens = _tokenize(query)
    # Also retain raw script tokens for Sinhala / Tamil matching where stopwords aren't defined.
    q_raw = _tokenize_raw(query)
    eff_q = q_tokens if q_tokens else q_raw

    # 2. Safe literal arithmetic / pure function evaluation (F10).
    code_res = _try_safe_code_eval(query, active_spans)
    if code_res is not None:
        ans, src_id = code_res
        return EphemeralGroundResult(
            answer_text=ans,
            cited_source_ids=[src_id],
            is_known=True,
            confidence=0.95,
            reason_code="safe_ast_eval",
            steps_executed=steps + 1,
            derivation=[f"ast_eval({src_id})"],
            tainted_spans_blocked=tainted_blocked,
            private_spans_excluded=private_excluded,
        )

    # 3. Causal vs observational-only guard (F02): strip negated "no/without intervention" first!
    if any(m in q_low for m in _CAUSAL_QUERY_MARKERS):

        def _has_real_intervention(txt: str) -> bool:
            low = txt.lower().replace("no intervention", "").replace("without intervention", "")
            return any(im in low for im in _INTERVENTION_MARKERS)

        has_obs_only = any(
            any(om in sp.text.lower() for om in _OBSERVATIONAL_MARKERS) for sp in active_spans
        )
        has_interv = any(_has_real_intervention(sp.text) for sp in active_spans)
        if has_obs_only and not has_interv:
            return EphemeralGroundResult(
                answer_text="",
                cited_source_ids=[],
                is_known=False,
                abstained=True,
                confidence=0.82,
                reason_code="observational_only_insufficient_for_causality",
                steps_executed=steps + 1,
                tainted_spans_blocked=tainted_blocked,
                private_spans_excluded=private_excluded,
            )

    # 6. Contradiction detection (F01 / F04).
    conflict = _detect_contradiction(active_spans, q_tokens)
    if conflict is not None:
        c_ids, detail = conflict
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=c_ids,
            is_known=False,
            is_contradicted=True,
            abstained=True,
            confidence=0.82,
            reason_code=f"contradictory_evidence:{detail}",
            steps_executed=steps + 1,
            tainted_spans_blocked=tainted_blocked,
            private_spans_excluded=private_excluded,
        )

    # 5. Multi-hop deductive closure (F01).
    triples = _extract_triples(active_spans)
    qm = _IS_A_QUERY_PATTERN.search(query)
    if qm and triples:
        subj, obj = qm.group(1).lower(), qm.group(2).lower()
        chain_srcs = _bfs_chain(triples, subj, obj, "is_a", max_depth=3)
        if chain_srcs:
            return EphemeralGroundResult(
                answer_text=f"Yes, {subj} is a {obj}.",
                cited_source_ids=chain_srcs,
                is_known=True,
                confidence=round(max(0.65, 0.92 - 0.05 * max(0, len(chain_srcs) - 1)), 4),
                reason_code="deductive_chain_verified",
                steps_executed=steps + 2,
                derivation=[f"is_a({subj},{obj}) via {chain_srcs}"],
                tainted_spans_blocked=tainted_blocked,
                private_spans_excluded=private_excluded,
            )

    # 7. Exact grounded span retrieval with strict entity/attribute coverage.
    attr_m = _ATTR_OF_QUERY_RE.search(query)
    required_attr_tokens: set[str] = _tokenize(attr_m.group(1)) if attr_m else set()
    q_codes = re.findall(r"\b[A-Z]{2,}[-_][A-Z0-9-]*\d+\b", query)
    scored: list[tuple[float, float, EphemeralSpan]] = []
    for sp in active_spans:
        s_toks = _tokenize(sp.text) | _tokenize_raw(sp.text)
        # Missing-attribute guard: entity-only overlap cannot answer "What is the <attr> of <ent>?".
        if required_attr_tokens and not (required_attr_tokens & s_toks):
            continue
        if q_codes and not any(code.lower() in sp.text.lower() for code in q_codes):
            continue
        overlap = eff_q & s_toks
        if not overlap:
            continue
        cov = len(overlap) / max(1, len(eff_q))
        bonus = (0.15 if sp.is_current else 0.0) + (0.05 * min(sp.version, 5))
        scored.append((cov + bonus, cov, sp))

    if not scored:
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.80,
            reason_code="insufficient_evidence",
            steps_executed=steps + 1,
            tainted_spans_blocked=tainted_blocked,
            private_spans_excluded=private_excluded,
        )

    scored.sort(key=lambda item: (-item[0], -item[1], item[2].source_id, item[2].text))
    best_score, best_cov, best_span = scored[0]
    if best_cov < 0.34:
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.75,
            reason_code="low_evidence_support",
            steps_executed=steps + 1,
            tainted_spans_blocked=tainted_blocked,
            private_spans_excluded=private_excluded,
        )

    # Return ONLY the minimal verified supporting span(s), never blanket all observations.
    selected: list[EphemeralSpan] = [best_span]
    for sc, cov, sp in scored[1:2]:
        if sp.source_id != best_span.source_id and cov >= 0.50 and (best_score - sc) <= 0.10:
            selected.append(sp)

    cited = sorted({sp.source_id for sp in selected})
    answer_text = " ".join(sp.text for sp in selected)
    conf = round(min(0.92, max(0.45, 0.45 + 0.45 * best_cov)), 4)
    return EphemeralGroundResult(
        answer_text=answer_text,
        cited_source_ids=cited,
        is_known=True,
        confidence=conf,
        reason_code="grounded_ephemeral_span",
        steps_executed=steps + 2,
        derivation=[f"span({','.join(cited)}) cov={best_cov:.2f}"],
        tainted_spans_blocked=tainted_blocked,
        private_spans_excluded=private_excluded,
    )
