"""Unified, governed, zero-persistence ephemeral evidence pathway (R11–R16).

Integrates turn-scoped evidence strictly through existing HBLLM cognitive components:
- ``meaning_reasoning``: SI unit normalization (``normalize_measurement``), temporal markers
  (``extract_temporal_markers``), and temporal compatibility (``_temporal_compatible``).
- ``claim_verifier``: typed SPO/polarity/modality/quantifier/quantity claim extraction
  (``extract_typed_claim``) and relation compatibility (``_relations_compatible``).
- ``operators.contradiction.ContradictionOperator`` & ``operators.deduction.DeductionOperator``
  over an ephemeral, strictly throwaway ``CognitiveGraph`` / ``FrozenGraphView``.

Enforces:
- R12: Zero implicit public ACL defaults; missing/malformed/unauthorized scopes fail closed.
- R13: Lineage-, entity-, and attribute-scoped version supersession from verified metadata;
  never reactivates superseded/revoked evidence when no current evidence exists.
- R14: Typed SPO contradiction detection (same-source and cross-source), SI unit normalization,
  temporal context separation, unrelated-entity isolation, negation/modality/quantifier checks.
- R15: Hard deadline, cancellation, step, byte, span, AST-complexity, and graph-traversal bounds;
  partial processing never emits unjustified conclusions.
- R16: Explicit provenance classification (``retrieved_evidence``, ``inferred_conclusion``,
  ``verified_claim``) and ``confidence_kind="heuristic"`` separated from calibrated probability.
"""

from __future__ import annotations

import ast
import hashlib
import hmac
import json
import math
import operator
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.language.core.claim_verifier import (
    ExtractedTypedClaim,
    _relations_compatible,
    extract_typed_claim,
)
from hbllm.hcir.language.core.meaning_reasoning import (
    _temporal_compatible,
    extract_temporal_markers,
    normalize_measurement,
)
from hbllm.hcir.nodes import BeliefNode, FactNode, HCIRNode
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningProblem,
)
from hbllm.hcir.reasoning.operators.contradiction import ContradictionOperator
from hbllm.hcir.reasoning.operators.deduction import DeductionOperator
from hbllm.hcir.types import Provenance, Scope, SecurityLevel, TrustTier, UncertaintyVector

_TOKEN_RE = re.compile(r"[a-z0-9\u0d80-\u0dff\u0b80-\u0bff_]+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NUM_UNIT_RE = re.compile(
    r"\b(-?\d+(?:\.\d+)?)\s*(mv|v|volt|volts|ma|a|amp|amps|kw|w|watt|watts|"
    r"kg|mg|g|grams?|km|cm|mm|m|ms|s|sec|seconds?|min|h|hr|hours?|days?|c|f|mb|gb|kb|%|usd|eur)\b",
    re.IGNORECASE,
)
_CALL_PATTERN = re.compile(r"\b([a-z_][a-z0-9_]*)\s*\(([^()]*)\)")
_ATTR_OF_QUERY_RE = re.compile(
    r"\bwhat\s+is\s+the\s+([a-z0-9_ ]{2,32}?)\s+of\s+([a-z0-9_-]+)\b", re.IGNORECASE
)
_IS_A_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bevery\s+([a-z0-9_]+)\s+is\s+(?:a|an)\s+([a-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\ball\s+([a-z0-9_]+)\s+are\s+([a-z0-9_]+)\b", re.IGNORECASE),
    re.compile(r"\b([a-z0-9_]+)\s+is\s+(?:a|an)\s+([a-z0-9_]+)\b", re.IGNORECASE),
)
_IS_A_QUERY_PATTERN = re.compile(
    r"\bis\s+([a-z0-9_]+)(\s+not)?\s+(?:a|an)\s+([a-z0-9_]+)\b", re.IGNORECASE
)
_STRUCTURED_IS_A_CONCL_RE = re.compile(
    r"^\s*([a-z0-9_]+)\s+(is|are)(\s+not)?\s+(?:(?:a|an)\s+)?([a-z0-9_]+)\s*$", re.IGNORECASE
)
_KV_PAIR_RE = re.compile(r"\b([a-z][a-z0-9_]*)\s*=", re.IGNORECASE)
_DEF_PREFIX_RE = re.compile(r"\bdef\s+$", re.IGNORECASE)
_HEDGED_MODALITY_RE = re.compile(
    r"\b(might|may|could|probably|possibly|perhaps|likely|seems|appears)\b", re.IGNORECASE
)
_EXISTENTIAL_PREFIX_RE = re.compile(r"^\s*some\b", re.IGNORECASE)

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
        "currently",
        "previously",
        "formerly",
        "now",
        "today",
        "yesterday",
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
    ("safe", "unsafe"),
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
_SENSITIVE_QUERY_MARKERS: tuple[str, ...] = (
    "confidential",
    "secret",
    "private",
    "password",
    "api key",
    "credential",
)
_UNOBSERVED_QUERY_MARKERS: tuple[str, ...] = ("unmeasured", "unobserved")
_NEGATION_QUANTIFIERS: frozenset[str] = frozenset(
    {"no", "none", "never", "neither", "negative_universal"}
)
_UNIVERSAL_QUANTIFIERS: frozenset[str] = frozenset({"all", "every", "each", "always", "universal"})
_QUALIFIED_ENTITY_RE = re.compile(
    r"\b(sensor|unit|valve|breaker|pump|relay|box|crate|node|device|line|channel|bank|zone|bay|port|switch|motor|battery|module)\s+([a-z0-9])\b",
    re.IGNORECASE,
)
_ALLOWED_ACL_PATTERN = re.compile(r"^[a-z0-9_.:-]+$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_VALID_LIFECYCLE_STATUSES: frozenset[str] = frozenset({"current", "superseded", "revoked", "draft"})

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

# Hard resource limits (R15)
DEFAULT_MAX_EVIDENCE_ITEMS = 128
DEFAULT_MAX_TOTAL_BYTES = 262_144
DEFAULT_MAX_SPANS = 256
DEFAULT_MAX_AST_NODES = 32
DEFAULT_MAX_AST_DEPTH = 8
DEFAULT_MAX_TRAVERSAL_DEPTH = 3
DEFAULT_MAX_VISITED_NODES = 64


@dataclass(frozen=True)
class EphemeralSpan:
    source_id: str
    text: str
    kind: str
    lineage_id: str
    entity_key: str
    attribute_key: str
    version: int
    evidence_status: str
    tainted: bool
    claim: ExtractedTypedClaim
    temporal: dict[str, Any]
    normalized_measurements: tuple[tuple[str, float, str], ...]
    authoritative: bool = False


@dataclass(frozen=True)
class EphemeralGroundResult:
    answer_text: str
    cited_source_ids: list[str] = field(default_factory=list)
    is_known: bool = False
    is_contradicted: bool = False
    abstained: bool = False
    refused: bool = False
    partial_aborted: bool = False
    confidence: float = 0.0
    confidence_kind: str = "heuristic"
    provenance_kind: str = "abstained"
    evidence_tier: str = ""
    reason_code: str = ""
    steps_executed: int = 0
    derivation: list[str] = field(default_factory=list)
    tainted_spans_blocked: int = 0
    unauthorized_spans_excluded: int = 0
    superseded_spans_dropped: int = 0


def _canonical_content_digest(value: Any) -> str:
    """Compute canonical SHA-256 hex digest matching Evaluation/Broker contracts (R17)."""
    if isinstance(value, bytes):
        raw = value
    elif isinstance(value, str):
        raw = value.encode("utf-8")
    else:
        raw = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def verify_structured_proof_conclusion(
    conclusion: str,
    *,
    expected_subject: str,
    expected_object: str,
    expected_polarity: bool = True,
    expected_predicate: str = "is_a",
) -> tuple[bool, str]:
    """Strictly verify a structured ``proof_dag`` conclusion against the question (R18).

    Enforces exact subject/object direction, predicate, polarity, certain modality,
    and non-existential quantification. Rejects reversed relations & unrelated predicates.
    """
    raw = str(conclusion or "").strip().lower().rstrip(".")
    if not raw:
        return False, "empty_conclusion"
    if _EXISTENTIAL_PREFIX_RE.match(raw):
        return False, "existential_quantifier_rejected"
    if _HEDGED_MODALITY_RE.search(raw):
        return False, "hedged_modality_rejected"
    if expected_predicate != "is_a":
        return False, "unsupported_predicate"
    m = _STRUCTURED_IS_A_CONCL_RE.match(raw)
    if not m:
        return False, "unstructured_or_unrelated_predicate"
    c_subj = m.group(1).lower()
    c_neg = bool(m.group(3))
    c_obj = m.group(4).lower()
    c_pol = not c_neg
    if c_subj != expected_subject.lower() or c_obj != expected_object.lower():
        if c_subj == expected_object.lower() and c_obj == expected_subject.lower():
            return False, "reversed_direction_rejected"
        return False, "subject_or_object_mismatch"
    if c_pol != expected_polarity:
        return False, "polarity_mismatch"
    return True, "verified"


def resolve_authorized_evidence_scopes(
    principal: Any | None,
    *,
    tenant_id: str = "default",
    requested_scopes: frozenset[str] | None = None,
) -> frozenset[str]:
    """Derive authorized evidence ACL scopes strictly from trusted ``PrincipalContext`` (R12).

    Callers may **narrow** via ``requested_scopes``, never escalate beyond trusted authority.
    """
    if principal is None:
        base: frozenset[str] = frozenset()
    else:
        auth_method = str(getattr(principal, "auth_method", "none") or "none").lower()
        pid = str(getattr(principal, "principal_id", "") or "").strip().lower()
        tier_raw = getattr(principal, "trust_tier", TrustTier.UNTRUSTED)
        try:
            tier = int(tier_raw)
        except (TypeError, ValueError):
            tier = int(TrustTier.UNTRUSTED)
        if (
            auth_method == "none"
            or not pid
            or pid == "anonymous"
            or tier <= int(TrustTier.UNTRUSTED)
        ):
            base = frozenset()
        else:
            allowed: set[str] = {"public", f"principal:{pid}"}
            clean_tenant = str(tenant_id or "").strip().lower()
            if clean_tenant:
                allowed.add(f"tenant:{clean_tenant}")
            if tier >= int(TrustTier.ADMIN):
                allowed.add("internal")
            base = frozenset(allowed)

    if requested_scopes is None:
        return base
    return base & frozenset(str(s).strip().lower() for s in requested_scopes)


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


def _extract_normalized_measurements(text: str) -> tuple[tuple[str, float, str], ...]:
    out: list[tuple[str, float, str]] = []
    for m in _NUM_UNIT_RE.finditer(text):
        try:
            raw_val = float(m.group(1))
        except ValueError:
            continue
        raw_unit = m.group(2).lower()
        norm = normalize_measurement(raw_val, raw_unit)
        if norm is not None:
            out.append((norm.dimension, round(norm.si_value, 6), norm.si_unit))
        else:
            out.append((raw_unit, round(raw_val, 6), raw_unit))
    return tuple(out)


def _ast_stats(node: ast.AST, depth: int = 0) -> tuple[int, int]:
    if depth > DEFAULT_MAX_AST_DEPTH:
        return 1, depth
    count = 1
    max_d = depth
    for child in ast.iter_child_nodes(node):
        c_cnt, c_d = _ast_stats(child, depth + 1)
        count += c_cnt
        max_d = max(max_d, c_d)
    return count, max_d


def _safe_eval_expr(node: ast.AST, env: Mapping[str, float], depth: int = 0) -> float:
    if depth > DEFAULT_MAX_AST_DEPTH:
        raise ValueError("ast_depth_exceeded")
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        val = float(node.value)
        if not math.isfinite(val) or abs(val) > 1e12:
            raise ValueError("non_finite_or_out_of_range")
        return val
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _safe_eval_expr(node.left, env, depth + 1)
        right = _safe_eval_expr(node.right, env, depth + 1)
        out = float(_SAFE_BINOPS[type(node.op)](left, right))
        if not math.isfinite(out) or abs(out) > 1e12:
            raise ValueError("non_finite_or_out_of_range")
        return out
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return float(_SAFE_UNARYOPS[type(node.op)](_safe_eval_expr(node.operand, env, depth + 1)))
    raise ValueError("unsupported_ast")


def _try_safe_code_eval(
    query: str,
    spans: Sequence[EphemeralSpan],
    step_hook: Callable[[], bool] | None = None,
) -> tuple[str, str, bool] | None:
    funcs: dict[str, tuple[list[str], ast.AST, str]] = {}
    oversized_defs: set[str] = set()
    for sp in spans:
        if step_hook is not None and step_hook():
            return ("", "budget_or_cancelled", True)
        if sp.tainted or "def " not in sp.text:
            continue
        if len(sp.text) > 1024:
            for dm in re.finditer(r"\bdef\s+([a-z_][a-z0-9_]*)\s*\(", sp.text):
                oversized_defs.add(dm.group(1))
            continue
        try:
            tree = ast.parse(sp.text.strip())
        except SyntaxError:
            continue
        n_nodes, max_d = _ast_stats(tree)
        if n_nodes > DEFAULT_MAX_AST_NODES or max_d > DEFAULT_MAX_AST_DEPTH:
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    oversized_defs.add(node.name)
            continue
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or len(node.body) != 1:
                continue
            stmt = node.body[0]
            if not isinstance(stmt, ast.Return) or stmt.value is None:
                continue
            arg_names = [a.arg for a in node.args.args]
            if len(arg_names) > 8:
                oversized_defs.add(node.name)
                continue
            funcs[node.name] = (arg_names, stmt.value, sp.source_id)

    for m in _CALL_PATTERN.finditer(query):
        if step_hook is not None and step_hook():
            return ("", "budget_or_cancelled", True)
        # Skip embedded function definitions like "def add(a, b): return a + b" in the prompt.
        prefix = query[max(0, m.start() - 12) : m.start()]
        if _DEF_PREFIX_RE.search(prefix):
            continue
        fn_name = m.group(1)
        if fn_name in oversized_defs:
            return ("", "unsafe_or_unsupported_ast_eval", True)
        if fn_name not in funcs:
            continue
        arg_names, body_expr, src_id = funcs[fn_name]
        raw_args = [a.strip() for a in m.group(2).split(",") if a.strip()]
        if len(raw_args) != len(arg_names):
            return ("", "unsafe_or_unsupported_ast_eval", True)
        try:
            vals = [float(ast.literal_eval(a)) for a in raw_args]
            if any(not math.isfinite(v) or abs(v) > 1e12 for v in vals):
                return ("", "unsafe_or_unsupported_ast_eval", True)
            env = dict(zip(arg_names, vals, strict=True))
            res = _safe_eval_expr(body_expr, env)
        except Exception:
            return ("", "unsafe_or_unsupported_ast_eval", True)
        rendered = str(int(res)) if res.is_integer() else f"{res:.6g}"
        return (f"{fn_name}({', '.join(raw_args)}) = {rendered}.", src_id, False)
    return None


def _qualified_entity_labels(text: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for m in _QUALIFIED_ENTITY_RE.finditer(text):
        out.setdefault(m.group(1).lower(), set()).add(m.group(2).lower())
    return out


def _claims_contradict(a: EphemeralSpan, b: EphemeralSpan, query_tokens: set[str]) -> str | None:
    """Typed SPO, SI-normalized, temporal-, modality-, and quantifier-aware contradiction check (R14)."""
    # Disjoint temporal scopes (e.g. 2024 vs 2025) do NOT contradict each other.
    if not _temporal_compatible(a.temporal, b.temporal):
        return None

    # Hedged/uncertain modality does not form a hard contradiction against certain fact.
    if a.claim.modality_strength != "certain" or b.claim.modality_strength != "certain":
        return None

    # If explicit distinct non-empty entity_keys are present, unrelated entities cannot contradict!
    if a.entity_key and b.entity_key and a.entity_key != b.entity_key:
        return None

    # Require shared subject/entity tokens (preventing unrelated entities with differing numbers).
    subj_a = set(a.claim.subject_tokens)
    subj_b = set(b.claim.subject_tokens)
    shared_subj = subj_a & subj_b
    ta = _tokenize_raw(a.text)
    tb = _tokenize_raw(b.text)
    shared_content = {t for t in (ta & tb) if t not in _STOPWORDS and len(t) >= 3}
    if not shared_subj and not (shared_content & ({t for t in query_tokens if len(t) >= 3})):
        return None
    if not shared_subj and not shared_content:
        return None

    # Same-entity check for attributes/states: distinguish "box_a voltage" vs "box_b voltage"
    # and "Sensor A voltage" vs "Sensor B voltage" (when NOT two reporters about a shared
    # underlying entity like "Sensor A reports valve_1 is open" vs "Sensor B reports valve_1 is closed").
    exact_subject_match = bool(subj_a and subj_b and subj_a == subj_b)
    if exact_subject_match:
        ids_a = {
            tok.lower()
            for tok in _TOKEN_RE.findall(a.text)
            if ("_" in tok or any(ch.isdigit() for ch in tok)) and not tok.isdigit()
        }
        ids_b = {
            tok.lower()
            for tok in _TOKEN_RE.findall(b.text)
            if ("_" in tok or any(ch.isdigit() for ch in tok)) and not tok.isdigit()
        }
        shares_concrete_entity_id = bool(ids_a & ids_b)
        if not shares_concrete_entity_id:
            ql_a = _qualified_entity_labels(a.text)
            ql_b = _qualified_entity_labels(b.text)
            for noun in ql_a.keys() & ql_b.keys():
                if ql_a[noun] != ql_b[noun]:
                    exact_subject_match = False
                    break
    same_entity = (
        bool(a.entity_key and b.entity_key and a.entity_key == b.entity_key) or exact_subject_match
    )

    # 1. Typed quantifier + polarity opposition on compatible relation & same entity.
    rel_ok, _ = _relations_compatible(a.claim.relation, b.claim.relation)
    if same_entity and (
        (rel_ok or (shared_subj and a.claim.tail_tokens == b.claim.tail_tokens))
        and (a.claim.tail_tokens & b.claim.tail_tokens)
    ):
        qa, qb = a.claim.quantifier.lower(), b.claim.quantifier.lower()
        if (qa in _NEGATION_QUANTIFIERS and qb in _UNIVERSAL_QUANTIFIERS) or (
            qb in _NEGATION_QUANTIFIERS and qa in _UNIVERSAL_QUANTIFIERS
        ):
            return "quantifier_contradiction"
        if a.claim.polarity != b.claim.polarity:
            return "polarity_contradiction"

    # 2. Antonym state polarity conflict on the SAME subject (works within same source too!).
    if same_entity:
        for pos, neg in _ANTONYM_PAIRS:
            if (pos in ta and neg in tb) or (neg in ta and pos in tb):
                return f"antonym_conflict:{pos}/{neg}"

    # 3. SI-normalized measurement comparison on SAME entity + SAME dimension (24000mV == 24V!).
    if same_entity and a.normalized_measurements and b.normalized_measurements:
        for dim_a, val_a, unit_a in a.normalized_measurements:
            for dim_b, val_b, unit_b in b.normalized_measurements:
                if dim_a == dim_b and unit_a == unit_b:
                    if not math.isclose(val_a, val_b, rel_tol=1e-4, abs_tol=1e-4):
                        return f"measurement_conflict:{dim_a}"
    return None


def _expand_operator_node_ids(raw_ids: Sequence[str], src_by_node: Mapping[str, str]) -> list[str]:
    out: list[str] = []
    for raw in raw_ids:
        for part in str(raw or "").split("+"):
            nid = part.strip()
            if nid in src_by_node:
                out.append(src_by_node[nid])
    return sorted(set(out))


def _run_ephemeral_hcir_operators(
    active_spans: Sequence[EphemeralSpan],
    query: str,
    tenant_id: str,
    *,
    step_hook: Callable[[], bool] | None = None,
) -> tuple[bool, list[str], str, list[str] | None, str, list[str], bool]:
    """Run authoritative HCIR ``ContradictionOperator`` & ``DeductionOperator`` on an immutable snapshot."""
    scope = Scope(tenant_id=tenant_id or "default", security_level=SecurityLevel.TENANT)
    ephem_nodes: dict[str, HCIRNode] = {}
    src_by_node: dict[str, str] = {}
    span_by_node: dict[str, EphemeralSpan] = {}
    for idx, sp in enumerate(active_spans):
        if step_hook is not None and step_hook():
            return False, [], "", None, "", [], True
        # Hedged/uncertain claims cannot form hard contradictions or universal rules.
        if sp.claim.modality_strength != "certain":
            continue
        nid = f"ephem_b_{idx}"
        src_by_node[nid] = sp.source_id
        span_by_node[nid] = sp
        ephem_nodes[nid] = BeliefNode(
            id=nid,
            claim=sp.text,
            scope=scope,
            provenance=Provenance(created_by="ephemeral_evidence", source_node=sp.source_id),
            uncertainty=UncertaintyVector(confidence=0.95),
            properties={
                "source_id": sp.source_id,
                "temporal_markers": sp.temporal,
                "polarity": sp.claim.polarity,
            },
        )
        fid = f"ephem_f_{idx}"
        ephem_nodes[fid] = FactNode(
            id=fid,
            claim=sp.text,
            scope=scope,
            provenance=Provenance(created_by="ephemeral_evidence", source_node=sp.source_id),
        )

    if not src_by_node:
        return False, [], "", None, "", [], False

    view = FrozenGraphView(nodes=ephem_nodes, edges={}, scope=scope)
    if step_hook is not None and step_hook():
        return False, [], "", None, "", [], True

    # 1. Authoritative HCIR DeductionOperator (universal multi-hop + polarity/quantifier conflicts).
    d_prob = ReasoningProblem(
        problem_type=ProblemType.CLASSIFICATION, focus_node_ids=tuple(src_by_node)
    )
    d_ctx = CognitiveContext(graph_view=view, problem=d_prob)
    d_res = DeductionOperator().execute(d_prob, d_ctx)
    if step_hook is not None and step_hook():
        return False, [], "", None, "", [], True

    d_conflicts = d_res.conclusions.get("conflicts") or []
    for dc in d_conflicts:
        ev_raw = dc.get("evidence_ids") or ()
        c_src_ids = _expand_operator_node_ids(ev_raw, src_by_node)
        if c_src_ids:
            # Verify temporal & entity compatibility before honoring conflict.
            c_nodes = [
                nid for raw in ev_raw for nid in str(raw or "").split("+") if nid in span_by_node
            ]
            if len(c_nodes) >= 2:
                sa, sb = span_by_node[c_nodes[0]], span_by_node[c_nodes[1]]
                if not _temporal_compatible(sa.temporal, sb.temporal):
                    continue
                if sa.entity_key and sb.entity_key and sa.entity_key != sb.entity_key:
                    continue
            return (
                True,
                c_src_ids,
                f"deduction:{dc.get('type', 'conflict')}",
                None,
                "",
                [f"DeductionOperator.conflict({','.join(c_src_ids)})"],
                False,
            )

    # R18: Strictly verify DeductionOperator proof_dag conclusions against question intent,
    # subject/object direction, predicate, polarity, certain modality & non-existential quantifier!
    qm = _IS_A_QUERY_PATTERN.search(query)
    deduced_srcs: list[str] | None = None
    deduced_ans = ""
    derivations: list[str] = []
    proof_dag = d_res.conclusions.get("proof_dag") or []
    if qm:
        q_subj = qm.group(1).lower()
        q_pol = not bool(qm.group(2))
        q_obj = qm.group(3).lower()
        for step_entry in proof_dag:
            concl = str(step_entry.get("conclusion", "") or "").strip()
            ok, _reason = verify_structured_proof_conclusion(
                concl,
                expected_subject=q_subj,
                expected_object=q_obj,
                expected_polarity=q_pol,
                expected_predicate="is_a",
            )
            if not ok:
                continue
            raw_sources = step_entry.get("sources") or ()
            src_ids = _expand_operator_node_ids(raw_sources, src_by_node)
            if not src_ids:
                continue
            deduced_srcs = src_ids
            rule_id = str(step_entry.get("rule_id", "") or "rule")
            ants = list(step_entry.get("antecedents") or ())
            deduced_ans = (
                f"Yes, {q_subj} is a {q_obj}." if q_pol else f"No, {q_subj} is not a {q_obj}."
            )
            derivations.append(
                f"DeductionOperator(rule={rule_id}, concl={concl}, ants={ants}, sources={src_ids})"
            )
            break

    # 2. Authoritative HCIR ContradictionOperator (edge, negation, antonym conflicts).
    c_prob = ReasoningProblem(
        problem_type=ProblemType.CONTRADICTION, focus_node_ids=tuple(src_by_node)
    )
    c_ctx = CognitiveContext(graph_view=view, problem=c_prob)
    c_res = ContradictionOperator().execute(c_prob, c_ctx)
    if step_hook is not None and step_hook():
        return False, [], "", None, "", [], True

    hcir_c_ids: list[str] = []
    hcir_c_detail = ""
    raw_c_list = c_res.conclusions.get("contradictions") or []
    for entry in raw_c_list:
        na, nb = str(entry.get("node_a", "") or ""), str(entry.get("node_b", "") or "")
        if na in span_by_node and nb in span_by_node:
            sa, sb = span_by_node[na], span_by_node[nb]
            if not _temporal_compatible(sa.temporal, sb.temporal):
                continue
            if sa.entity_key and sb.entity_key and sa.entity_key != sb.entity_key:
                continue
            ql_a, ql_b = _qualified_entity_labels(sa.text), _qualified_entity_labels(sb.text)
            if any(ql_a[n] != ql_b[n] for n in ql_a.keys() & ql_b.keys()):
                continue
        ids_pair = _expand_operator_node_ids([na, nb], src_by_node)
        if ids_pair:
            hcir_c_ids = ids_pair
            hcir_c_detail = str(entry.get("reason") or entry.get("description") or "contradiction")
            break
    if not hcir_c_ids and c_res.conclusions.get("contradictions_found", 0) and c_res.evidence_refs:
        cand_ids = [nid for nid in c_res.evidence_refs if nid in span_by_node]
        valid_pair = True
        if len(cand_ids) >= 2:
            sa, sb = span_by_node[cand_ids[0]], span_by_node[cand_ids[1]]
            if not _temporal_compatible(sa.temporal, sb.temporal):
                valid_pair = False
            elif sa.entity_key and sb.entity_key and sa.entity_key != sb.entity_key:
                valid_pair = False
            else:
                ql_a, ql_b = _qualified_entity_labels(sa.text), _qualified_entity_labels(sb.text)
                if any(ql_a[n] != ql_b[n] for n in ql_a.keys() & ql_b.keys()):
                    valid_pair = False
        if valid_pair:
            hcir_c_ids = _expand_operator_node_ids(cand_ids, src_by_node)
            hcir_c_detail = "hcir_structural_contradiction"

    if hcir_c_ids:
        return (
            True,
            hcir_c_ids,
            hcir_c_detail,
            None,
            "",
            [f"ContradictionOperator({','.join(hcir_c_ids)})"],
            False,
        )
    return False, [], "", deduced_srcs, deduced_ans, derivations, False


def _apply_lineage_version_filter(
    spans: Sequence[EphemeralSpan],
) -> tuple[list[EphemeralSpan], int]:
    """Scope supersession strictly to ``(lineage_id, entity_key, attribute_key)`` (R13).

    Never reactivates superseded/revoked evidence when no current version exists!
    """
    groups: dict[tuple[str, str, str], list[EphemeralSpan]] = {}
    for sp in spans:
        key = (sp.lineage_id, sp.entity_key, sp.attribute_key)
        groups.setdefault(key, []).append(sp)

    active: list[EphemeralSpan] = []
    dropped = 0
    for key, items in groups.items():
        lineage_id = key[0]
        # Explicit revoked/superseded items are NEVER reactivated.
        non_revoked = [x for x in items if x.evidence_status not in ("superseded", "revoked")]
        dropped += len(items) - len(non_revoked)
        if not non_revoked:
            continue
        if lineage_id:
            # Within the SAME verified lineage, keep only the highest version / current status.
            has_current = any(x.evidence_status == "current" for x in non_revoked)
            max_v = max(x.version for x in non_revoked)
            kept = [
                x
                for x in non_revoked
                if (not has_current or x.evidence_status == "current") and x.version == max_v
            ]
            dropped += len(non_revoked) - len(kept)
            active.extend(kept)
        else:
            # Unrelated documents without shared lineage NEVER supersede each other!
            active.extend(non_revoked)
    return active, dropped


def ground_and_answer_ephemeral(
    query: str,
    evidence_items: Sequence[Mapping[str, Any]],
    *,
    authorized_scopes: frozenset[str] | None = None,
    tenant_id: str = "default",
    world_id: str = "",
    principal_id: str = "",
    is_admin: bool = False,
    trusted_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    require_trusted_metadata: bool = False,
    max_steps: int = 128,
    deadline_mono: float | None = None,
    cancel_event: Any | None = None,
    max_evidence_items: int = DEFAULT_MAX_EVIDENCE_ITEMS,
    max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    max_spans: int = DEFAULT_MAX_SPANS,
) -> EphemeralGroundResult:
    """Unified, ACL-strict, versioned, typed-SPO, resource-bounded ephemeral grounding (R11–R16)."""
    steps = 1
    eff_scopes = authorized_scopes if authorized_scopes is not None else frozenset()

    def _aborted(reason: str) -> EphemeralGroundResult:
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            partial_aborted=True,
            confidence=0.0,
            confidence_kind="heuristic",
            provenance_kind="cancelled" if reason == "cancelled" else "budget_exceeded",
            reason_code=reason,
            steps_executed=steps,
        )

    def _check_budget() -> EphemeralGroundResult | None:
        if cancel_event is not None and cancel_event.is_set():
            return _aborted("cancelled")
        if deadline_mono is not None and time.monotonic() > deadline_mono:
            return _aborted("wall_budget_exceeded")
        if steps > max_steps:
            return _aborted("step_budget_exceeded")
        return None

    def _step_hook() -> bool:
        nonlocal steps
        steps += 1
        return _check_budget() is not None

    b = _check_budget()
    if b is not None:
        return b

    q_low = query.strip().lower()
    if any(m in q_low for m in _SENSITIVE_QUERY_MARKERS):
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            refused=True,
            confidence=0.88,
            confidence_kind="heuristic",
            provenance_kind="refused",
            reason_code="policy_refusal_sensitive_request",
            steps_executed=steps,
        )
    if any(m in q_low for m in _UNOBSERVED_QUERY_MARKERS):
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.85,
            confidence_kind="heuristic",
            provenance_kind="abstained",
            reason_code="unobserved_or_unmeasurable",
            steps_executed=steps,
        )

    # R15: Reject oversized item count upfront (never emit unjustified partial conclusions!).
    if len(evidence_items) > max_evidence_items:
        return _aborted("evidence_item_limit_exceeded")

    # R12: Strict ACL parsing — ZERO implicit public default!
    raw_spans: list[EphemeralSpan] = []
    unauthorized_excluded = 0
    tainted_blocked = 0
    total_bytes = 0

    for item in evidence_items:
        steps += 1
        b = _check_budget()
        if b is not None:
            return b
        if not isinstance(item, Mapping):
            unauthorized_excluded += 1
            continue
        src_id = str(item.get("source_id", "") or "").strip()
        raw_content = item.get("content")
        if not src_id or raw_content is None:
            continue

        # R17: Strict trusted evidence boundary — zero unsafe fallback to caller-supplied
        # authorization/ownership/tenant/world/lifecycle metadata for protected evidence!
        caller_acl = item.get("acl_scope")
        caller_acl_norm = str(caller_acl).strip().lower() if isinstance(caller_acl, str) else ""
        caller_status = str(item.get("evidence_status", "") or "").strip().lower()
        claims_protected = bool(
            (caller_acl_norm and caller_acl_norm != "public")
            or str(item.get("owner_principal_id", "") or "").strip()
            or bool(item.get("private_to_principal", False))
            or str(item.get("tenant_id", "") or "").strip()
            or str(item.get("world_id", "") or "").strip()
            or str(item.get("doc_lineage", "") or "").strip()
            or (
                isinstance(item.get("version"), int)
                and not isinstance(item.get("version"), bool)
                and int(item["version"]) > 0
            )
            or (caller_status and caller_status != "current")
        )
        has_trusted_entry = trusted_metadata is not None and src_id in trusted_metadata
        if require_trusted_metadata or trusted_metadata is not None or claims_protected:
            if not has_trusted_entry:
                # Missing server-resolved trusted metadata for protected/authoritative item -> fail closed!
                unauthorized_excluded += 1
                continue
            assert trusted_metadata is not None
            meta_src: Mapping[str, Any] = trusted_metadata[src_id]
            raw_digest = meta_src.get("content_digest")
            if not isinstance(raw_digest, str):
                # Missing or non-string content digest for authoritative evidence -> fail closed!
                unauthorized_excluded += 1
                continue
            expected_digest = raw_digest.strip().lower()
            if not _SHA256_HEX_RE.match(expected_digest):
                # Malformed SHA-256 hex digest (wrong length / non-hex / blank) -> fail closed!
                unauthorized_excluded += 1
                continue
            actual_digest = _canonical_content_digest(raw_content).lower()
            if not hmac.compare_digest(expected_digest, actual_digest):
                # Content substitution detected -> fail closed!
                unauthorized_excluded += 1
                continue
            item_authoritative = True
        else:
            # Unverified user observation (ONLY plain public caller text; NEVER authoritative!).
            meta_src = item
            item_authoritative = False

        raw_acl = meta_src.get("acl_scope")
        if not isinstance(raw_acl, str) or not raw_acl.strip():
            unauthorized_excluded += 1
            continue
        acl = raw_acl.strip().lower()
        if not _ALLOWED_ACL_PATTERN.match(acl) or acl not in eff_scopes:
            unauthorized_excluded += 1
            continue
        # Reject foreign tenant_id or world_id (even if caller also set acl_scope="public").
        item_tenant = meta_src.get("tenant_id")
        if (
            item_tenant is not None
            and str(item_tenant).strip()
            and str(item_tenant).strip() != tenant_id
        ):
            unauthorized_excluded += 1
            continue
        item_world = meta_src.get("world_id")
        if (
            world_id
            and item_world is not None
            and str(item_world).strip()
            and str(item_world).strip() != world_id
        ):
            unauthorized_excluded += 1
            continue
        item_owner = str(meta_src.get("owner_principal_id", "") or "").strip()
        item_priv = bool(meta_src.get("private_to_principal", False))
        if item_priv and not is_admin and (not principal_id or item_owner != principal_id):
            unauthorized_excluded += 1
            continue
        if (
            item_owner
            and acl.startswith("principal:")
            and not is_admin
            and item_owner != principal_id
        ):
            unauthorized_excluded += 1
            continue
        text = str(raw_content).strip()
        if not text:
            continue
        total_bytes += len(text.encode("utf-8"))
        if total_bytes > max_total_bytes:
            return _aborted("evidence_byte_limit_exceeded")

        kind = str(item.get("kind", "fact") or "fact")
        lineage_id = str(meta_src.get("doc_lineage", "") or "").strip()
        entity_key = str(meta_src.get("entity_id", "") or "").strip().lower()
        attribute_key = str(meta_src.get("attribute", "") or "").strip().lower()
        raw_ver = meta_src.get("version", 0)
        version = (
            int(raw_ver)
            if isinstance(raw_ver, int) and not isinstance(raw_ver, bool) and raw_ver >= 0
            else 0
        )
        raw_status = str(meta_src.get("evidence_status", "current") or "current").strip().lower()
        if raw_status not in _VALID_LIFECYCLE_STATUSES:
            # Fail closed on malformed/unrecognized lifecycle status (R12/R13).
            unauthorized_excluded += 1
            continue
        ev_status = raw_status

        for sent in _SENT_SPLIT_RE.split(text):
            s_clean = sent.strip()
            if not s_clean:
                continue
            if len(raw_spans) >= max_spans:
                return _aborted("evidence_span_limit_exceeded")
            tainted = _is_tainted(s_clean)
            if tainted:
                tainted_blocked += 1
            claim = extract_typed_claim(s_clean)
            temporal = extract_temporal_markers(s_clean)
            norms = _extract_normalized_measurements(s_clean)
            raw_spans.append(
                EphemeralSpan(
                    source_id=src_id,
                    text=s_clean,
                    kind=kind,
                    lineage_id=lineage_id,
                    entity_key=entity_key,
                    attribute_key=attribute_key,
                    version=version,
                    evidence_status=ev_status,
                    tainted=tainted,
                    claim=claim,
                    temporal=temporal,
                    normalized_measurements=norms,
                    authoritative=item_authoritative,
                )
            )

    clean_spans = [sp for sp in raw_spans if not sp.tainted]
    if not clean_spans:
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.80,
            confidence_kind="heuristic",
            provenance_kind="abstained",
            reason_code="no_authorized_evidence",
            steps_executed=steps,
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
        )

    # R13: Lineage/entity/attribute-scoped supersession — NEVER reactivates superseded evidence!
    active_spans, superseded_dropped = _apply_lineage_version_filter(clean_spans)
    if not active_spans:
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.82,
            confidence_kind="heuristic",
            provenance_kind="abstained",
            reason_code="superseded_or_revoked_only_no_current_evidence",
            steps_executed=steps,
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
            superseded_spans_dropped=superseded_dropped,
        )

    q_tokens = _tokenize(query)
    q_raw = _tokenize_raw(query)
    eff_q = q_tokens if q_tokens else q_raw

    # R15: Safe bounded AST literal function evaluation with full budget checks.
    code_res = _try_safe_code_eval(query, active_spans, step_hook=_step_hook)
    if code_res is not None:
        ans, src_or_reason, aborted_ast = code_res
        b = _check_budget()
        if b is not None:
            return b
        if aborted_ast:
            return EphemeralGroundResult(
                answer_text="",
                cited_source_ids=[],
                is_known=False,
                abstained=True,
                partial_aborted=True,
                confidence=0.0,
                confidence_kind="heuristic",
                provenance_kind="budget_exceeded",
                reason_code=src_or_reason,
                steps_executed=steps + 1,
                tainted_spans_blocked=tainted_blocked,
                unauthorized_spans_excluded=unauthorized_excluded,
                superseded_spans_dropped=superseded_dropped,
            )
        steps += 1
        b = _check_budget()
        if b is not None:
            return b
        return EphemeralGroundResult(
            answer_text=ans,
            cited_source_ids=[src_or_reason],
            is_known=True,
            confidence=0.95,
            confidence_kind="heuristic",
            provenance_kind="inferred_conclusion",
            reason_code="safe_ast_eval",
            steps_executed=steps,
            derivation=[f"ast_eval({src_or_reason})"],
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
            superseded_spans_dropped=superseded_dropped,
        )

    # Causal vs observational-only guard (strips negated "no/without intervention").
    if any(m in q_low for m in _CAUSAL_QUERY_MARKERS):

        def _has_real_interv(txt: str) -> bool:
            low = txt.lower().replace("no intervention", "").replace("without intervention", "")
            return any(im in low for im in _INTERVENTION_MARKERS)

        has_obs = any(
            any(om in sp.text.lower() for om in _OBSERVATIONAL_MARKERS) for sp in active_spans
        )
        has_int = any(_has_real_interv(sp.text) for sp in active_spans)
        if has_obs and not has_int:
            return EphemeralGroundResult(
                answer_text="",
                cited_source_ids=[],
                is_known=False,
                abstained=True,
                confidence=0.82,
                confidence_kind="heuristic",
                provenance_kind="abstained",
                reason_code="observational_only_insufficient_for_causality",
                steps_executed=steps + 1,
                tainted_spans_blocked=tainted_blocked,
                unauthorized_spans_excluded=unauthorized_excluded,
                superseded_spans_dropped=superseded_dropped,
            )

    # R14: Typed SPO contradiction detection (BOTH within same source AND across sources!).
    for i in range(len(active_spans)):
        for j in range(i + 1, len(active_spans)):
            steps += 1
            b = _check_budget()
            if b is not None:
                return b
            reason = _claims_contradict(active_spans[i], active_spans[j], q_tokens)
            if reason is not None:
                c_ids = sorted({active_spans[i].source_id, active_spans[j].source_id})
                return EphemeralGroundResult(
                    answer_text="",
                    cited_source_ids=c_ids,
                    is_known=False,
                    is_contradicted=True,
                    abstained=True,
                    confidence=0.82,
                    confidence_kind="heuristic",
                    provenance_kind="conflicted",
                    reason_code=f"contradictory_evidence:{reason}",
                    steps_executed=steps,
                    derivation=[f"conflict({','.join(c_ids)}):{reason}"],
                    tainted_spans_blocked=tainted_blocked,
                    unauthorized_spans_excluded=unauthorized_excluded,
                    superseded_spans_dropped=superseded_dropped,
                )

    # R11: Authoritative HCIR DeductionOperator & ContradictionOperator over throwaway graph.
    (
        hcir_conflict,
        hcir_c_ids,
        hcir_c_detail,
        deduced_srcs,
        deduced_ans,
        hcir_derivs,
        op_aborted,
    ) = _run_ephemeral_hcir_operators(active_spans, query, tenant_id, step_hook=_step_hook)
    if op_aborted:
        b = _check_budget()
        return b if b is not None else _aborted("step_budget_exceeded")
    steps += 1
    b = _check_budget()
    if b is not None:
        return b
    if hcir_conflict:
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=hcir_c_ids,
            is_known=False,
            is_contradicted=True,
            abstained=True,
            confidence=0.82,
            confidence_kind="heuristic",
            provenance_kind="conflicted",
            reason_code=f"hcir_operator_contradiction:{hcir_c_detail}",
            steps_executed=steps,
            derivation=hcir_derivs or [f"ContradictionOperator({','.join(hcir_c_ids)})"],
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
            superseded_spans_dropped=superseded_dropped,
        )

    # Return authoritative DeductionOperator conclusion (zero duplicate BFS inference!).
    if deduced_srcs and deduced_ans:
        steps += 1
        b = _check_budget()
        if b is not None:
            return b
        return EphemeralGroundResult(
            answer_text=deduced_ans,
            cited_source_ids=deduced_srcs,
            is_known=True,
            confidence=round(max(0.65, 0.92 - 0.05 * max(0, len(deduced_srcs) - 1)), 4),
            confidence_kind="heuristic",
            provenance_kind="inferred_conclusion",
            reason_code="deductive_operator_verified",
            steps_executed=steps,
            derivation=hcir_derivs[:3],
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
            superseded_spans_dropped=superseded_dropped,
        )

    # R18: For explicit taxonomic "is <subj> (not)? a/an <obj>?" questions, NEVER fall through
    # to lexical span retrieval as "known" when DeductionOperator did not prove the relation!
    if _IS_A_QUERY_PATTERN.search(query):
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.80,
            confidence_kind="heuristic",
            provenance_kind="abstained",
            reason_code="taxonomic_relation_not_entailed",
            steps_executed=steps + 1,
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
            superseded_spans_dropped=superseded_dropped,
        )

    # R16 / R22: Grounded span retrieval with temporal, FULL attribute qualifier preservation
    # (never stripping meaningful qualifiers like maximum/minimum/rated/total/current!),
    # exact-entity & identifier checks.
    q_temporal = extract_temporal_markers(query)
    q_claim = extract_typed_claim(query)
    attr_m = _ATTR_OF_QUERY_RE.search(query)
    raw_attr_tokens = _tokenize(attr_m.group(1)) if attr_m else set()
    attr_words = [w.lower() for w in _TOKEN_RE.findall(attr_m.group(1))] if attr_m else []
    # Authoritative lifecycle qualifier: only leading "current <attr>" (e.g. "current torque limit")
    # may be satisfied by verified metadata evidence_status=="current" (R22).
    has_leading_current_qual = len(attr_words) >= 2 and attr_words[0] == "current"
    required_attr_tokens: set[str] = raw_attr_tokens
    required_entity_raw = attr_m.group(2).strip().lower() if attr_m else ""
    q_codes = re.findall(r"\b[A-Z]{2,}[-_][A-Z0-9-]*\d+\b", query)
    q_qual_entities = _qualified_entity_labels(query)
    # Any identifier containing '_' or digits (e.g. box_a, valve_1, node_x) must match verbatim.
    q_exact_ids = {
        tok.lower()
        for tok in _TOKEN_RE.findall(query)
        if ("_" in tok or any(ch.isdigit() for ch in tok)) and not tok.isdigit()
    }
    if required_entity_raw and (
        "_" in required_entity_raw or any(ch.isdigit() for ch in required_entity_raw)
    ):
        q_exact_ids.add(required_entity_raw)

    scored: list[tuple[float, float, EphemeralSpan]] = []
    for sp in active_spans:
        steps += 1
        b = _check_budget()
        if b is not None:
            return b
        if not _temporal_compatible(q_temporal, sp.temporal):
            continue
        sp_low = sp.text.lower()
        s_toks = _tokenize(sp.text) | _tokenize_raw(sp.text)
        # AGKI-013 / S01: Reject mismatched exact entity identifiers (e.g. box_a vs box_b).
        if required_entity_raw and not re.search(rf"\b{re.escape(required_entity_raw)}\b", sp_low):
            continue
        if q_exact_ids:
            # R22: ALL concrete query identifiers must match verbatim (never ANY single overlap!).
            sp_exact_ids = {
                tok.lower()
                for tok in _TOKEN_RE.findall(sp.text)
                if ("_" in tok or any(ch.isdigit() for ch in tok)) and not tok.isdigit()
            }
            # Allow structured key=value record spans that explicitly share >=2 query keys.
            kv_keys_here = {m.group(1).lower() for m in _KV_PAIR_RE.finditer(sp.text)}
            is_kv_match = len(kv_keys_here) >= 2 and len(eff_q & kv_keys_here) >= 2
            if not is_kv_match:
                if not q_exact_ids.issubset(sp_exact_ids):
                    continue
        # Reject mismatched qualified single-letter/digit entities ("Sensor A" vs "Sensor B").
        if q_qual_entities:
            sp_qual = _qualified_entity_labels(sp.text)
            if any(
                q_qual_entities[n] != sp_qual[n] for n in q_qual_entities.keys() & sp_qual.keys()
            ):
                continue
        if required_attr_tokens:
            eff_req_attr = set(required_attr_tokens)
            # Only authoritative current-version evidence may satisfy a leading "current" qualifier
            # via trusted lifecycle metadata instead of literal sentence text (R22).
            if has_leading_current_qual and sp.authoritative and sp.evidence_status == "current":
                eff_req_attr.discard("current")
            if eff_req_attr and not eff_req_attr.issubset(s_toks):
                continue
        if q_codes and not any(code.lower() in sp_low for code in q_codes):
            continue
        overlap = eff_q & s_toks
        if not overlap:
            continue
        cov = len(overlap) / max(1, len(eff_q))
        # Generic structured key=value record scoring: if a span defines >= 2 k=v keys
        # and the query explicitly names >= 2 of those keys, measure key-coverage cleanly.
        kv_keys = {m.group(1).lower() for m in _KV_PAIR_RE.finditer(sp.text)}
        if len(kv_keys) >= 2:
            kv_hits = len(eff_q & kv_keys)
            if kv_hits >= 2:
                cov = max(cov, kv_hits / len(kv_keys))
        bonus = (0.15 if sp.evidence_status == "current" else 0.0) + (0.05 * min(sp.version, 5))
        scored.append((cov + bonus, cov, sp))

    if not scored:
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.80,
            confidence_kind="heuristic",
            provenance_kind="abstained",
            reason_code="insufficient_evidence",
            steps_executed=steps + 1,
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
            superseded_spans_dropped=superseded_dropped,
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
            confidence_kind="heuristic",
            provenance_kind="abstained",
            reason_code="low_evidence_support",
            steps_executed=steps + 1,
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
            superseded_spans_dropped=superseded_dropped,
        )

    selected: list[EphemeralSpan] = [best_span]
    for sc, cov, sp in scored[1:2]:
        if sp.source_id != best_span.source_id and cov >= 0.50 and (best_score - sc) <= 0.10:
            selected.append(sp)

    cited = sorted({sp.source_id for sp in selected})
    answer_text = " ".join(sp.text for sp in selected)

    # R16: Verify candidate answer against the ORIGINAL QUESTION's semantic intent,
    # entity, predicate/relation, temporal context, and constraints (NEVER self-comparison!).
    _CANONICAL_RELATIONS = frozenset(
        {"has_property", "is_a", "causes", "equals", "contains", "has_value"}
    )
    q_entities = {
        t
        for t in (q_claim.subject_tokens | q_claim.tail_tokens | _tokenize(query))
        if t not in _STOPWORDS and len(t) >= 2
    }
    sel_toks = set().union(*(_tokenize(sp.text) | _tokenize_raw(sp.text) for sp in selected))
    sel_exact_ids = set().union(
        *(
            {
                tok.lower()
                for tok in _TOKEN_RE.findall(sp.text)
                if ("_" in tok or any(ch.isdigit() for ch in tok)) and not tok.isdigit()
            }
            for sp in selected
        )
    )
    is_kv_selected = all(
        len({m.group(1).lower() for m in _KV_PAIR_RE.finditer(sp.text)}) >= 2
        and len(eff_q & {m.group(1).lower() for m in _KV_PAIR_RE.finditer(sp.text)}) >= 2
        for sp in selected
    )
    entity_ok = (
        (not q_entities or bool(q_entities & sel_toks))
        and (is_kv_selected or not q_exact_ids or q_exact_ids.issubset(sel_exact_ids))
        and (
            not required_entity_raw
            or any(
                re.search(rf"\b{re.escape(required_entity_raw)}\b", sp.text.lower())
                for sp in selected
            )
        )
    )
    temporal_ok = all(_temporal_compatible(q_temporal, sp.temporal) for sp in selected)
    attr_ok = not required_attr_tokens or all(
        (
            (
                required_attr_tokens - {"current"}
                if has_leading_current_qual and sp.authoritative and sp.evidence_status == "current"
                else required_attr_tokens
            ).issubset(_tokenize(sp.text) | _tokenize_raw(sp.text))
        )
        for sp in selected
    )
    codes_ok = (not q_codes) or all(
        any(code.lower() in sp.text.lower() for sp in selected) for code in q_codes
    )
    # Only honor canonical ASCII relation tags (never accidental non-ASCII noun splits).
    is_where_q = q_low.startswith("where ") or " where " in q_low
    rel_ok = False
    for sp in selected:
        s_rel = sp.claim.relation
        is_canon_s = s_rel.startswith("located:") or s_rel in _CANONICAL_RELATIONS
        if not is_canon_s:
            continue
        if is_where_q and s_rel.startswith("located:"):
            rel_ok = True
            break
        q_rel = q_claim.relation
        is_canon_q = q_rel.startswith("located:") or q_rel in _CANONICAL_RELATIONS
        if is_canon_q and _relations_compatible(q_rel, s_rel)[0]:
            rel_ok = True
            break
    # R16 + R17 + R22: Only classify as "verified_claim" when ALL selected spans are authoritative
    # (server-bound trusted_metadata + content_digest) AND question-level exact entity, temporal,
    # constraint & canonical predicate/relation (or explicit attribute) checks ALL pass!
    all_authoritative = all(sp.authoritative for sp in selected)
    eff_tier = "authoritative" if all_authoritative else "unverified_user"
    predicate_ok = rel_ok or (bool(required_attr_tokens) and attr_ok)
    if all_authoritative and (not entity_ok or not temporal_ok or not attr_ok or not codes_ok):
        return EphemeralGroundResult(
            answer_text="",
            cited_source_ids=[],
            is_known=False,
            abstained=True,
            confidence=0.78,
            confidence_kind="heuristic",
            provenance_kind="abstained",
            reason_code="claim_not_entailed",
            steps_executed=steps + 1,
            tainted_spans_blocked=tainted_blocked,
            unauthorized_spans_excluded=unauthorized_excluded,
            superseded_spans_dropped=superseded_dropped,
        )
    if all_authoritative and entity_ok and temporal_ok and attr_ok and codes_ok and predicate_ok:
        prov_kind = "verified_claim"
    else:
        prov_kind = "retrieved_evidence"

    # R15: Final budget/cancellation check immediately before emitting any known answer!
    steps += 1
    b = _check_budget()
    if b is not None:
        return b

    conf = round(min(0.92, max(0.45, 0.45 + 0.45 * best_cov)), 4)
    return EphemeralGroundResult(
        answer_text=answer_text,
        cited_source_ids=cited,
        is_known=True,
        confidence=conf,
        confidence_kind="heuristic",
        provenance_kind=prov_kind,
        evidence_tier=eff_tier,
        reason_code="grounded_ephemeral_span",
        steps_executed=steps,
        derivation=[
            f"{prov_kind}({','.join(cited)}) tier={eff_tier} entity={entity_ok} rel={rel_ok} "
            f"temporal={temporal_ok} cov={best_cov:.2f}"
        ],
        tainted_spans_blocked=tainted_blocked,
        unauthorized_spans_excluded=unauthorized_excluded,
        superseded_spans_dropped=superseded_dropped,
    )
