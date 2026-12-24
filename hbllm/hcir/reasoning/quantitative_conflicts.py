"""Domain-Independent Quantitative Normalization, Temporal Validity & 4-Way Conflict Semantics.

Implements Phase 2D for HBLLM Evidence without any domain-specific schemas or LLM calls:
- Layer-0 unit normalization & interval compatibility (Rust ``hbllm_knowledge_graph`` ALU
  with exact pure-Python parity fallback).
- Universal quantitative claim extraction (point values, ``>=``/``<=`` bounds, ranges,
  tolerances, change-transition ``from X to Y`` phrases, and universal scope qualifiers).
- 4-way epistemic conflict taxonomy:
  1. ``GENUINE_CONTRADICTION``
  2. ``LEGITIMATE_SUPERSESSION``
  3. ``STALE_REFERENCE_CONFLICT``
  4. ``SCOPED_DIFFERENCE``
- Partial amendment support via ``DocumentManifest.amended_clauses``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum

from hbllm.hcir.reasoning.contradiction_utils import detect_structural_contradiction
from hbllm.hcir.stores.claim_store import IClaimStore, IndexedClaimRecord
from hbllm.hcir.stores.span_store import (
    ApprovalStatus,
    DocumentManifest,
    ISpanStore,
    is_manifest_effective_at,
)

try:
    from hbllm_knowledge_graph import (  # type: ignore[import-not-found]
        dimensions_compatible as _rust_dimensions_compatible,
    )
    from hbllm_knowledge_graph import (
        find_incompatible_claim_pairs as _rust_find_incompatible_claim_pairs,
    )
    from hbllm_knowledge_graph import (
        intervals_compatible as _rust_intervals_compatible,
    )
    from hbllm_knowledge_graph import (
        normalize_quantity as _rust_normalize_quantity,
    )
except (ImportError, AttributeError):
    _rust_normalize_quantity = None
    _rust_dimensions_compatible = None
    _rust_intervals_compatible = None
    _rust_find_incompatible_claim_pairs = None


class ConflictClassification(StrEnum):
    """Domain-independent conflict, revision, and indeterminate taxonomy."""

    GENUINE_CONTRADICTION = "genuine_contradiction"
    LEGITIMATE_SUPERSESSION = "legitimate_supersession"
    STALE_REFERENCE_CONFLICT = "stale_reference_conflict"
    SCOPED_DIFFERENCE = "scoped_difference"
    INDETERMINATE = "indeterminate"


@dataclass(frozen=True)
class AcceptanceTolerancePolicy:
    """Explicit domain/plugin-supplied acceptance tolerances separate from exact math ALU."""

    default_rel_tol: float = 1e-6
    default_abs_tol: float = 0.0
    per_unit_rel_tol: Mapping[str, float] = field(default_factory=dict)
    per_unit_abs_tol: Mapping[str, float] = field(default_factory=dict)

    def tolerances_for(self, canonical_unit: str) -> tuple[float, float]:
        """Return ``(rel_tol, abs_tol)`` for *canonical_unit*."""
        return (
            float(self.per_unit_rel_tol.get(canonical_unit, self.default_rel_tol)),
            float(self.per_unit_abs_tol.get(canonical_unit, self.default_abs_tol)),
        )


# ── Pure-Python ALU Parity Fallback ──────────────────────────────────────────

_UNIT_SCALE: dict[str, tuple[float, str]] = {
    # Length -> m
    "mm": (0.001, "m"),
    "millimeter": (0.001, "m"),
    "millimeters": (0.001, "m"),
    "millimetre": (0.001, "m"),
    "millimetres": (0.001, "m"),
    "cm": (0.01, "m"),
    "centimeter": (0.01, "m"),
    "centimeters": (0.01, "m"),
    "centimetre": (0.01, "m"),
    "centimetres": (0.01, "m"),
    "m": (1.0, "m"),
    "meter": (1.0, "m"),
    "meters": (1.0, "m"),
    "metre": (1.0, "m"),
    "metres": (1.0, "m"),
    "km": (1000.0, "m"),
    "kilometer": (1000.0, "m"),
    "kilometers": (1000.0, "m"),
    "kilometre": (1000.0, "m"),
    "kilometres": (1000.0, "m"),
    "in": (0.0254, "m"),
    "inch": (0.0254, "m"),
    "inches": (0.0254, "m"),
    "ft": (0.3048, "m"),
    "foot": (0.3048, "m"),
    "feet": (0.3048, "m"),
    # Pressure / Stress -> pa
    "pa": (1.0, "pa"),
    "pascal": (1.0, "pa"),
    "pascals": (1.0, "pa"),
    "kpa": (1_000.0, "pa"),
    "mpa": (1_000_000.0, "pa"),
    "gpa": (1_000_000_000.0, "pa"),
    "psi": (6894.757293168361, "pa"),
    "ksi": (6_894_757.293168361, "pa"),
    "bar": (100_000.0, "pa"),
    # Mass -> kg
    "mg": (1e-6, "kg"),
    "g": (0.001, "kg"),
    "gram": (0.001, "kg"),
    "grams": (0.001, "kg"),
    "kg": (1.0, "kg"),
    "kilogram": (1.0, "kg"),
    "kilograms": (1.0, "kg"),
    "t": (1000.0, "kg"),
    "tonne": (1000.0, "kg"),
    "tonnes": (1000.0, "kg"),
    "lb": (0.45359237, "kg"),
    "lbs": (0.45359237, "kg"),
    "pound": (0.45359237, "kg"),
    "pounds": (0.45359237, "kg"),
    "oz": (0.028349523125, "kg"),
    "ounce": (0.028349523125, "kg"),
    "ounces": (0.028349523125, "kg"),
    # Duration -> s
    "ms": (0.001, "s"),
    "millisecond": (0.001, "s"),
    "milliseconds": (0.001, "s"),
    "s": (1.0, "s"),
    "sec": (1.0, "s"),
    "secs": (1.0, "s"),
    "second": (1.0, "s"),
    "seconds": (1.0, "s"),
    "min": (60.0, "s"),
    "mins": (60.0, "s"),
    "minute": (60.0, "s"),
    "minutes": (60.0, "s"),
    "h": (3600.0, "s"),
    "hr": (3600.0, "s"),
    "hrs": (3600.0, "s"),
    "hour": (3600.0, "s"),
    "hours": (3600.0, "s"),
    "d": (86400.0, "s"),
    "day": (86400.0, "s"),
    "days": (86400.0, "s"),
    "wk": (604800.0, "s"),
    "wks": (604800.0, "s"),
    "week": (604800.0, "s"),
    "weeks": (604800.0, "s"),
    # Data size -> B (IEC 1024)
    "b": (1.0, "B"),
    "byte": (1.0, "B"),
    "bytes": (1.0, "B"),
    "kb": (1024.0, "B"),
    "kib": (1024.0, "B"),
    "mb": (1024.0 * 1024.0, "B"),
    "mib": (1024.0 * 1024.0, "B"),
    "gb": (1024.0**3, "B"),
    "gib": (1024.0**3, "B"),
    "tb": (1024.0**4, "B"),
    "tib": (1024.0**4, "B"),
    # Rate -> rate_hz
    "req/s": (1.0, "rate_hz"),
    "rps": (1.0, "rate_hz"),
    "ops/s": (1.0, "rate_hz"),
    "hz": (1.0, "rate_hz"),
    # Thermal resistance & ratio
    "r_value": (1.0, "r_value"),
    "r-value": (1.0, "r_value"),
    "%": (0.01, "ratio"),
    "percent": (0.01, "ratio"),
    "pct": (0.01, "ratio"),
}


def _py_normalize_quantity(value: float, unit: str) -> tuple[float, str] | None:
    if not math.isfinite(value):
        return None
    u = unit.strip().lower()
    if u in ("k", "kelvin"):
        return (value, "K")
    if u in ("c", "°c", "celsius"):
        return (value + 273.15, "K")
    if u in ("f", "°f", "fahrenheit"):
        return ((value - 32.0) * (5.0 / 9.0) + 273.15, "K")
    entry = _UNIT_SCALE.get(u)
    if entry is None:
        return None
    factor, canon = entry
    return (value * factor, canon)


def _approx_equal(a: float, b: float, rel_tol: float, abs_tol: float = 0.0) -> bool:
    scale = max(abs(a), abs(b), 1e-12)
    bound = max(max(abs_tol, 0.0), max(rel_tol, 1e-12) * scale)
    return abs(a - b) <= bound


def _py_dimensions_compatible(unit_a: str, unit_b: str) -> bool:
    na = _py_normalize_quantity(1.0, unit_a)
    nb = _py_normalize_quantity(1.0, unit_b)
    return na is not None and nb is not None and na[1] == nb[1]


def _py_intervals_compatible(
    op_a: str,
    lo_a: float,
    hi_a: float,
    op_b: str,
    lo_b: float,
    hi_b: float,
    rel_tol: float = 1e-6,
    abs_tol: float = 0.0,
) -> bool:
    if not all(math.isfinite(x) for x in (lo_a, hi_a, lo_b, hi_b)):
        return False
    oa = op_a.strip().lower()
    ob = op_b.strip().lower()
    a_lo, a_hi = (lo_a, hi_a) if lo_a <= hi_a else (hi_a, lo_a)
    b_lo, b_hi = (lo_b, hi_b) if lo_b <= hi_b else (hi_b, lo_b)
    r_tol = max(rel_tol, 1e-12)
    a_tol = max(abs_tol, 0.0)

    if oa == "eq" and ob == "eq":
        return _approx_equal(a_lo, b_lo, r_tol, a_tol)
    if oa in ("gte", "gt") and ob in ("gte", "gt"):
        return _approx_equal(a_lo, b_lo, r_tol, a_tol)
    if oa in ("lte", "lt") and ob in ("lte", "lt"):
        return _approx_equal(a_hi, b_hi, r_tol, a_tol)
    if oa in ("gte", "gt") and ob in ("lte", "lt"):
        return (
            a_lo <= b_hi and _approx_equal(a_lo, b_hi, r_tol, a_tol) and oa == "gte" and ob == "lte"
        )
    if oa in ("lte", "lt") and ob in ("gte", "gt"):
        return (
            b_lo <= a_hi and _approx_equal(b_lo, a_hi, r_tol, a_tol) and ob == "gte" and oa == "lte"
        )

    if oa == "gte" and ob in ("eq", "range", "tolerance"):
        return (
            _approx_equal(a_lo, b_lo, r_tol, a_tol)
            if ob == "eq"
            else (b_hi >= a_lo or _approx_equal(b_hi, a_lo, r_tol, a_tol))
        )
    if ob == "gte" and oa in ("eq", "range", "tolerance"):
        return (
            _approx_equal(b_lo, a_lo, r_tol, a_tol)
            if oa == "eq"
            else (a_hi >= b_lo or _approx_equal(a_hi, b_lo, r_tol, a_tol))
        )
    if oa == "gt" and ob in ("eq", "range", "tolerance"):
        return b_hi > a_lo
    if ob == "gt" and oa in ("eq", "range", "tolerance"):
        return a_hi > b_lo

    if oa == "lte" and ob in ("eq", "range", "tolerance"):
        return (
            _approx_equal(a_hi, b_hi, r_tol, a_tol)
            if ob == "eq"
            else (b_lo <= a_hi or _approx_equal(b_lo, a_hi, r_tol, a_tol))
        )
    if ob == "lte" and oa in ("eq", "range", "tolerance"):
        return (
            _approx_equal(b_hi, a_hi, r_tol, a_tol)
            if oa == "eq"
            else (a_lo <= b_hi or _approx_equal(a_lo, b_hi, r_tol, a_tol))
        )
    if oa == "lt" and ob in ("eq", "range", "tolerance"):
        return b_lo < a_hi
    if ob == "lt" and oa in ("eq", "range", "tolerance"):
        return a_lo < b_hi

    max_lo = max(a_lo, b_lo)
    min_hi = min(a_hi, b_hi)
    return max_lo <= min_hi or _approx_equal(max_lo, min_hi, r_tol, a_tol)


def _py_find_incompatible_claim_pairs(
    operators: Sequence[str],
    lows: Sequence[float],
    highs: Sequence[float],
    token_sets: Sequence[Sequence[str]],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 0.0,
    min_shared_tokens: int = 2,
) -> list[tuple[int, int]]:
    """Pure-Python inverted-index fallback mirroring Rust ``find_incompatible_claim_pairs``."""
    n = min(len(operators), len(lows), len(highs), len(token_sets))
    if n < 2:
        return []
    if min_shared_tokens <= 0:
        return [
            (i, j)
            for i in range(n)
            for j in range(i + 1, n)
            if not intervals_compatible(
                operators[i],
                lows[i],
                highs[i],
                operators[j],
                lows[j],
                highs[j],
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            )
        ]

    postings: dict[str, list[int]] = {}
    claim_toks: list[tuple[str, ...]] = []
    for idx in range(n):
        uniq = tuple(dict.fromkeys(token_sets[idx]))
        claim_toks.append(uniq)
        for tok in uniq:
            postings.setdefault(tok, []).append(idx)

    out: list[tuple[int, int]] = []
    for i in range(n):
        counts: dict[int, int] = {}
        cands: list[int] = []
        for tok in claim_toks[i]:
            for j in postings[tok]:
                if j <= i:
                    continue
                cnt = counts.get(j, 0) + 1
                counts[j] = cnt
                if cnt == min_shared_tokens:
                    cands.append(j)
        cands.sort()
        for j in cands:
            if not intervals_compatible(
                operators[i],
                lows[i],
                highs[i],
                operators[j],
                lows[j],
                highs[j],
                rel_tol=rel_tol,
                abs_tol=abs_tol,
            ):
                out.append((i, j))
    return out


def find_incompatible_claim_pairs(
    operators: Sequence[str],
    lows: Sequence[float],
    highs: Sequence[float],
    token_sets: Sequence[Sequence[str]],
    *,
    rel_tol: float = 1e-6,
    abs_tol: float = 0.0,
    min_shared_tokens: int = 2,
) -> list[tuple[int, int]]:
    """Find ordered ``(i, j)`` pairs sharing subject tokens with incompatible intervals."""
    if _rust_find_incompatible_claim_pairs is not None:
        return [
            (int(i), int(j))
            for i, j in _rust_find_incompatible_claim_pairs(
                list(operators),
                [float(x) for x in lows],
                [float(x) for x in highs],
                [list(ts) for ts in token_sets],
                float(rel_tol),
                float(abs_tol),
                int(min_shared_tokens),
            )
        ]
    return _py_find_incompatible_claim_pairs(
        operators,
        lows,
        highs,
        token_sets,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        min_shared_tokens=min_shared_tokens,
    )


def normalize_quantity(
    value: float, unit: str, *, use_native: bool = True
) -> tuple[float, str] | None:
    """Normalize *(value, unit)* into canonical SI/binary units via Rust ALU or Python fallback."""
    if use_native and _rust_normalize_quantity is not None:
        res = _rust_normalize_quantity(float(value), str(unit))
        return (float(res[0]), str(res[1])) if res is not None else None
    return _py_normalize_quantity(float(value), str(unit))


def dimensions_compatible(unit_a: str, unit_b: str, *, use_native: bool = True) -> bool:
    """Return True when *unit_a* and *unit_b* share the same canonical physical dimension."""
    if use_native and _rust_dimensions_compatible is not None:
        return bool(_rust_dimensions_compatible(str(unit_a), str(unit_b)))
    return _py_dimensions_compatible(str(unit_a), str(unit_b))


def intervals_compatible(
    op_a: str,
    lo_a: float,
    hi_a: float,
    op_b: str,
    lo_b: float,
    hi_b: float,
    rel_tol: float = 1e-6,
    abs_tol: float = 0.0,
    *,
    use_native: bool = True,
) -> bool:
    """Check whether two canonical intervals are compatible via Rust ALU or Python fallback."""
    if use_native and _rust_intervals_compatible is not None:
        return bool(
            _rust_intervals_compatible(
                str(op_a),
                float(lo_a),
                float(hi_a),
                str(op_b),
                float(lo_b),
                float(hi_b),
                float(rel_tol),
                float(abs_tol),
            )
        )
    return _py_intervals_compatible(op_a, lo_a, hi_a, op_b, lo_b, hi_b, rel_tol, abs_tol)


# ── Universal Quantitative Claim Extraction ──────────────────────────────────

_UNIT_ALT = (
    r"mm|millimet(?:er|re)s?|cm|centimet(?:er|re)s?|km|kilomet(?:er|re)s?|"
    r"inches|inch|in|feet|foot|ft|m|met(?:er|re)s?|"
    r"mpa|kpa|gpa|pa|pascals?|psi|ksi|bar|"
    r"mg|kg|kilograms?|tonnes?|grams?|g|lbs|lb|pounds?|oz|ounces?|"
    r"ms|milliseconds?|secs?|seconds?|mins?|minutes?|hrs?|hours?|days?|wks?|weeks?|h|d|s|"
    r"kib|kb|mib|mb|gib|gb|tib|tb|bytes?|b|"
    r"req/s|rps|ops/s|hz|°c|°f|kelvin|celsius|fahrenheit|percent|pct|%"
)

_FROM_TO_RE = re.compile(
    rf"\bfrom\s+(\d+(?:\.\d+)?)\s*({_UNIT_ALT})\s+to\s+(\d+(?:\.\d+)?)\s*({_UNIT_ALT})\b",
    re.IGNORECASE,
)
_TOLERANCE_RE = re.compile(
    rf"\b(\d+(?:\.\d+)?)\s*(?:\+/-|±)\s*(\d+(?:\.\d+)?)\s*({_UNIT_ALT})\b",
    re.IGNORECASE,
)
_RANGE_RE = re.compile(
    rf"\b(\d+(?:\.\d+)?)\s*(?:to|-)\s*(\d+(?:\.\d+)?)\s*({_UNIT_ALT})\b",
    re.IGNORECASE,
)
_R_VALUE_RE = re.compile(r"\bR-(\d+(?:\.\d+)?)\b")
_QTY_RE = re.compile(
    rf"(?P<op>>=|<=|>|<)?\s*(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>{_UNIT_ALT})(?![A-Za-z0-9_/])",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_CLAUSE_NUM_RE = re.compile(
    r"\b(?:Section|Clause|Article|Note|Hold\s+Point|HP)\s+([A-Za-z0-9.\-]+)",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_\-]{1,}")

_GENERIC_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "across",
        "all",
        "any",
        "must",
        "shall",
        "should",
        "may",
        "can",
        "will",
        "not",
        "are",
        "is",
        "was",
        "were",
        "been",
        "being",
        "have",
        "has",
        "had",
        "require",
        "requires",
        "required",
        "maintain",
        "maintains",
        "enforce",
        "enforces",
        "enforced",
        "specify",
        "specifies",
        "specified",
        "achieve",
        "achieves",
        "allow",
        "allows",
        "provide",
        "provides",
        "model",
        "models",
        "remain",
        "remains",
        "unchanged",
        "updated",
        "latest",
        "approved",
        "active",
        "status",
        "superseded",
        "amends",
        "supersedes",
        "section",
        "clause",
        "article",
        "note",
        "policy",
        "spec",
        "specification",
        "document",
        "report",
        "minimum",
        "maximum",
        "least",
        "most",
        "before",
        "after",
        "under",
        "over",
        "per",
        "use",
        "using",
        "based",
        "reduces",
        "upgrades",
        "changes",
        "new",
        "old",
        "period",
        "limit",
        "limits",
    }
)

_OPPOSING_SCOPE_AXES: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (
        frozenset({"production", "prod"}),
        frozenset({"staging", "stage", "development", "dev", "test"}),
    ),
    (
        frozenset({"exterior", "external", "outdoor", "outer"}),
        frozenset({"interior", "internal", "indoor", "inner"}),
    ),
    (frozenset({"primary"}), frozenset({"secondary", "backup"})),
    (frozenset({"upstream"}), frozenset({"downstream"})),
)


@dataclass(frozen=True)
class QuantitativeClaim:
    """Normalized quantitative or policy assertion extracted from an out-of-core span."""

    claim_id: str
    doc_id: str
    revision_id: str
    doc_lineage_id: str
    span_id: str
    section_path: tuple[str, ...]
    clause_ref: str | None
    subject_tokens: frozenset[str]
    scope_qualifiers: frozenset[str]
    operator: str
    value_low: float
    value_high: float
    unit: str
    canonical_low: float
    canonical_high: float
    canonical_unit: str
    polarity: int
    raw_text: str
    sentence_index: int
    effective_from: str | None
    effective_until: str | None
    approval_status: ApprovalStatus


@dataclass(frozen=True)
class ClassifiedConflict:
    """Domain-independent 4-way classified finding between two document claims."""

    conflict_id: str
    conflict_class: ConflictClassification
    doc_a: str
    doc_b: str
    span_a: str
    span_b: str
    claim_a_text: str
    claim_b_text: str
    canonical_unit: str
    value_a_canonical: tuple[float, float]
    value_b_canonical: tuple[float, float]
    lineage_explanation: str
    reasoning_path: tuple[tuple[str, str, str], ...]
    requires_human_review: bool


def _infer_operator(prefix: str, explicit_sym: str | None) -> str:
    if explicit_sym:
        return {">=": "gte", "<=": "lte", ">": "gt", "<": "lt"}.get(explicit_sym, "eq")
    low = prefix.lower()
    if any(k in low for k in ("at least", "minimum", "min ", "no less than", "not less than")):
        return "gte"
    if any(
        k in low
        for k in (
            "at most",
            "maximum",
            "max ",
            "no more than",
            "caps at",
            "purges",
            "purge",
            "rejects larger",
        )
    ):
        return "lte"
    if any(k in low for k in ("greater than", "more than", "exceeds")):
        return "gt"
    if any(k in low for k in ("less than", "fewer than")):
        return "lt"
    return "eq"


def _extract_subject_and_scope(
    sentence: str,
    heading_text: str,
    doc_ids_in_collection: frozenset[str],
) -> tuple[frozenset[str], frozenset[str]]:
    tokens: set[str] = set()
    scopes: set[str] = set()
    doc_ids_lower = {d.lower() for d in doc_ids_in_collection}

    def _collect(text: str, *, include_subjects: bool) -> None:
        for m in _WORD_RE.finditer(text):
            raw_tok = m.group(0).lower().strip("-_")
            if len(raw_tok) < 2 or raw_tok in doc_ids_lower:
                continue
            parts = [raw_tok]
            if "-" in raw_tok:
                parts.extend(p for p in raw_tok.split("-") if len(p) >= 2)
            for tok in parts:
                if tok in _GENERIC_STOPWORDS:
                    continue
                for grp_a, grp_b in _OPPOSING_SCOPE_AXES:
                    if tok in grp_a or tok in grp_b:
                        scopes.add(tok)
                if include_subjects:
                    if tok.endswith("s") and len(tok) > 4 and not tok.endswith("ss"):
                        tokens.add(tok[:-1])
                    tokens.add(tok)

    _collect(sentence, include_subjects=True)
    # Use heading text for scope context, and only for subjects when sentence is sparse
    _collect(heading_text, include_subjects=(len(tokens) < 3))
    return frozenset(tokens), frozenset(scopes)


def _extract_clause_ref(sentence: str, section_path: tuple[str, ...]) -> str | None:
    for text in (sentence, " ".join(section_path)):
        m = _CLAUSE_NUM_RE.search(text)
        if m:
            return m.group(1).strip().rstrip(".,;:")
    return None


def _is_header_metadata_line(line: str) -> bool:
    stripped = line.strip().lower()
    return stripped.startswith(
        (
            "- **status:**",
            "- **effective from:**",
            "- **effective until:**",
            "- **discipline:**",
            "- **service owner:**",
            "- **references:**",
            "- **dependencies:**",
        )
    )


def extract_quantitative_claims_from_text(
    text: str,
    *,
    manifest: DocumentManifest,
    span_id: str,
    base_section_path: tuple[str, ...] = (),
    doc_ids_in_collection: frozenset[str] = frozenset(),
) -> list[QuantitativeClaim]:
    """Extract normalized quantitative claims deterministically from span *text*."""
    claims: list[QuantitativeClaim] = []
    sec_stack = list(base_section_path)
    sent_idx = 0

    for raw_line in text.splitlines():
        hm = _HEADING_RE.match(raw_line)
        if hm:
            lvl = len(hm.group(1))
            sec_stack = [*sec_stack[: max(0, lvl - 1)], hm.group(2).strip()]
            continue
        if _is_header_metadata_line(raw_line) or not raw_line.strip():
            continue

        heading_str = " ".join(sec_stack)
        for sent in _SENT_SPLIT_RE.split(raw_line.strip()):
            sent_clean = sent.strip()
            if not sent_clean:
                continue
            sent_idx += 1
            cur_sec = tuple(sec_stack)
            clause_ref = _extract_clause_ref(sent_clean, cur_sec)
            subj_toks, scope_toks = _extract_subject_and_scope(
                sent_clean, heading_str, doc_ids_in_collection
            )

            covered_ranges: list[tuple[int, int]] = []

            def _is_covered(start: int, end: int) -> bool:
                return any(s <= start and end <= e for s, e in covered_ranges)

            def _add_claim(
                op: str,
                lo_raw: float,
                hi_raw: float,
                unit_raw: str,
                match_start: int,
                match_end: int,
            ) -> None:
                c_lo_res = normalize_quantity(lo_raw, unit_raw)
                c_hi_res = normalize_quantity(hi_raw, unit_raw)
                if c_lo_res is None or c_hi_res is None:
                    return
                covered_ranges.append((match_start, match_end))
                c_lo, c_unit = c_lo_res
                c_hi, _ = c_hi_res
                if c_lo > c_hi:
                    c_lo, c_hi = c_hi, c_lo
                digest = hashlib.sha256(
                    f"{manifest.doc_id}|{span_id}|{sent_idx}|{match_start}|{op}|{c_lo}|{c_hi}|{c_unit}".encode()
                ).hexdigest()[:16]
                claims.append(
                    QuantitativeClaim(
                        claim_id=f"qc_{digest}",
                        doc_id=manifest.doc_id,
                        revision_id=manifest.revision_id,
                        doc_lineage_id=manifest.effective_lineage_id,
                        span_id=span_id,
                        section_path=cur_sec,
                        clause_ref=clause_ref,
                        subject_tokens=subj_toks,
                        scope_qualifiers=scope_toks,
                        operator=op,
                        value_low=lo_raw,
                        value_high=hi_raw,
                        unit=unit_raw,
                        canonical_low=c_lo,
                        canonical_high=c_hi,
                        canonical_unit=c_unit,
                        polarity=1,
                        raw_text=sent_clean,
                        sentence_index=sent_idx,
                        effective_from=manifest.effective_from,
                        effective_until=manifest.effective_until,
                        approval_status=manifest.approval_status,
                    )
                )

            # 1. Transition phrasing ("from 35 MPa to 40 MPa") -> assert the NEW value
            for m in _FROM_TO_RE.finditer(sent_clean):
                prefix = sent_clean[max(0, m.start() - 48) : m.start()]
                op = _infer_operator(prefix, None)
                new_val = float(m.group(3))
                new_unit = m.group(4)
                _add_claim(op, new_val, new_val, new_unit, m.start(), m.end())

            # 2. Tolerance ("40 +/- 2 MPa" or "40 ± 2 MPa")
            for m in _TOLERANCE_RE.finditer(sent_clean):
                if _is_covered(m.start(), m.end()):
                    continue
                center = float(m.group(1))
                tol = float(m.group(2))
                _add_claim("tolerance", center - tol, center + tol, m.group(3), m.start(), m.end())

            # 3. True numeric ranges ("38 to 42 MPa", "38-42 MPa")
            for m in _RANGE_RE.finditer(sent_clean):
                if _is_covered(m.start(), m.end()):
                    continue
                lo_v = float(m.group(1))
                hi_v = float(m.group(2))
                _add_claim("range", lo_v, hi_v, m.group(3), m.start(), m.end())

            # 4. R-values ("R-30")
            for m in _R_VALUE_RE.finditer(sent_clean):
                if _is_covered(m.start(), m.end()):
                    continue
                val = float(m.group(1))
                _add_claim("eq", val, val, "r_value", m.start(), m.end())

            # 5. Standard quantities ("35 MPa", ">= 365 days", "4096 KB (4 MB)")
            for m in _QTY_RE.finditer(sent_clean):
                if _is_covered(m.start(), m.end()):
                    continue
                # Skip parenthetical unit conversion immediately following an already-captured quantity
                before_paren = sent_clean[max(0, m.start() - 2) : m.start()]
                if "(" in before_paren and any(abs(m.start() - e) <= 3 for _, e in covered_ranges):
                    covered_ranges.append((m.start(), m.end()))
                    continue
                prefix = sent_clean[max(0, m.start() - 48) : m.start()]
                op = _infer_operator(prefix, m.group("op"))
                val = float(m.group("val"))
                _add_claim(op, val, val, m.group("unit"), m.start(), m.end())

    return claims


# ── 4-Way Conflict Classification Engine ─────────────────────────────────────


def _have_opposing_scopes(a: QuantitativeClaim, b: QuantitativeClaim) -> bool:
    for grp_a, grp_b in _OPPOSING_SCOPE_AXES:
        a_in_1 = bool(a.scope_qualifiers & grp_a)
        a_in_2 = bool(a.scope_qualifiers & grp_b)
        b_in_1 = bool(b.scope_qualifiers & grp_a)
        b_in_2 = bool(b.scope_qualifiers & grp_b)
        if (a_in_1 and b_in_2) or (a_in_2 and b_in_1):
            return True
    return False


def _temporal_windows_overlap(a: DocumentManifest, b: DocumentManifest) -> bool:
    """Return True when two documents have overlapping effective validity intervals."""
    if a.effective_from and b.effective_until and a.effective_from[:10] > b.effective_until[:10]:
        return False
    if b.effective_from and a.effective_until and b.effective_from[:10] > a.effective_until[:10]:
        return False
    return True


def _clause_matches_amended(claim: QuantitativeClaim, amending_manifest: DocumentManifest) -> bool:
    """Return True when *claim* falls inside the scope of *amending_manifest*'s partial amendment."""
    if not amending_manifest.amended_clauses:
        return True
    target_tokens = {c.strip().lower() for c in amending_manifest.amended_clauses if c.strip()}
    if claim.clause_ref and claim.clause_ref.lower() in target_tokens:
        return True
    sec_blob = " ".join(claim.section_path).lower()
    raw_low = claim.raw_text.lower()
    return any(tok in sec_blob or tok in raw_low for tok in target_tokens)


def _lineage_relationship(
    doc_a: DocumentManifest,
    doc_b: DocumentManifest,
    claim_a: QuantitativeClaim,
    claim_b: QuantitativeClaim,
) -> DocumentManifest | None:
    """Return the superseding/amending manifest if one directly replaces the other's claim."""
    # Direct SUPERSEDES
    if doc_b.supersedes_doc_id == doc_a.doc_id:
        return doc_b
    if doc_a.supersedes_doc_id == doc_b.doc_id:
        return doc_a
    # Direct AMENDS (respecting partial amendment clauses)
    if doc_b.amends_doc_id == doc_a.doc_id and _clause_matches_amended(claim_a, doc_b):
        return doc_b
    if doc_a.amends_doc_id == doc_b.doc_id and _clause_matches_amended(claim_b, doc_a):
        return doc_a
    # Same lineage with strictly newer active revision
    if doc_a.effective_lineage_id == doc_b.effective_lineage_id and doc_a.doc_id != doc_b.doc_id:
        if (
            doc_a.approval_status == ApprovalStatus.SUPERSEDED
            and doc_b.approval_status != ApprovalStatus.SUPERSEDED
        ):
            return doc_b
        if (
            doc_b.approval_status == ApprovalStatus.SUPERSEDED
            and doc_a.approval_status != ApprovalStatus.SUPERSEDED
        ):
            return doc_a
    return None


def _claims_match_topic(a: QuantitativeClaim, b: QuantitativeClaim) -> bool:
    """Check whether two claims share enough subject context to be compared."""
    if a.canonical_unit != b.canonical_unit:
        return False
    shared = a.subject_tokens & b.subject_tokens
    return len(shared) >= 2


def _doc_mentions(text: str, target_doc_id: str) -> bool:
    pat = re.compile(rf"(?<![A-Za-z0-9_\-]){re.escape(target_doc_id)}(?![A-Za-z0-9_\-])")
    return pat.search(text) is not None


def _to_indexed_record(
    claim: QuantitativeClaim,
    *,
    tenant_id: str,
    doc_content_hash: str,
) -> IndexedClaimRecord:
    return IndexedClaimRecord(
        tenant_id=tenant_id,
        claim_id=claim.claim_id,
        doc_id=claim.doc_id,
        span_id=claim.span_id,
        section_path=claim.section_path,
        clause_ref=claim.clause_ref,
        subject_tokens=claim.subject_tokens,
        scope_qualifiers=claim.scope_qualifiers,
        operator=claim.operator,
        value_low=claim.value_low,
        value_high=claim.value_high,
        unit=claim.unit,
        canonical_low=claim.canonical_low,
        canonical_high=claim.canonical_high,
        canonical_unit=claim.canonical_unit,
        polarity=claim.polarity,
        raw_text=claim.raw_text,
        sentence_index=claim.sentence_index,
        doc_content_hash=doc_content_hash,
    )


def _hydrate_claim_from_record(
    rec: IndexedClaimRecord,
    manifest: DocumentManifest,
) -> QuantitativeClaim:
    return QuantitativeClaim(
        claim_id=rec.claim_id,
        doc_id=rec.doc_id,
        revision_id=manifest.revision_id,
        doc_lineage_id=manifest.effective_lineage_id,
        span_id=rec.span_id,
        section_path=rec.section_path,
        clause_ref=rec.clause_ref,
        subject_tokens=rec.subject_tokens,
        scope_qualifiers=rec.scope_qualifiers,
        operator=rec.operator,
        value_low=rec.value_low,
        value_high=rec.value_high,
        unit=rec.unit,
        canonical_low=rec.canonical_low,
        canonical_high=rec.canonical_high,
        canonical_unit=rec.canonical_unit,
        polarity=rec.polarity,
        raw_text=rec.raw_text,
        sentence_index=rec.sentence_index,
        effective_from=manifest.effective_from,
        effective_until=manifest.effective_until,
        approval_status=manifest.approval_status,
    )


def index_document_claims(
    span_store: ISpanStore,
    claim_store: IClaimStore,
    *,
    tenant_id: str,
    doc_id: str,
    doc_ids_in_collection: frozenset[str] = frozenset(),
) -> list[IndexedClaimRecord]:
    """Extract and persist normalized claims for *doc_id* into *claim_store*."""
    manifest = span_store.get_document_manifest(tenant_id, doc_id)
    if manifest is None:
        claim_store.delete_document_claims(tenant_id, doc_id)
        return []
    spans = span_store.list_document_spans(tenant_id, doc_id)
    texts = span_store.read_spans_text_batch(
        tenant_id, [s.span_id for s in spans], include_overlap=False
    )
    records: list[IndexedClaimRecord] = []
    for sp in spans:
        txt = texts.get(sp.span_id, "")
        if not txt:
            continue
        for c in extract_quantitative_claims_from_text(
            txt,
            manifest=manifest,
            span_id=sp.span_id,
            base_section_path=sp.section_path,
            doc_ids_in_collection=doc_ids_in_collection,
        ):
            records.append(
                _to_indexed_record(c, tenant_id=tenant_id, doc_content_hash=manifest.content_hash)
            )
    claim_store.replace_document_claims(tenant_id, doc_id, manifest.content_hash, records)
    return records


def index_collection_claims(
    span_store: ISpanStore,
    claim_store: IClaimStore,
    *,
    tenant_id: str,
    project_id: str = "default",
    collection_id: str = "default",
    authorized_project_ids: Sequence[str] | None = None,
) -> int:
    """Incrementally index missing or revised documents in a project collection."""
    manifests = span_store.list_documents(
        tenant_id,
        project_id=project_id,
        collection_id=collection_id,
        authorized_project_ids=authorized_project_ids,
        include_superseded=True,
    )
    if not manifests:
        return 0
    doc_ids = [m.doc_id for m in manifests]
    doc_set = frozenset(doc_ids)
    fresh_hashes = claim_store.get_indexed_doc_hashes(tenant_id, doc_ids)
    reindexed = 0
    for m in manifests:
        if fresh_hashes.get(m.doc_id) == m.content_hash:
            continue
        index_document_claims(
            span_store,
            claim_store,
            tenant_id=tenant_id,
            doc_id=m.doc_id,
            doc_ids_in_collection=doc_set,
        )
        reindexed += 1
    return reindexed


class CollectionConflictAnalyzer:
    """Domain-independent analyzer classifying collection conflicts with optional incremental claims."""

    def analyze_collection(
        self,
        span_store: ISpanStore,
        *,
        tenant_id: str,
        project_id: str = "default",
        collection_id: str = "default",
        authorized_project_ids: Sequence[str] | None = None,
        as_of_date: str | None = None,
        include_superseded: bool = True,
        hierarchical_index: object | None = None,
        claim_store: IClaimStore | None = None,
        tolerance_policy: AcceptanceTolerancePolicy | None = None,
        include_lexical_scan: bool | None = None,
        authorized_doc_ids: frozenset[str] | set[str] | None = None,
    ) -> tuple[list[QuantitativeClaim], list[ClassifiedConflict]]:
        """Analyze all authorized documents in a collection and return claims + classified conflicts."""
        manifests = span_store.list_documents(
            tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            authorized_project_ids=authorized_project_ids,
            as_of_date=as_of_date,
            include_superseded=include_superseded,
        )
        if authorized_doc_ids is not None:
            manifests = [m for m in manifests if m.doc_id in authorized_doc_ids]
        if not manifests:
            return [], []

        policy = tolerance_policy or AcceptanceTolerancePolicy()
        active_manifests = [m for m in manifests if m.approval_status != ApprovalStatus.REJECTED]
        if not active_manifests:
            return [], []
        manifest_by_id: dict[str, DocumentManifest] = {m.doc_id: m for m in active_manifests}
        doc_ids_list = [m.doc_id for m in active_manifests]
        doc_ids_set = frozenset(doc_ids_list)
        doc_full_texts: dict[str, str] = {}
        all_claims: list[QuantitativeClaim] = []

        if claim_store is not None:
            fresh_hashes = claim_store.get_indexed_doc_hashes(tenant_id, doc_ids_list)
            for m in active_manifests:
                if fresh_hashes.get(m.doc_id) != m.content_hash:
                    index_document_claims(
                        span_store,
                        claim_store,
                        tenant_id=tenant_id,
                        doc_id=m.doc_id,
                        doc_ids_in_collection=doc_ids_set,
                    )
            for rec in claim_store.list_claims_for_docs(tenant_id, doc_ids_list):
                m_ref = manifest_by_id.get(rec.doc_id)
                if m_ref is not None:
                    all_claims.append(_hydrate_claim_from_record(rec, m_ref))
        else:
            for m in active_manifests:
                spans = span_store.list_document_spans(tenant_id, m.doc_id)
                texts = span_store.read_spans_text_batch(
                    tenant_id, [s.span_id for s in spans], include_overlap=False
                )
                doc_full_texts[m.doc_id] = "\n".join(texts.get(s.span_id, "") for s in spans)
                for sp in spans:
                    txt = texts.get(sp.span_id, "")
                    if not txt:
                        continue
                    all_claims.extend(
                        extract_quantitative_claims_from_text(
                            txt,
                            manifest=m,
                            span_id=sp.span_id,
                            base_section_path=sp.section_path,
                            doc_ids_in_collection=doc_ids_set,
                        )
                    )

        # Index active superseding/amending docs for every predecessor doc_id
        replaced_by: dict[str, list[DocumentManifest]] = {}
        for m in manifests:
            if m.approval_status == ApprovalStatus.REJECTED:
                continue
            if m.supersedes_doc_id and m.supersedes_doc_id in manifest_by_id:
                replaced_by.setdefault(m.supersedes_doc_id, []).append(m)
            if m.amends_doc_id and m.amends_doc_id in manifest_by_id:
                replaced_by.setdefault(m.amends_doc_id, []).append(m)

        def _doc_cites_predecessor(citing_doc_id: str, pred_doc_id: str) -> bool:
            cross_graph = getattr(hierarchical_index, "cross_span_graph", None)
            if cross_graph is not None:
                edges = cross_graph.neighbors(
                    tenant_id,
                    f"doc::{tenant_id}::{citing_doc_id}",
                    direction="out",
                    allowed_docs=doc_ids_list,
                )
                pred_nid = f"doc::{tenant_id}::{pred_doc_id}"
                if any(
                    tgt == pred_nid and rel in ("references", "depends_on") for _, rel, tgt in edges
                ):
                    return True
            if citing_doc_id not in doc_full_texts:
                sps = span_store.list_document_spans(tenant_id, citing_doc_id)
                tmap = span_store.read_spans_text_batch(
                    tenant_id, [s.span_id for s in sps], include_overlap=False
                )
                doc_full_texts[citing_doc_id] = "\n".join(tmap.get(s.span_id, "") for s in sps)
            return _doc_mentions(doc_full_texts.get(citing_doc_id, ""), pred_doc_id)

        # Also identify effective claims per doc for partial-amendment checks
        def _is_claim_superseded_by_other(claim: QuantitativeClaim) -> DocumentManifest | None:
            m = manifest_by_id[claim.doc_id]
            for repl in replaced_by.get(claim.doc_id, ()):
                if repl.supersedes_doc_id == claim.doc_id:
                    return repl
                if repl.amends_doc_id == claim.doc_id and _clause_matches_amended(claim, repl):
                    return repl
            if m.approval_status == ApprovalStatus.SUPERSEDED:
                for other in manifests:
                    if (
                        other.doc_id != m.doc_id
                        and other.effective_lineage_id == m.effective_lineage_id
                        and other.approval_status != ApprovalStatus.SUPERSEDED
                        and is_manifest_effective_at(other, as_of_date)
                    ):
                        return other
            return None

        findings: list[ClassifiedConflict] = []
        seen_keys: set[tuple[str, str, str, str]] = set()

        # Bucket claims by canonical_unit to avoid cross-dimension O(N^2) pairs
        claims_by_unit: dict[str, list[QuantitativeClaim]] = {}
        for cl in all_claims:
            claims_by_unit.setdefault(cl.canonical_unit, []).append(cl)

        for unit_key, unit_claims in claims_by_unit.items():
            if len(unit_claims) < 2:
                continue
            rel_tol, abs_tol = policy.tolerances_for(unit_key)
            incompatible_pairs = find_incompatible_claim_pairs(
                [cl.operator for cl in unit_claims],
                [cl.canonical_low for cl in unit_claims],
                [cl.canonical_high for cl in unit_claims],
                [list(cl.subject_tokens) for cl in unit_claims],
                rel_tol=rel_tol,
                abs_tol=abs_tol,
                min_shared_tokens=2,
            )
            for i, j in incompatible_pairs:
                ca = unit_claims[i]
                cb = unit_claims[j]
                ma = manifest_by_id[ca.doc_id]
                mb = manifest_by_id[cb.doc_id]

                if ca.doc_id in manifest_by_id and cb.doc_id in manifest_by_id:
                    # 1. Scoped difference (opposing universal scope axes)
                    if _have_opposing_scopes(ca, cb):
                        if (
                            ca.doc_id == cb.doc_id
                            and ma.approval_status == ApprovalStatus.SUPERSEDED
                        ):
                            continue
                        pair_d = (min(ca.doc_id, cb.doc_id), max(ca.doc_id, cb.doc_id))
                        key = (
                            ConflictClassification.SCOPED_DIFFERENCE.value,
                            pair_d[0],
                            pair_d[1],
                            ca.canonical_unit,
                        )
                        if key not in seen_keys:
                            seen_keys.add(key)
                            findings.append(
                                ClassifiedConflict(
                                    conflict_id=f"cf_{hashlib.sha256('|'.join(key).encode()).hexdigest()[:12]}",
                                    conflict_class=ConflictClassification.SCOPED_DIFFERENCE,
                                    doc_a=ca.doc_id,
                                    doc_b=cb.doc_id,
                                    span_a=ca.span_id,
                                    span_b=cb.span_id,
                                    claim_a_text=ca.raw_text,
                                    claim_b_text=cb.raw_text,
                                    canonical_unit=ca.canonical_unit,
                                    value_a_canonical=(ca.canonical_low, ca.canonical_high),
                                    value_b_canonical=(cb.canonical_low, cb.canonical_high),
                                    lineage_explanation=(
                                        f"Disjoint scope between {ca.doc_id} and {cb.doc_id}."
                                    ),
                                    reasoning_path=(),
                                    requires_human_review=False,
                                )
                            )
                        continue

                    if ca.doc_id == cb.doc_id:
                        continue

                    # 2. Legitimate supersession / partial amendment
                    superseder = _lineage_relationship(ma, mb, ca, cb)
                    if superseder is not None:
                        old_doc = ma if superseder.doc_id == mb.doc_id else mb
                        pair_d = (min(ca.doc_id, cb.doc_id), max(ca.doc_id, cb.doc_id))
                        key = (
                            ConflictClassification.LEGITIMATE_SUPERSESSION.value,
                            pair_d[0],
                            pair_d[1],
                            ca.canonical_unit,
                        )
                        if key not in seen_keys:
                            seen_keys.add(key)
                            rel_verb = (
                                "amends"
                                if superseder.amends_doc_id == old_doc.doc_id
                                else "supersedes"
                            )
                            findings.append(
                                ClassifiedConflict(
                                    conflict_id=f"cf_{hashlib.sha256('|'.join(key).encode()).hexdigest()[:12]}",
                                    conflict_class=ConflictClassification.LEGITIMATE_SUPERSESSION,
                                    doc_a=old_doc.doc_id,
                                    doc_b=superseder.doc_id,
                                    span_a=ca.span_id
                                    if old_doc.doc_id == ca.doc_id
                                    else cb.span_id,
                                    span_b=cb.span_id
                                    if superseder.doc_id == cb.doc_id
                                    else ca.span_id,
                                    claim_a_text=ca.raw_text
                                    if old_doc.doc_id == ca.doc_id
                                    else cb.raw_text,
                                    claim_b_text=cb.raw_text
                                    if superseder.doc_id == cb.doc_id
                                    else ca.raw_text,
                                    canonical_unit=ca.canonical_unit,
                                    value_a_canonical=(ca.canonical_low, ca.canonical_high)
                                    if old_doc.doc_id == ca.doc_id
                                    else (cb.canonical_low, cb.canonical_high),
                                    value_b_canonical=(cb.canonical_low, cb.canonical_high)
                                    if superseder.doc_id == cb.doc_id
                                    else (ca.canonical_low, ca.canonical_high),
                                    lineage_explanation=(
                                        f"{superseder.doc_id} ({superseder.revision_id}) legitimately {rel_verb} "
                                        f"{old_doc.doc_id} ({old_doc.revision_id})."
                                    ),
                                    reasoning_path=(
                                        (
                                            f"doc::{tenant_id}::{superseder.doc_id}",
                                            rel_verb,
                                            f"doc::{tenant_id}::{old_doc.doc_id}",
                                        ),
                                    ),
                                    requires_human_review=False,
                                )
                            )
                        continue

                    # 2b. Disjoint temporal validity windows (without supersession lineage)
                    if not _temporal_windows_overlap(ma, mb):
                        pair_d = (min(ca.doc_id, cb.doc_id), max(ca.doc_id, cb.doc_id))
                        key = (
                            ConflictClassification.SCOPED_DIFFERENCE.value,
                            pair_d[0],
                            pair_d[1],
                            ca.canonical_unit,
                        )
                        if key not in seen_keys:
                            seen_keys.add(key)
                            findings.append(
                                ClassifiedConflict(
                                    conflict_id=f"cf_{hashlib.sha256('|'.join(key).encode()).hexdigest()[:12]}",
                                    conflict_class=ConflictClassification.SCOPED_DIFFERENCE,
                                    doc_a=ca.doc_id,
                                    doc_b=cb.doc_id,
                                    span_a=ca.span_id,
                                    span_b=cb.span_id,
                                    claim_a_text=ca.raw_text,
                                    claim_b_text=cb.raw_text,
                                    canonical_unit=ca.canonical_unit,
                                    value_a_canonical=(ca.canonical_low, ca.canonical_high),
                                    value_b_canonical=(cb.canonical_low, cb.canonical_high),
                                    lineage_explanation=(
                                        f"Disjoint temporal validity between {ca.doc_id} and {cb.doc_id}."
                                    ),
                                    reasoning_path=(),
                                    requires_human_review=False,
                                )
                            )
                        continue

                    sup_a = _is_claim_superseded_by_other(ca)
                    sup_b = _is_claim_superseded_by_other(cb)

                    if sup_a is None and sup_b is None:
                        # 3. Stale reference conflict
                        if replaced_by:
                            a_cites_pred_of_b = any(
                                pred_id != ca.doc_id
                                and (mb.supersedes_doc_id == pred_id or mb.amends_doc_id == pred_id)
                                and _doc_cites_predecessor(ca.doc_id, pred_id)
                                for pred_id in replaced_by
                                if mb in replaced_by.get(pred_id, ())
                            )
                            b_cites_pred_of_a = any(
                                pred_id != cb.doc_id
                                and (ma.supersedes_doc_id == pred_id or ma.amends_doc_id == pred_id)
                                and _doc_cites_predecessor(cb.doc_id, pred_id)
                                for pred_id in replaced_by
                                if ma in replaced_by.get(pred_id, ())
                            )
                        else:
                            a_cites_pred_of_b = False
                            b_cites_pred_of_a = False
                        if a_cites_pred_of_b or b_cites_pred_of_a:
                            stale_c, active_c = (ca, cb) if a_cites_pred_of_b else (cb, ca)
                            stale_m = manifest_by_id[stale_c.doc_id]
                            active_m = manifest_by_id[active_c.doc_id]
                            pred_id = active_m.supersedes_doc_id or active_m.amends_doc_id or ""
                            rel_verb = (
                                "amends" if active_m.amends_doc_id == pred_id else "supersedes"
                            )
                            pair_d = (
                                min(stale_c.doc_id, active_c.doc_id),
                                max(stale_c.doc_id, active_c.doc_id),
                            )
                            key = (
                                ConflictClassification.STALE_REFERENCE_CONFLICT.value,
                                pair_d[0],
                                pair_d[1],
                                ca.canonical_unit,
                            )
                            if key not in seen_keys:
                                seen_keys.add(key)
                                findings.append(
                                    ClassifiedConflict(
                                        conflict_id=f"cf_{hashlib.sha256('|'.join(key).encode()).hexdigest()[:12]}",
                                        conflict_class=ConflictClassification.STALE_REFERENCE_CONFLICT,
                                        doc_a=stale_c.doc_id,
                                        doc_b=active_c.doc_id,
                                        span_a=stale_c.span_id,
                                        span_b=active_c.span_id,
                                        claim_a_text=stale_c.raw_text,
                                        claim_b_text=active_c.raw_text,
                                        canonical_unit=ca.canonical_unit,
                                        value_a_canonical=(
                                            stale_c.canonical_low,
                                            stale_c.canonical_high,
                                        ),
                                        value_b_canonical=(
                                            active_c.canonical_low,
                                            active_c.canonical_high,
                                        ),
                                        lineage_explanation=(
                                            f"Active {stale_m.doc_id} references superseded {pred_id} while "
                                            f"{active_m.doc_id} {rel_verb} {pred_id} with a conflicting value."
                                        ),
                                        reasoning_path=(
                                            (
                                                f"doc::{tenant_id}::{stale_c.doc_id}",
                                                "references",
                                                f"doc::{tenant_id}::{pred_id}",
                                            ),
                                            (
                                                f"doc::{tenant_id}::{active_c.doc_id}",
                                                rel_verb,
                                                f"doc::{tenant_id}::{pred_id}",
                                            ),
                                        ),
                                        requires_human_review=True,
                                    )
                                )
                            continue

                        # 4. Indeterminate scope asymmetry: one claim is scoped, the other unscoped
                        if bool(ca.scope_qualifiers) != bool(cb.scope_qualifiers):
                            pair_d = (min(ca.doc_id, cb.doc_id), max(ca.doc_id, cb.doc_id))
                            key = (
                                ConflictClassification.INDETERMINATE.value,
                                pair_d[0],
                                pair_d[1],
                                ca.canonical_unit,
                            )
                            if key not in seen_keys:
                                seen_keys.add(key)
                                findings.append(
                                    ClassifiedConflict(
                                        conflict_id=f"cf_{hashlib.sha256('|'.join(key).encode()).hexdigest()[:12]}",
                                        conflict_class=ConflictClassification.INDETERMINATE,
                                        doc_a=ca.doc_id,
                                        doc_b=cb.doc_id,
                                        span_a=ca.span_id,
                                        span_b=cb.span_id,
                                        claim_a_text=ca.raw_text,
                                        claim_b_text=cb.raw_text,
                                        canonical_unit=ca.canonical_unit,
                                        value_a_canonical=(ca.canonical_low, ca.canonical_high),
                                        value_b_canonical=(cb.canonical_low, cb.canonical_high),
                                        lineage_explanation=(
                                            f"Ambiguous scope alignment between {ca.doc_id} and {cb.doc_id}: "
                                            "one assertion is scoped while the other is unscoped."
                                        ),
                                        reasoning_path=(),
                                        requires_human_review=True,
                                    )
                                )
                            continue

                        # 5. Genuine active contradiction
                        pair_d = (min(ca.doc_id, cb.doc_id), max(ca.doc_id, cb.doc_id))
                        key = (
                            ConflictClassification.GENUINE_CONTRADICTION.value,
                            pair_d[0],
                            pair_d[1],
                            ca.canonical_unit,
                        )
                        if key not in seen_keys:
                            seen_keys.add(key)
                            findings.append(
                                ClassifiedConflict(
                                    conflict_id=f"cf_{hashlib.sha256('|'.join(key).encode()).hexdigest()[:12]}",
                                    conflict_class=ConflictClassification.GENUINE_CONTRADICTION,
                                    doc_a=ca.doc_id,
                                    doc_b=cb.doc_id,
                                    span_a=ca.span_id,
                                    span_b=cb.span_id,
                                    claim_a_text=ca.raw_text,
                                    claim_b_text=cb.raw_text,
                                    canonical_unit=ca.canonical_unit,
                                    value_a_canonical=(ca.canonical_low, ca.canonical_high),
                                    value_b_canonical=(cb.canonical_low, cb.canonical_high),
                                    lineage_explanation=(
                                        f"Incompatible active claims between {ca.doc_id} and {cb.doc_id} "
                                        f"in unit {ca.canonical_unit} with overlapping scope and validity."
                                    ),
                                    reasoning_path=(),
                                    requires_human_review=True,
                                )
                            )

        # Fast inverted-token-prefiltered lexical contradiction scan (skipped on warm claim-indexed large corpora unless requested)
        run_lexical = (
            include_lexical_scan
            if include_lexical_scan is not None
            else (claim_store is None or len(manifests) <= 20)
        )
        if run_lexical:
            active_sentences: list[tuple[DocumentManifest, str, str, frozenset[str]]] = []
            tok_to_sent_idx: dict[str, list[int]] = {}
            for m in manifests:
                if m.approval_status in {ApprovalStatus.SUPERSEDED, ApprovalStatus.REJECTED}:
                    continue
                if m.doc_id not in doc_full_texts:
                    sps = span_store.list_document_spans(tenant_id, m.doc_id)
                    tmap = span_store.read_spans_text_batch(
                        tenant_id, [s.span_id for s in sps], include_overlap=False
                    )
                    for sp in sps:
                        txt = tmap.get(sp.span_id, "")
                        for ln in txt.splitlines():
                            ln_s = ln.strip()
                            if (
                                ln_s
                                and not ln_s.startswith("#")
                                and not _is_header_metadata_line(ln_s)
                            ):
                                toks = frozenset(
                                    w.lower()
                                    for w in _WORD_RE.findall(ln_s)
                                    if len(w) >= 3 and w.lower() not in _GENERIC_STOPWORDS
                                )
                                if len(toks) >= 2:
                                    idx_s = len(active_sentences)
                                    active_sentences.append((m, sp.span_id, ln_s, toks))
                                    for tk in toks:
                                        tok_to_sent_idx.setdefault(tk, []).append(idx_s)
                else:
                    sps = span_store.list_document_spans(tenant_id, m.doc_id)
                    first_sid = sps[0].span_id if sps else f"{m.doc_id}::s000000"
                    for ln in doc_full_texts[m.doc_id].splitlines():
                        ln_s = ln.strip()
                        if ln_s and not ln_s.startswith("#") and not _is_header_metadata_line(ln_s):
                            toks = frozenset(
                                w.lower()
                                for w in _WORD_RE.findall(ln_s)
                                if len(w) >= 3 and w.lower() not in _GENERIC_STOPWORDS
                            )
                            if len(toks) >= 2:
                                idx_s = len(active_sentences)
                                active_sentences.append((m, first_sid, ln_s, toks))
                                for tk in toks:
                                    tok_to_sent_idx.setdefault(tk, []).append(idx_s)

            checked_sent_pairs: set[tuple[int, int]] = set()
            for i, (ma, sa, ta, toks_a) in enumerate(active_sentences):
                cand_counts: dict[int, int] = {}
                for tk in toks_a:
                    for j in tok_to_sent_idx.get(tk, ()):
                        if j > i:
                            cand_counts[j] = cand_counts.get(j, 0) + 1
                for j, overlap_cnt in cand_counts.items():
                    if overlap_cnt < 2 or (i, j) in checked_sent_pairs:
                        continue
                    checked_sent_pairs.add((i, j))
                    mb, sb, tb, _ = active_sentences[j]
                    if ma.doc_id == mb.doc_id:
                        continue
                    if not _temporal_windows_overlap(ma, mb):
                        continue
                    if mb.supersedes_doc_id == ma.doc_id or ma.supersedes_doc_id == mb.doc_id:
                        continue
                    is_contra, _why, _conf = detect_structural_contradiction(ta, tb)
                    if is_contra:
                        pair_d = (min(ma.doc_id, mb.doc_id), max(ma.doc_id, mb.doc_id))
                        key = (
                            ConflictClassification.GENUINE_CONTRADICTION.value,
                            pair_d[0],
                            pair_d[1],
                            "lexical",
                        )
                        if key not in seen_keys:
                            seen_keys.add(key)
                            findings.append(
                                ClassifiedConflict(
                                    conflict_id=f"cf_{hashlib.sha256('|'.join(key).encode()).hexdigest()[:12]}",
                                    conflict_class=ConflictClassification.GENUINE_CONTRADICTION,
                                    doc_a=ma.doc_id,
                                    doc_b=mb.doc_id,
                                    span_a=sa,
                                    span_b=sb,
                                    claim_a_text=ta,
                                    claim_b_text=tb,
                                    canonical_unit="lexical",
                                    value_a_canonical=(1.0, 1.0),
                                    value_b_canonical=(-1.0, -1.0),
                                    lineage_explanation=(
                                        f"Structural lexical contradiction between active {ma.doc_id} and {mb.doc_id}."
                                    ),
                                    reasoning_path=(),
                                    requires_human_review=True,
                                )
                            )

        return all_claims, findings


__all__ = [
    "AcceptanceTolerancePolicy",
    "ClassifiedConflict",
    "CollectionConflictAnalyzer",
    "ConflictClassification",
    "QuantitativeClaim",
    "dimensions_compatible",
    "extract_quantitative_claims_from_text",
    "index_collection_claims",
    "index_document_claims",
    "intervals_compatible",
    "normalize_quantity",
]
