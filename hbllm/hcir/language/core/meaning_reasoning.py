"""Lossless MeaningIR persistence helpers and deterministic typed semantic reasoning (FINAL-02).

Provides:
1. Deterministic SI unit normalization & dimensional comparison.
2. Full lossless ``MeaningIR`` payload extraction (temporal markers, measurements,
   attribution flags, canonical JSON + digest) for ``EvidenceNode.properties``.
3. Typed semantic query reasoning over persisted ``MeaningIR`` evidence for:
   - conjunction / contrast / sequence vs. uncertain disjunction (AND/BUT/SEQ vs. OR)
   - bounded quantifiers + exception clauses and minimal pairs (no vs. not all)
   - dimensional / unit comparisons (no substring fallbacks; rejects incompatible dims)
   - temporal qualifier scoping (before/year/past vs. now/current/present)
   - attributed reports (never promoted to ground truth without direct evidence)
   - non-executing conditionals (derived only when antecedent verified)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.language.core.epistemic_policy import CognitiveEpistemicState
from hbllm.hcir.language.core.meaning_ir import (
    ComparisonRelation,
    ComparisonSpec,
    CompoundClause,
    ConditionalClause,
    ConditionalKind,
    InstructionPlanIR,
    LogicalOperator,
    MeaningIR,
    MeaningNode,
    PropositionIR,
    QuantifierKind,
    QuestionSpec,
    QuotationAttribution,
)
from hbllm.hcir.language.core.semantic_frame import SemanticFrame, ThematicRole
from hbllm.hcir.nodes import HCIRNodeType

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "one",
        "ones",
        "is",
        "are",
        "was",
        "were",
        "be",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "and",
        "or",
        "that",
    }
)


def _norm_term(s: str | None) -> str:
    if not s:
        return ""
    return " ".join(
        tok
        for tok in re.sub(r"[^a-z0-9_.\s-]", " ", s.lower().replace("_", " ")).split()
        if tok and tok not in _STOPWORDS
    )


def _term_tokens(s: str | None) -> set[str]:
    norm = _norm_term(s)
    return {t.rstrip("s") if len(t) > 3 and t.endswith("s") else t for t in norm.split()}


# ── 1. Deterministic SI Dimensional Normalization ─────────────────────────


@dataclass(frozen=True)
class NormalizedMeasurement:
    """Typed physical measurement converted to canonical SI base dimension/value."""

    dimension: str
    si_value: float
    si_unit: str
    raw_value: float
    raw_unit: str


# (dimension, linear_scale_to_si, affine_offset_to_si, canonical_si_unit)
_UNIT_SPECS: dict[str, tuple[str, float, float, str]] = {
    # Length -> meters (m)
    "m": ("length", 1.0, 0.0, "m"),
    "meter": ("length", 1.0, 0.0, "m"),
    "meters": ("length", 1.0, 0.0, "m"),
    "metre": ("length", 1.0, 0.0, "m"),
    "metres": ("length", 1.0, 0.0, "m"),
    "cm": ("length", 0.01, 0.0, "m"),
    "centimeter": ("length", 0.01, 0.0, "m"),
    "centimeters": ("length", 0.01, 0.0, "m"),
    "mm": ("length", 0.001, 0.0, "m"),
    "millimeter": ("length", 0.001, 0.0, "m"),
    "millimeters": ("length", 0.001, 0.0, "m"),
    "km": ("length", 1000.0, 0.0, "m"),
    "kilometer": ("length", 1000.0, 0.0, "m"),
    "kilometers": ("length", 1000.0, 0.0, "m"),
    "in": ("length", 0.0254, 0.0, "m"),
    "inch": ("length", 0.0254, 0.0, "m"),
    "inches": ("length", 0.0254, 0.0, "m"),
    "ft": ("length", 0.3048, 0.0, "m"),
    "foot": ("length", 0.3048, 0.0, "m"),
    "feet": ("length", 0.3048, 0.0, "m"),
    "yd": ("length", 0.9144, 0.0, "m"),
    "yard": ("length", 0.9144, 0.0, "m"),
    "yards": ("length", 0.9144, 0.0, "m"),
    # Mass -> kg
    "kg": ("mass", 1.0, 0.0, "kg"),
    "kilogram": ("mass", 1.0, 0.0, "kg"),
    "kilograms": ("mass", 1.0, 0.0, "kg"),
    "g": ("mass", 0.001, 0.0, "kg"),
    "gram": ("mass", 0.001, 0.0, "kg"),
    "grams": ("mass", 0.001, 0.0, "kg"),
    "mg": ("mass", 1e-6, 0.0, "kg"),
    "lb": ("mass", 0.45359237, 0.0, "kg"),
    "lbs": ("mass", 0.45359237, 0.0, "kg"),
    "pound": ("mass", 0.45359237, 0.0, "kg"),
    "pounds": ("mass", 0.45359237, 0.0, "kg"),
    "oz": ("mass", 0.028349523125, 0.0, "kg"),
    "ton": ("mass", 1000.0, 0.0, "kg"),
    "tons": ("mass", 1000.0, 0.0, "kg"),
    # Temperature -> Kelvin (K)
    "k": ("temperature", 1.0, 0.0, "K"),
    "kelvin": ("temperature", 1.0, 0.0, "K"),
    "c": ("temperature", 1.0, 273.15, "K"),
    "°c": ("temperature", 1.0, 273.15, "K"),
    "celsius": ("temperature", 1.0, 273.15, "K"),
    "f": ("temperature", 5.0 / 9.0, 273.15 - (32.0 * 5.0 / 9.0), "K"),
    "°f": ("temperature", 5.0 / 9.0, 273.15 - (32.0 * 5.0 / 9.0), "K"),
    "fahrenheit": ("temperature", 5.0 / 9.0, 273.15 - (32.0 * 5.0 / 9.0), "K"),
    # Density -> kg/m^3
    "kg/m3": ("density", 1.0, 0.0, "kg/m3"),
    "kg/m^3": ("density", 1.0, 0.0, "kg/m3"),
    "g/cm3": ("density", 1000.0, 0.0, "kg/m3"),
    "g/cm^3": ("density", 1000.0, 0.0, "kg/m3"),
    "g/ml": ("density", 1000.0, 0.0, "kg/m3"),
    # Time -> s
    "s": ("time", 1.0, 0.0, "s"),
    "sec": ("time", 1.0, 0.0, "s"),
    "second": ("time", 1.0, 0.0, "s"),
    "seconds": ("time", 1.0, 0.0, "s"),
    "ms": ("time", 0.001, 0.0, "s"),
    "min": ("time", 60.0, 0.0, "s"),
    "minute": ("time", 60.0, 0.0, "s"),
    "minutes": ("time", 60.0, 0.0, "s"),
    "h": ("time", 3600.0, 0.0, "s"),
    "hr": ("time", 3600.0, 0.0, "s"),
    "hour": ("time", 3600.0, 0.0, "s"),
    "hours": ("time", 3600.0, 0.0, "s"),
    "day": ("time", 86400.0, 0.0, "s"),
    "days": ("time", 86400.0, 0.0, "s"),
    # Speed -> m/s
    "m/s": ("speed", 1.0, 0.0, "m/s"),
    "km/h": ("speed", 1.0 / 3.6, 0.0, "m/s"),
    "kph": ("speed", 1.0 / 3.6, 0.0, "m/s"),
    "mph": ("speed", 0.44704, 0.0, "m/s"),
    # Volume -> m^3
    "m3": ("volume", 1.0, 0.0, "m3"),
    "m^3": ("volume", 1.0, 0.0, "m3"),
    "l": ("volume", 0.001, 0.0, "m3"),
    "liter": ("volume", 0.001, 0.0, "m3"),
    "liters": ("volume", 0.001, 0.0, "m3"),
    "ml": ("volume", 1e-6, 0.0, "m3"),
    # Pressure -> Pa
    "pa": ("pressure", 1.0, 0.0, "Pa"),
    "kpa": ("pressure", 1000.0, 0.0, "Pa"),
    "mpa": ("pressure", 1e6, 0.0, "Pa"),
    "bar": ("pressure", 1e5, 0.0, "Pa"),
    "psi": ("pressure", 6894.757293168361, 0.0, "Pa"),
    "atm": ("pressure", 101325.0, 0.0, "Pa"),
    # Voltage -> V
    "v": ("voltage", 1.0, 0.0, "V"),
    "volt": ("voltage", 1.0, 0.0, "V"),
    "volts": ("voltage", 1.0, 0.0, "V"),
    "mv": ("voltage", 0.001, 0.0, "V"),
    "kv": ("voltage", 1000.0, 0.0, "V"),
    # Dimensionless
    "%": ("scalar", 0.01, 0.0, "scalar"),
    "percent": ("scalar", 0.01, 0.0, "scalar"),
}

_DIMENSION_ALIAS: dict[str, str] = {
    "length": "length",
    "width": "length",
    "height": "length",
    "long": "length",
    "longer": "length",
    "shorter": "length",
    "short": "length",
    "tall": "length",
    "taller": "length",
    "wide": "length",
    "wider": "length",
    "narrow": "length",
    "narrower": "length",
    "high": "length",
    "higher": "length",
    "far": "length",
    "farther": "length",
    "further": "length",
    "close": "length",
    "closer": "length",
    "nearer": "length",
    "mass": "mass",
    "weight": "mass",
    "heavy": "mass",
    "heavier": "mass",
    "light": "mass",
    "lighter": "mass",
    "density": "density",
    "dense": "density",
    "denser": "density",
    "temperature": "temperature",
    "hot": "temperature",
    "hotter": "temperature",
    "warm": "temperature",
    "warmer": "temperature",
    "cold": "temperature",
    "colder": "temperature",
    "cool": "temperature",
    "cooler": "temperature",
    "speed": "speed",
    "velocity": "speed",
    "fast": "speed",
    "faster": "speed",
    "slow": "speed",
    "slower": "speed",
    "time": "time",
    "duration": "time",
    "age": "time",
    "old": "time",
    "older": "time",
    "new": "time",
    "newer": "time",
    "volume": "volume",
    "pressure": "pressure",
    "voltage": "voltage",
}


def canonical_dimension(label: str | None) -> str:
    """Map comparative adjectives and dimension nouns to canonical dimension family."""
    low = (label or "").strip().lower()
    return _DIMENSION_ALIAS.get(low, low)


def normalize_measurement(
    value: float, unit: str, explicit_dim: str = ""
) -> NormalizedMeasurement | None:
    """Convert `(value, unit)` into SI canonical form, validating dimension compatibility."""
    u_clean = (unit or "").strip().lower()
    spec = _UNIT_SPECS.get(u_clean)
    exp_dim = canonical_dimension(explicit_dim)
    if spec is not None:
        unit_dim, scale, offset, si_unit = spec
        if exp_dim and exp_dim not in (
            "general",
            "size",
            "greater",
            "less",
            "larger",
            "bigger",
            "smaller",
            unit_dim,
        ):
            return None
        si_val = float(value) * scale + offset
        return NormalizedMeasurement(
            dimension=unit_dim,
            si_value=si_val,
            si_unit=si_unit,
            raw_value=float(value),
            raw_unit=unit.strip(),
        )
    if exp_dim and exp_dim not in ("general",):
        return NormalizedMeasurement(
            dimension=exp_dim,
            si_value=float(value),
            si_unit=u_clean or exp_dim,
            raw_value=float(value),
            raw_unit=unit.strip(),
        )
    return None


# ── 2. Temporal & Measurement Extraction ────────────────────────────────


_BEFORE_YEAR_RE = re.compile(r"\bbefore\s+(\d{4})\b", re.IGNORECASE)
_AFTER_YEAR_RE = re.compile(r"\bafter\s+(\d{4})\b", re.IGNORECASE)
_IN_YEAR_RE = re.compile(r"\bin\s+(\d{4})\b", re.IGNORECASE)
_PAST_CUE_RE = re.compile(
    r"\b(?:yesterday|formerly|previously|earlier|previously|used\s+to)\b", re.IGNORECASE
)
_PRESENT_CUE_RE = re.compile(r"\b(?:now|today|currently|presently|at\s+present)\b", re.IGNORECASE)


def extract_temporal_markers(raw_text: str, tense: str = "present") -> dict[str, Any]:
    """Extract explicit temporal qualifiers and tense scopes from utterance text."""
    text = raw_text or ""
    before_y = [int(m.group(1)) for m in _BEFORE_YEAR_RE.finditer(text)]
    after_y = [int(m.group(1)) for m in _AFTER_YEAR_RE.finditer(text)]
    in_y = [int(m.group(1)) for m in _IN_YEAR_RE.finditer(text)]
    has_past_cue = bool(_PAST_CUE_RE.search(text) or before_y or in_y)
    has_present_cue = bool(_PRESENT_CUE_RE.search(text))
    scope_kind = "historical" if (has_past_cue or tense == "past") else "current"
    if has_present_cue:
        scope_kind = "current"
    return {
        "tense": tense,
        "scope_kind": scope_kind,
        "before_years": before_y,
        "after_years": after_y,
        "in_years": in_y,
        "has_present_cue": has_present_cue,
        "has_past_cue": has_past_cue,
    }


def extract_measurements_from_meaning(meaning: MeaningIR) -> list[dict[str, Any]]:
    """Extract asserted SI-normalized measurements from MeaningIR (skipping reports/hypotheticals/OR)."""
    out: list[dict[str, Any]] = []

    def _walk(node: MeaningNode, *, asserted: bool) -> None:
        if isinstance(node, (QuotationAttribution, ConditionalClause)):
            return
        if isinstance(node, CompoundClause):
            branch_asserted = asserted and node.operator != LogicalOperator.OR
            for op in node.operands:
                _walk(op, asserted=branch_asserted)
            return
        if isinstance(node, PropositionIR) and asserted:
            theme = node.get_role("theme") or node.get_role("agent")
            subj_name = _norm_term(theme.concept_name or theme.raw_text if theme else "")
            if not subj_name:
                return
            dim_ent = node.get_role("dimension")
            val_ent = node.get_role("value") or node.get_role("patient")
            if val_ent is not None and val_ent.quantifier and val_ent.quantifier.quantity:
                q = val_ent.quantifier.quantity
                dim_hint = dim_ent.concept_name if dim_ent and dim_ent.concept_name else ""
                nm = normalize_measurement(q.value, q.unit, dim_hint or "")
                if nm is not None:
                    out.append(
                        {
                            "subject": subj_name,
                            "dimension": nm.dimension,
                            "si_value": nm.si_value,
                            "si_unit": nm.si_unit,
                            "raw_value": nm.raw_value,
                            "raw_unit": nm.raw_unit,
                        }
                    )

    if meaning.modality in ("might", "may", "could", "would"):
        return out
    _walk(meaning.root, asserted=True)
    return out


def build_meaning_ir_evidence_properties(
    meaning: MeaningIR,
    *,
    bindings: dict[str, str] | None = None,
    grounding_status: str = "grounded",
    unresolved_mentions: list[str] | None = None,
) -> dict[str, Any]:
    """Serialize full lossless MeaningIR payload + reasoning indices for EvidenceNode.properties."""
    root = meaning.root
    is_rep = isinstance(root, QuotationAttribution)
    is_cond = isinstance(root, ConditionalClause) and root.kind in (
        ConditionalKind.IF,
        ConditionalKind.UNLESS,
    )
    is_or = isinstance(root, CompoundClause) and root.operator == LogicalOperator.OR
    weak_mod = meaning.modality in ("might", "may", "could", "would")
    embedded_asserted = not (is_rep or is_cond or is_or or weak_mod)
    return {
        "meaning_ir_schema": meaning.schema_version,
        "meaning_ir_digest": meaning.canonical_digest(),
        "meaning_ir_json": meaning.to_canonical_json(),
        "illocutionary_act": meaning.illocutionary_act.value,
        "modality": meaning.modality,
        "tense": meaning.tense,
        "aspect": meaning.aspect,
        "polarity": meaning.polarity,
        "grounding_status": grounding_status,
        "grounding_bindings": dict(bindings or {}),
        "unresolved_mentions": list(unresolved_mentions or ()),
        "embedded_truth_asserted": embedded_asserted,
        "is_reported": is_rep,
        "is_conditional": is_cond,
        "is_executable": bool(
            isinstance(root, InstructionPlanIR)
            and root.is_executable
            and not is_rep
            and not is_cond
            and not any(c.negated_side_effect for c in getattr(root, "constraints", ()))
        ),
        "temporal_markers": extract_temporal_markers(meaning.raw_text, meaning.tense),
        "measurements": extract_measurements_from_meaning(meaning),
    }


# ── 3. Typed Query & Comparison Engine ──────────────────────────────────


def _is_node_blocked_lifecycle(node: Any) -> bool:
    """True when *node* is forgotten, archived, or superseded."""
    lc = getattr(node, "lifecycle", None)
    lc_val = str(getattr(lc, "value", lc) or "").strip().lower()
    if lc_val in ("forgotten", "archived", "superseded"):
        return True
    props = getattr(node, "properties", None)
    if isinstance(props, dict):
        if props.get("forgotten") or props.get("superseded") or props.get("superseded_by"):
            return True
    return False


def _is_node_acl_visible(node: Any, principal_id: str) -> bool:
    """Enforce principal ACL/visibility scoping on EvidenceNodes."""
    props = getattr(node, "properties", None)
    if not isinstance(props, dict):
        return True
    acl = props.get("acl_principals") or props.get("acl")
    if isinstance(acl, (list, tuple, set)) and acl:
        allowed = {str(p).strip() for p in acl if str(p).strip()}
        if allowed and principal_id not in allowed:
            return False
    owner = str(props.get("owner_principal_id", "") or "").strip()
    is_private = bool(props.get("private_to_principal")) or (
        str(props.get("visibility", "")).strip().lower() == "private"
    )
    if is_private and owner and principal_id != owner:
        return False
    return True


def _is_grounding_valid(props: dict[str, Any], mir: MeaningIR) -> bool:
    """Verify stored MeaningIR passed grounding before allowing logical reasoning."""
    g_status = (
        str(props.get("grounding_status") or getattr(mir, "grounding_status", "") or "")
        .strip()
        .lower()
    )
    if g_status in ("unresolved", "failed"):
        return False
    if props.get("grounding_error"):
        return False
    return True


def _iter_tenant_meaning_nodes(
    gateway: Any,
    tenant_id: str,
    *,
    principal_id: str = "",
) -> list[tuple[Any, MeaningIR]]:
    """Collect active, grounded, ACL-visible persisted MeaningIR records for *tenant_id*."""
    graphs: list[Any] = [gateway._graph]
    tw = getattr(gateway, "_tiered_workspace", None)
    if tw is not None:
        for tier in ("working_state", "persistent"):
            g = getattr(getattr(tw, tier, None), "graph", None)
            if g is not None and g not in graphs:
                graphs.append(g)

    # Pass 1: collect any node marked forgotten/archived/superseded in ANY tier so
    # an active copy in another tier cannot resurrect a forgotten memory.
    blocked_ids: set[str] = set()
    for g in graphs:
        for node in g.nodes_by_type(HCIRNodeType.EVIDENCE):
            if _is_node_blocked_lifecycle(node):
                blocked_ids.add(node.id)

    results: list[tuple[Any, MeaningIR]] = []
    seen_ids: set[str] = set()
    for g in graphs:
        for node in g.nodes_by_type(HCIRNodeType.EVIDENCE):
            if node.id in seen_ids or node.id in blocked_ids:
                continue
            node_tenant = getattr(getattr(node, "scope", None), "tenant_id", "default") or "default"
            if tenant_id and node_tenant != tenant_id:
                continue
            if not _is_node_acl_visible(node, principal_id):
                continue
            props = getattr(node, "properties", None)
            if not isinstance(props, dict):
                continue
            raw_json = props.get("meaning_ir_json")
            if not isinstance(raw_json, str) or not raw_json:
                continue
            try:
                mir = MeaningIR.from_canonical_json(raw_json)
            except Exception:
                continue
            if not _is_grounding_valid(props, mir):
                continue
            seen_ids.add(node.id)
            results.append((node, mir))
    return results


def _collect_measurements_for_entity(
    gateway: Any,
    term: str,
    *,
    desired_dim: str,
    tenant_id: str,
    principal_id: str = "",
) -> list[NormalizedMeasurement]:
    target_norm = _norm_term(term)
    if not target_norm:
        return []
    target_toks = _term_tokens(term)
    found: list[NormalizedMeasurement] = []

    for node, mir in _iter_tenant_meaning_nodes(gateway, tenant_id, principal_id=principal_id):
        props = node.properties or {}
        if not props.get("embedded_truth_asserted", True):
            continue
        for m in props.get("measurements") or ():
            if not isinstance(m, dict):
                continue
            m_subj = _norm_term(str(m.get("subject", "")))
            if m_subj != target_norm and not (target_toks and _term_tokens(m_subj) == target_toks):
                continue
            nm = NormalizedMeasurement(
                dimension=str(m["dimension"]),
                si_value=float(m["si_value"]),
                si_unit=str(m["si_unit"]),
                raw_value=float(m["raw_value"]),
                raw_unit=str(m["raw_unit"]),
            )
            if (
                not desired_dim
                or desired_dim
                in ("general", "size", "greater", "less", "larger", "bigger", "smaller")
                or nm.dimension == desired_dim
            ):
                found.append(nm)
    return found


def evaluate_comparison_query(
    gateway: Any,
    cmp_node: ComparisonSpec,
    *,
    tenant_id: str = "default",
    principal_id: str = "",
) -> tuple[str, CognitiveEpistemicState]:
    """Compare two entities via SI-normalized dimensional evidence (zero substring cheats)."""
    left_term = (cmp_node.left_ref.concept_name or cmp_node.left_ref.raw_text or "").strip()
    right_term = (
        (cmp_node.right_ref.concept_name or cmp_node.right_ref.raw_text or "").strip()
        if cmp_node.right_ref
        else ""
    )
    desired_dim = canonical_dimension(cmp_node.dimension)
    left_meas = _collect_measurements_for_entity(
        gateway, left_term, desired_dim="", tenant_id=tenant_id, principal_id=principal_id
    )
    right_meas = _collect_measurements_for_entity(
        gateway, right_term, desired_dim="", tenant_id=tenant_id, principal_id=principal_id
    )
    is_read_only = any(c.negated_side_effect for c in cmp_node.constraints)

    # Filter by desired_dim if specified & specific
    if desired_dim and desired_dim not in (
        "general",
        "size",
        "greater",
        "less",
        "larger",
        "bigger",
        "smaller",
    ):
        left_dim = [m for m in left_meas if m.dimension == desired_dim]
        right_dim = [m for m in right_meas if m.dimension == desired_dim]
        if left_meas and right_meas and (not left_dim or not right_dim):
            l_dims = sorted({m.dimension for m in left_meas})
            r_dims = sorted({m.dimension for m in right_meas})
            ep = CognitiveEpistemicState(
                target_predicate=f"compare:{cmp_node.relation.value}",
                target_subject=f"{left_term}_vs_{right_term}",
                confidence=0.0,
                uncertainty=1.0,
                support_count=0,
                is_known=False,
                provenance="incompatible_dimensions",
            )
            return (
                f"Cannot evaluate '{cmp_node.dimension}' across incompatible or missing dimensions ({left_term}: {l_dims}, {right_term}: {r_dims}).",
                ep,
            )
        left_meas, right_meas = left_dim, right_dim

    if not left_meas or not right_meas:
        ep = CognitiveEpistemicState(
            target_predicate=f"compare:{cmp_node.relation.value}",
            target_subject=f"{left_term}_vs_{right_term}",
            confidence=0.0,
            uncertainty=1.0,
            support_count=0,
            is_known=False,
            provenance="insufficient_dimensional_evidence",
        )
        prefix = "Read-only comparison: " if is_read_only else ""
        return (
            f"{prefix}I do not have enough verified dimensional evidence for both '{left_term}' and '{right_term}'.",
            ep,
        )

    # Find matching shared dimension pair
    pair: tuple[NormalizedMeasurement, NormalizedMeasurement] | None = None
    for lm in left_meas:
        for rm in right_meas:
            if lm.dimension == rm.dimension:
                pair = (lm, rm)
                break
        if pair is not None:
            break

    if pair is None:
        ep = CognitiveEpistemicState(
            target_predicate=f"compare:{cmp_node.relation.value}",
            target_subject=f"{left_term}_vs_{right_term}",
            confidence=0.0,
            uncertainty=1.0,
            support_count=0,
            is_known=False,
            provenance="incompatible_dimensions",
        )
        return (
            f"Cannot compare '{left_term}' ({left_meas[0].dimension}) with '{right_term}' ({right_meas[0].dimension}): incompatible physical dimensions.",
            ep,
        )

    lm, rm = pair
    diff = lm.si_value - rm.si_value
    tol = 1e-9 * max(1.0, abs(lm.si_value), abs(rm.si_value))
    if cmp_node.relation == ComparisonRelation.GREATER_THAN:
        holds = diff > tol
    elif cmp_node.relation == ComparisonRelation.LESS_THAN:
        holds = diff < -tol
    elif cmp_node.relation in (ComparisonRelation.EQUAL_TO, ComparisonRelation.SAME_AS):
        holds = abs(diff) <= tol
    elif cmp_node.relation == ComparisonRelation.DIFFERENT_FROM:
        holds = abs(diff) > tol
    else:
        holds = True

    if cmp_node.relation == ComparisonRelation.COMPARE:
        rel_desc = ">" if diff > tol else ("<" if diff < -tol else "==")
        msg = (
            f"{left_term} ({lm.raw_value:g} {lm.raw_unit} = {lm.si_value:g} {lm.si_unit}) "
            f"{rel_desc} {right_term} ({rm.raw_value:g} {rm.raw_unit} = {rm.si_value:g} {rm.si_unit})."
        )
        ep = CognitiveEpistemicState(
            target_predicate=f"compare:{lm.dimension}",
            target_subject=f"{left_term}_vs_{right_term}",
            confidence=0.95,
            uncertainty=0.05,
            support_count=2,
            is_known=True,
            provenance="dimensional_comparison",
        )
        return msg, ep

    verdict = "Yes" if holds else "No"
    msg = (
        f"{verdict}, {left_term} is {lm.raw_value:g} {lm.raw_unit} ({lm.si_value:g} {lm.si_unit}) "
        f"vs {right_term} at {rm.raw_value:g} {rm.raw_unit} ({rm.si_value:g} {rm.si_unit})."
    )
    ep = CognitiveEpistemicState(
        target_predicate=f"compare:{cmp_node.relation.value}",
        target_subject=f"{left_term}_vs_{right_term}",
        confidence=0.95,
        uncertainty=0.05,
        support_count=2 if holds else 0,
        contradiction_count=0 if holds else 2,
        is_known=True,
        provenance="dimensional_comparison",
    )
    return msg, ep


# ── 4. Proposition / Quantifier / Report / Temporal Matching ─────────────


@dataclass(frozen=True)
class _PropositionSummary:
    predicate: str
    subject: str
    obj: str
    polarity: bool
    quantifier_kind: str
    exception_concept: str
    is_negated_scope: bool


def _full_entity_label(ent_or_ref: Any) -> str:
    if ent_or_ref is None:
        return ""
    raw = str(getattr(ent_or_ref, "raw_text", "") or "").strip()
    cname = str(getattr(ent_or_ref, "concept_name", "") or "").strip()
    base = raw if (raw and (not cname or cname.lower() in raw.lower())) else (cname or raw)
    props = getattr(ent_or_ref, "properties", None)
    extra = ""
    if isinstance(props, dict) and props:
        extra = " ".join(str(v) for v in props.values())
    elif isinstance(props, tuple) and props:
        extra = " ".join(str(v) for _, v in props)
    combined = f"{base} {extra}".strip() if extra and extra.lower() not in base.lower() else base
    return _norm_term(combined)


def _prop_from_ir(prop: PropositionIR) -> _PropositionSummary:
    subj_ent = prop.get_role("theme") or prop.get_role("agent")
    obj_ent = (
        prop.get_role("location")
        or prop.get_role("patient")
        or prop.get_role("recipient")
        or prop.get_role("instrument")
    )
    if subj_ent is not None and subj_ent.quantifier is not None and subj_ent.concept_name:
        subj_s = _norm_term(subj_ent.concept_name)
    else:
        subj_s = _full_entity_label(subj_ent)
    obj_s = ""
    if obj_ent is not None:
        obj_s = _norm_term(obj_ent.concept_name or obj_ent.raw_text or "")
        if not obj_s and obj_ent.properties:
            obj_s = _norm_term(" ".join(str(v) for _, v in sorted(obj_ent.properties)))
    q = subj_ent.quantifier if subj_ent is not None else None
    return _PropositionSummary(
        predicate=_norm_term(prop.predicate),
        subject=subj_s,
        obj=obj_s,
        polarity=bool(prop.polarity),
        quantifier_kind=q.kind.value if q is not None else QuantifierKind.NONE.value,
        exception_concept=_norm_term(q.exception_concept) if q and q.exception_concept else "",
        is_negated_scope=bool(q.is_negated_scope) if q is not None else False,
    )


def _prop_from_frame(frame: SemanticFrame) -> _PropositionSummary:
    subj_ref = frame.get_role(ThematicRole.THEME) or frame.get_role(ThematicRole.AGENT)
    is_spatial = (frame.predicate or "").startswith("located_") or frame.predicate in (
        "below",
        "above",
        "near",
    )
    obj_ref = (
        (frame.get_role(ThematicRole.LOCATION) or frame.get_role(ThematicRole.PATIENT))
        if is_spatial
        else (frame.get_role(ThematicRole.PATIENT) or frame.get_role(ThematicRole.LOCATION))
    )
    subj_s = _full_entity_label(subj_ref)
    obj_s = ""
    if obj_ref is not None:
        obj_s = _norm_term(obj_ref.concept_name or obj_ref.raw_text or "")
        if not obj_s and obj_ref.properties:
            obj_s = _norm_term(" ".join(str(v) for v in obj_ref.properties.values()))
    spec_q = (
        QuantifierKind.UNIVERSAL.value
        if subj_ref and subj_ref.specifier == "universal"
        else QuantifierKind.NONE.value
    )
    return _PropositionSummary(
        predicate=_norm_term(frame.predicate),
        subject=subj_s,
        obj=obj_s,
        polarity=bool(getattr(frame.metadata, "polarity", True)),
        quantifier_kind=spec_q,
        exception_concept="",
        is_negated_scope=False,
    )


def _preds_compatible(q_pred: str, a_pred: str) -> bool:
    if q_pred == a_pred:
        return True
    spatial_a = q_pred.replace("located ", "").strip()
    spatial_b = a_pred.replace("located ", "").strip()
    if spatial_a == spatial_b and spatial_a in ("on", "in", "at", "under", "above", "near"):
        return True
    # Keep taxonomic identity ("is a" / "type of") strictly separate from property ("is property" / "has property")
    tax_family = {"is a", "is_a", "a", "type of", "type_of", "kind of", "kind_of", "instance of"}
    if q_pred in tax_family and a_pred in tax_family:
        return True
    prop_family = {"is property", "is_property", "has property", "has_property", "property"}
    q_is_prop = q_pred in prop_family or q_pred.startswith("property ")
    a_is_prop = a_pred in prop_family or a_pred.startswith("property ")
    if q_is_prop and a_is_prop:
        return True
    return False


def _terms_match_class(query_subj: str, rule_subj: str) -> bool:
    qt = _term_tokens(query_subj)
    rt = _term_tokens(rule_subj)
    if not qt or not rt:
        return False
    return rt.issubset(qt) or qt.issubset(rt)


def _matches_prop(q: _PropositionSummary, cand: _PropositionSummary) -> bool:
    if not _preds_compatible(q.predicate, cand.predicate):
        return False
    if _term_tokens(q.obj) != _term_tokens(cand.obj) and not (
        _term_tokens(q.obj) <= _term_tokens(cand.obj)
    ):
        return False
    return _term_tokens(q.subject) == _term_tokens(cand.subject)


def _temporal_compatible(query_markers: dict[str, Any], node_markers: dict[str, Any]) -> bool:
    if not node_markers:
        return True
    q_scope = query_markers.get("scope_kind", "current")
    n_scope = node_markers.get("scope_kind", "current")
    if query_markers.get("has_present_cue") and n_scope == "historical":
        return False
    q_before = list(query_markers.get("before_years") or ())
    n_before = list(node_markers.get("before_years") or ())
    if q_scope == "historical" and q_before and n_before != q_before:
        return False
    q_in = [int(y) for y in (query_markers.get("in_years") or ())]
    n_in = [int(y) for y in (node_markers.get("in_years") or ())]
    if q_in and n_in and not (set(q_in) & set(n_in)):
        return False
    q_after = [int(y) for y in (query_markers.get("after_years") or ())]
    n_after = [int(y) for y in (node_markers.get("after_years") or ())]
    if q_after and n_after and set(q_after) != set(n_after):
        return False
    if q_in and n_before and min(q_in) >= max(int(y) for y in n_before):
        return False
    if q_in and n_after and max(q_in) <= min(int(y) for y in n_after):
        return False
    return True


def evaluate_meaning_query(
    gateway: Any,
    *,
    meaning: MeaningIR | None = None,
    frame: SemanticFrame | None = None,
    tenant_id: str = "default",
    principal_id: str = "",
) -> tuple[str, CognitiveEpistemicState] | None:
    """Evaluate compositional or standard queries against persisted lossless MeaningIR nodes."""
    # 1. Compositional QuestionSpec / ComparisonSpec routing
    if meaning is not None:
        root = meaning.root
        if isinstance(root, ComparisonSpec):
            return evaluate_comparison_query(
                gateway, root, tenant_id=tenant_id, principal_id=principal_id
            )
        if isinstance(root, QuestionSpec) and isinstance(root.body, ComparisonSpec):
            return evaluate_comparison_query(
                gateway, root.body, tenant_id=tenant_id, principal_id=principal_id
            )
        if isinstance(root, QuestionSpec) and isinstance(root.body, QuotationAttribution):
            return _evaluate_quotation_question(
                gateway, root.body, tenant_id=tenant_id, principal_id=principal_id
            )
        if (
            isinstance(root, QuestionSpec)
            and root.question_kind == "wh"
            and isinstance(root.body, PropositionIR)
        ):
            res_wh = _evaluate_wh_quotation_fallback(
                gateway, meaning.raw_text, tenant_id=tenant_id, principal_id=principal_id
            )
            if res_wh is not None:
                return res_wh

    q_summary: _PropositionSummary | None = None
    q_raw_text = ""
    q_tense = "present"
    if (
        meaning is not None
        and isinstance(meaning.root, QuestionSpec)
        and isinstance(meaning.root.body, PropositionIR)
    ):
        q_summary = _prop_from_ir(meaning.root.body)
        q_raw_text = meaning.raw_text
        q_tense = meaning.root.body.tense
    elif meaning is not None and isinstance(meaning.root, PropositionIR):
        q_summary = _prop_from_ir(meaning.root)
        q_raw_text = meaning.raw_text
        q_tense = meaning.root.tense
    elif frame is not None:
        q_summary = _prop_from_frame(frame)
        q_raw_text = getattr(frame.metadata, "raw_text", "") or ""
        q_tense = "past" if re.search(r"^\s*(?:was|were|did)\b", q_raw_text, re.I) else "present"

    if q_summary is None or not q_summary.subject:
        return None

    # Special WH quotation check for "What did Alice say?" when parsed via legacy SemanticFrame
    wh_rep = _evaluate_wh_quotation_fallback(
        gateway, q_raw_text, tenant_id=tenant_id, principal_id=principal_id
    )
    if wh_rep is not None:
        return wh_rep

    if frame is not None and frame.query_target not in ("verification", None):
        return None

    q_temporal = extract_temporal_markers(q_raw_text, q_tense)
    mir_nodes = _iter_tenant_meaning_nodes(gateway, tenant_id, principal_id=principal_id)
    if not mir_nodes:
        return None

    direct_pos = 0
    direct_neg = 0
    or_matches: list[str] = []
    report_matches: list[str] = []
    temporal_mismatches: list[str] = []
    quant_verdict: tuple[str, CognitiveEpistemicState] | None = None
    cond_blocks: list[str] = []

    def _collect_direct_assertions(node: MeaningNode, out_list: list[_PropositionSummary]) -> None:
        if isinstance(node, PropositionIR):
            out_list.append(_prop_from_ir(node))
        elif isinstance(node, CompoundClause) and node.operator in (
            LogicalOperator.AND,
            LogicalOperator.BUT,
            LogicalOperator.SEQ,
        ):
            for op in node.operands:
                _collect_direct_assertions(op, out_list)

    direct_facts: list[_PropositionSummary] = []
    for ev_node, mir in mir_nodes:
        props = ev_node.properties or {}
        if props.get("embedded_truth_asserted", False) and _temporal_compatible(
            q_temporal, props.get("temporal_markers") or {}
        ):
            _collect_direct_assertions(mir.root, direct_facts)

    has_compositional_source = False
    for ev_node, mir in mir_nodes:
        props = ev_node.properties or {}
        n_temporal = props.get("temporal_markers") or {}
        m_root = mir.root
        if mir.is_lossy_for_semantic_frame:
            has_compositional_source = True

        if isinstance(m_root, QuotationAttribution):
            emb = m_root.embedded_meaning
            if isinstance(emb, PropositionIR) and _matches_prop(q_summary, _prop_from_ir(emb)):
                spk = m_root.speaker_ref.concept_name or m_root.speaker_ref.raw_text or "someone"
                report_matches.append(f"{spk} ({m_root.reporting_verb})")
            continue

        if isinstance(m_root, CompoundClause) and m_root.operator == LogicalOperator.OR:
            for op in m_root.operands:
                if isinstance(op, PropositionIR) and _matches_prop(q_summary, _prop_from_ir(op)):
                    or_matches.append(mir.raw_text)
            continue

        if isinstance(m_root, ConditionalClause) and m_root.kind in (
            ConditionalKind.IF,
            ConditionalKind.UNLESS,
        ):
            if isinstance(m_root.consequent, PropositionIR) and _matches_prop(
                q_summary, _prop_from_ir(m_root.consequent)
            ):
                ant_satisfied = False
                if isinstance(m_root.condition, PropositionIR):
                    ant_prop = _prop_from_ir(m_root.condition)
                    ant_satisfied = any(
                        _matches_prop(ant_prop, df) and df.polarity == ant_prop.polarity
                        for df in direct_facts
                    )
                if m_root.kind == ConditionalKind.IF and ant_satisfied:
                    direct_pos += 1
                elif m_root.kind == ConditionalKind.UNLESS and not ant_satisfied:
                    cond_blocks.append(mir.raw_text)
                else:
                    cond_blocks.append(mir.raw_text)
            continue

        cand_props: list[_PropositionSummary] = []
        _collect_direct_assertions(m_root, cand_props)
        for cand in cand_props:
            # Quantified rules (except / no / not all)
            if cand.quantifier_kind in (
                QuantifierKind.UNIVERSAL.value,
                QuantifierKind.NEGATIVE.value,
            ):
                if not _preds_compatible(q_summary.predicate, cand.predicate):
                    continue
                if _term_tokens(q_summary.obj) != _term_tokens(cand.obj):
                    continue
                # "No blocks are red"
                if cand.quantifier_kind == QuantifierKind.NEGATIVE.value:
                    if _terms_match_class(q_summary.subject, cand.subject):
                        quant_verdict = (
                            f"No, universal negation holds ('{mir.raw_text.rstrip('.')}').",
                            CognitiveEpistemicState(
                                target_predicate=q_summary.predicate,
                                target_subject=q_summary.subject,
                                confidence=0.95,
                                uncertainty=0.05,
                                support_count=0,
                                contradiction_count=1,
                                is_known=True,
                                provenance="quantifier_negative",
                            ),
                        )
                    continue
                # "Not all blocks are red"
                if cand.is_negated_scope:
                    if re.search(r"\ball\b|\bevery\b", q_raw_text, re.I):
                        quant_verdict = (
                            f"No, '{mir.raw_text.rstrip('.')}'.",
                            CognitiveEpistemicState(
                                target_predicate=q_summary.predicate,
                                target_subject=q_summary.subject,
                                confidence=0.95,
                                uncertainty=0.05,
                                support_count=0,
                                contradiction_count=1,
                                is_known=True,
                                provenance="quantifier_not_all",
                            ),
                        )
                    elif _terms_match_class(q_summary.subject, cand.subject):
                        quant_verdict = (
                            f"Unknown: '{mir.raw_text.rstrip('.')}' does not determine every individual.",
                            CognitiveEpistemicState(
                                target_predicate=q_summary.predicate,
                                target_subject=q_summary.subject,
                                confidence=0.0,
                                uncertainty=1.0,
                                support_count=0,
                                is_known=False,
                                provenance="partial_quantifier_uncertainty",
                            ),
                        )
                    continue
                # "Every red block except the cracked one is on the shelf"
                exc_toks = _term_tokens(cand.exception_concept)
                q_subj_toks = _term_tokens(q_summary.subject)
                if exc_toks and exc_toks.issubset(q_subj_toks):
                    quant_verdict = (
                        f"No, '{q_summary.subject}' matches the exception '{cand.exception_concept}' in '{mir.raw_text.rstrip('.')}'.",
                        CognitiveEpistemicState(
                            target_predicate=q_summary.predicate,
                            target_subject=q_summary.subject,
                            confidence=0.92,
                            uncertainty=0.08,
                            support_count=0,
                            contradiction_count=1,
                            is_known=True,
                            provenance="quantifier_exception_excluded",
                        ),
                    )
                    continue
                if _terms_match_class(q_summary.subject, cand.subject):
                    quant_verdict = (
                        f"Yes, by universal rule '{mir.raw_text.rstrip('.')}'.",
                        CognitiveEpistemicState(
                            target_predicate=q_summary.predicate,
                            target_subject=q_summary.subject,
                            confidence=0.94,
                            uncertainty=0.06,
                            support_count=1,
                            is_known=True,
                            provenance="quantifier_universal",
                        ),
                    )
                continue

            if _matches_prop(q_summary, cand):
                if not _temporal_compatible(q_temporal, n_temporal):
                    temporal_mismatches.append(mir.raw_text)
                    continue
                if cand.polarity:
                    direct_pos += 1
                else:
                    direct_neg += 1

    if (direct_pos > 0 or direct_neg > 0) and (
        meaning is not None
        or has_compositional_source
        or any(m.properties.get("measurements") for m, _ in mir_nodes)
    ):
        if direct_pos > 0 and direct_neg == 0:
            return (
                f"Yes, {q_summary.subject} {q_summary.predicate.replace('_', ' ')} {q_summary.obj}.",
                CognitiveEpistemicState(
                    target_predicate=q_summary.predicate,
                    target_subject=q_summary.subject,
                    confidence=0.95,
                    uncertainty=0.05,
                    support_count=direct_pos,
                    is_known=True,
                    provenance="meaning_ir_direct",
                ),
            )
        if direct_neg > 0 and direct_pos == 0:
            return (
                f"No, {q_summary.subject} is not {q_summary.obj}.",
                CognitiveEpistemicState(
                    target_predicate=q_summary.predicate,
                    target_subject=q_summary.subject,
                    confidence=0.95,
                    uncertainty=0.05,
                    support_count=0,
                    contradiction_count=direct_neg,
                    is_known=True,
                    provenance="meaning_ir_direct_negation",
                ),
            )
        return (
            "Conflicting evidence exists for that claim.",
            CognitiveEpistemicState(
                target_predicate=q_summary.predicate,
                target_subject=q_summary.subject,
                confidence=0.5,
                uncertainty=0.5,
                support_count=direct_pos,
                contradiction_count=direct_neg,
                is_known=True,
                provenance="meaning_ir_conflict",
            ),
        )

    if quant_verdict is not None:
        return quant_verdict

    if temporal_mismatches:
        return (
            f"Only historical/differently-scoped evidence was recorded ('{temporal_mismatches[0].rstrip('.')}'), which does not verify current status.",
            CognitiveEpistemicState(
                target_predicate=q_summary.predicate,
                target_subject=q_summary.subject,
                confidence=0.0,
                uncertainty=1.0,
                is_known=False,
                provenance="temporal_scope_mismatch",
            ),
        )

    if or_matches:
        return (
            f"Unknown: '{q_summary.subject} {q_summary.predicate.replace('_', ' ')} {q_summary.obj}' only appeared as one alternative in a disjunction ('{or_matches[0].rstrip('.')}').",
            CognitiveEpistemicState(
                target_predicate=q_summary.predicate,
                target_subject=q_summary.subject,
                confidence=0.0,
                uncertainty=1.0,
                is_known=False,
                provenance="disjunctive_uncertainty",
            ),
        )

    if cond_blocks:
        return (
            f"Unknown: only a conditional rule applies ('{cond_blocks[0].rstrip('.')}'), and its condition is not verified.",
            CognitiveEpistemicState(
                target_predicate=q_summary.predicate,
                target_subject=q_summary.subject,
                confidence=0.0,
                uncertainty=1.0,
                is_known=False,
                provenance="conditional_antecedent_unverified",
            ),
        )

    if report_matches:
        return (
            f"Unverified: only reported by {', '.join(report_matches)}, not independently confirmed as true.",
            CognitiveEpistemicState(
                target_predicate=q_summary.predicate,
                target_subject=q_summary.subject,
                confidence=0.0,
                uncertainty=1.0,
                is_known=False,
                provenance="attributed_report_only",
            ),
        )

    return None


def _evaluate_quotation_question(
    gateway: Any, query_q: QuotationAttribution, *, tenant_id: str, principal_id: str = ""
) -> tuple[str, CognitiveEpistemicState]:
    target_spk = _norm_term(query_q.speaker_ref.concept_name or query_q.speaker_ref.raw_text)
    target_emb = (
        _prop_from_ir(query_q.embedded_meaning)
        if isinstance(query_q.embedded_meaning, PropositionIR)
        else None
    )
    for _ev, mir in _iter_tenant_meaning_nodes(gateway, tenant_id, principal_id=principal_id):
        if not isinstance(mir.root, QuotationAttribution):
            continue
        spk = _norm_term(mir.root.speaker_ref.concept_name or mir.root.speaker_ref.raw_text)
        if spk != target_spk:
            continue
        if target_emb is not None and isinstance(mir.root.embedded_meaning, PropositionIR):
            cand_emb = _prop_from_ir(mir.root.embedded_meaning)
            if _matches_prop(target_emb, cand_emb) and target_emb.polarity == cand_emb.polarity:
                return (
                    f"Yes, {mir.raw_text.rstrip('.')}.",
                    CognitiveEpistemicState(
                        target_predicate=f"reported:{mir.root.reporting_verb}",
                        target_subject=target_spk,
                        confidence=0.92,
                        uncertainty=0.08,
                        support_count=1,
                        is_known=True,
                        provenance="reported_attribution_match",
                    ),
                )
    return (
        f"No matching report from '{target_spk}' was found.",
        CognitiveEpistemicState(
            target_predicate=f"reported:{query_q.reporting_verb}",
            target_subject=target_spk,
            confidence=0.0,
            uncertainty=1.0,
            is_known=False,
            provenance="reported_attribution_miss",
        ),
    )


def _evaluate_wh_quotation_fallback(
    gateway: Any, raw_text: str, *, tenant_id: str, principal_id: str = ""
) -> tuple[str, CognitiveEpistemicState] | None:
    m = re.match(
        r"^\s*what\s+(?:did|does)\s+([a-zA-Z0-9_-]+)\s+(?:say|tell|report|mention|ask)\b",
        raw_text or "",
        re.IGNORECASE,
    )
    if not m:
        return None
    target_spk = _norm_term(m.group(1))
    reports: list[str] = []
    for _ev, mir in _iter_tenant_meaning_nodes(gateway, tenant_id, principal_id=principal_id):
        if isinstance(mir.root, QuotationAttribution):
            spk = _norm_term(mir.root.speaker_ref.concept_name or mir.root.speaker_ref.raw_text)
            if spk == target_spk:
                reports.append(mir.raw_text.rstrip("."))
    if reports:
        return (
            "; ".join(reports) + ".",
            CognitiveEpistemicState(
                target_predicate="reported:say",
                target_subject=target_spk,
                confidence=0.92,
                uncertainty=0.08,
                support_count=len(reports),
                is_known=True,
                provenance="reported_attribution_query",
            ),
        )
    return (
        f"No reported statement from '{target_spk}' is stored.",
        CognitiveEpistemicState(
            target_predicate="reported:say",
            target_subject=target_spk,
            confidence=0.0,
            uncertainty=1.0,
            is_known=False,
            provenance="reported_attribution_miss",
        ),
    )


def evaluate_meaning_with_runtime(
    gateway: Any,
    *,
    meaning: MeaningIR,
    tenant_id: str = "default",
    principal_id: str = "",
    strict_scope: bool = True,
) -> tuple[str, CognitiveEpistemicState, Any]:
    """Canonical NCIO-020 bridge: MeaningIR -> ReasoningProblem -> UnifiedReasoningRuntime -> TypedConclusion."""
    from hbllm.hcir.reasoning.operators.base import (
        EpistemicTruthValue,
        ProblemType,
        ReasoningProblem,
        ResultStatus,
    )
    from hbllm.hcir.reasoning.operators.registry import create_default_operator_registry
    from hbllm.hcir.reasoning.unified_runtime import UnifiedReasoningRuntime
    from hbllm.hcir.types import Scope

    graph = getattr(gateway, "_graph", None)
    if graph is None:
        return (
            "Insufficient graph state.",
            CognitiveEpistemicState(
                target_predicate="meaning_ir_runtime",
                target_subject=meaning.raw_text.strip(),
                confidence=0.0,
                uncertainty=1.0,
                is_known=False,
                provenance="missing_graph",
            ),
            None,
        )

    runtime = UnifiedReasoningRuntime(create_default_operator_registry())
    problem = ReasoningProblem(
        problem_id=f"mir_{meaning.meaning_id}",
        problem_type=ProblemType.EXPLANATION,
        description=meaning.raw_text.strip(),
    )
    trace = runtime.reason(
        graph,
        problem,
        scope=Scope(tenant_id=tenant_id),
        principal_id=principal_id or None,
        strict_scope=strict_scope,
    )
    final = trace.final_result
    if final is None or final.status in (ResultStatus.NO_RESULT, ResultStatus.ERROR):
        return (
            "No verified conclusion derivable from scoped knowledge.",
            CognitiveEpistemicState(
                target_predicate="meaning_ir_runtime",
                target_subject=meaning.raw_text.strip(),
                confidence=0.0,
                uncertainty=1.0,
                is_known=False,
                provenance="runtime_no_result",
            ),
            trace,
        )

    if final.conflicts or any(
        tc.truth_value == EpistemicTruthValue.CONFLICTED for tc in final.typed_conclusions
    ):
        return (
            "Conflicting evidence prevents asserting a single verified conclusion.",
            CognitiveEpistemicState(
                target_predicate="meaning_ir_runtime",
                target_subject=meaning.raw_text.strip(),
                confidence=0.0,
                uncertainty=1.0,
                contradiction_count=max(1, len(final.conflicts)),
                is_known=False,
                provenance="runtime_conflicted",
            ),
            trace,
        )

    claims = list(final.conclusions.get("derived_claims") or ())
    if not claims and final.typed_conclusions:
        claims = [
            f"{tc.identity.subject} {tc.identity.predicate} {tc.identity.object_value}".strip()
            for tc in final.typed_conclusions
        ]
    ans = "; ".join(claims) + "." if claims else "Reasoning complete."
    return (
        ans,
        CognitiveEpistemicState(
            target_predicate="meaning_ir_runtime",
            target_subject=meaning.raw_text.strip(),
            confidence=float(final.confidence),
            uncertainty=max(0.0, 1.0 - float(final.confidence)),
            support_count=max(1, len(final.evidence_refs)),
            is_known=bool(claims),
            provenance="unified_reasoning_runtime",
        ),
        trace,
    )


__all__ = [
    "NormalizedMeasurement",
    "build_meaning_ir_evidence_properties",
    "canonical_dimension",
    "evaluate_comparison_query",
    "evaluate_meaning_query",
    "evaluate_meaning_with_runtime",
    "extract_measurements_from_meaning",
    "extract_temporal_markers",
    "normalize_measurement",
]
