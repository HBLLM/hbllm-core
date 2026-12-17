"""Versioned Compositional MeaningIR & Span-Aware ParseResult (ADR 0019 / LICC-011 & 012).

Key Architectural Invariants:
1. Immutable & deterministic schema (`meaning_ir/v1`): canonical JSON & BLAKE2b digest.
2. Meaning != Truth and Meaning != Permission: no graph writes or execution at parse time.
3. No silent prefix truncation: ParseResult tracks `consumed_spans`, `unconsumed_spans`,
   and `token_coverage` so incomplete parses report PARTIAL / UNSUPPORTED explicitly.
4. Lossless `SemanticFrame` compatibility: `to_semantic_frame()` returns `None` for any
   nested, quantified, conditional, comparative, constrained, quoted, or compound meaning
   that cannot be represented without loss.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    LanguageErrorType,
    LanguageMetadata,
    SemanticFrame,
    ThematicRole,
)
from hbllm.hcir.language.core.tokenization import (
    SourceSpan,
    TokenizationResult,
    UnconsumedSpan,
)

MEANING_IR_SCHEMA_VERSION = "meaning_ir/v1"


class ParseStatus(StrEnum):
    """Explicit outcome of parsing an utterance into MeaningIR."""

    COMPLETE = "complete"
    PARTIAL = "partial"
    AMBIGUOUS = "ambiguous"
    UNSUPPORTED = "unsupported"
    INVALID = "invalid"


class IllocutionaryAct(StrEnum):
    """Distinct speech act categories — never conflated with permission or truth."""

    ASSERT = "assert"
    QUERY = "query"
    COMMAND = "command"
    REQUEST = "request"
    COMPARE = "compare"
    HYPOTHETICAL = "hypothetical"
    QUOTATION = "quotation"
    SOCIAL = "social"


class QuantifierKind(StrEnum):
    """Quantification scope kinds."""

    UNIVERSAL = "universal"
    EXISTENTIAL = "existential"
    NEGATIVE = "negative"
    NUMERIC = "numeric"
    DEFINITE = "definite"
    INDEFINITE = "indefinite"
    GENERIC = "generic"
    NONE = "none"


class LogicalOperator(StrEnum):
    """Compositional boolean / discourse combinators."""

    AND = "and"
    OR = "or"
    BUT = "but"
    SEQ = "seq"


class ConditionalKind(StrEnum):
    """Condition / exception / causal discourse connectives."""

    IF = "if"
    UNLESS = "unless"
    BECAUSE = "because"
    ALTHOUGH = "although"


class ComparisonRelation(StrEnum):
    """Comparison / comparison-request relations."""

    COMPARE = "compare"
    GREATER_THAN = "greater_than"
    LESS_THAN = "less_than"
    EQUAL_TO = "equal_to"
    SAME_AS = "same_as"
    DIFFERENT_FROM = "different_from"


@dataclass(frozen=True)
class QuantitySpec:
    """Numeric quantity and optional unit."""

    value: float
    comparator: str = "exact"  # "exact", "at_least", "at_most", "more_than", "less_than"
    unit: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"value": self.value, "comparator": self.comparator, "unit": self.unit}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantitySpec:
        return cls(
            value=float(data["value"]),
            comparator=str(data.get("comparator", "exact")),
            unit=str(data.get("unit", "")),
        )


@dataclass(frozen=True)
class QuantifierScope:
    """Explicit quantifier scope with optional exception filter."""

    kind: QuantifierKind
    variable: str = "?x0"
    quantity: QuantitySpec | None = None
    exception_concept: str | None = None
    exception_properties: tuple[tuple[str, str], ...] = ()
    is_negated_scope: bool = False  # e.g. "not all X"

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        var_out = _alpha_var(self.variable, alpha_map)
        return {
            "kind": self.kind.value,
            "variable": var_out,
            "quantity": self.quantity.to_dict() if self.quantity else None,
            "exception_concept": self.exception_concept,
            "exception_properties": [list(p) for p in self.exception_properties],
            "is_negated_scope": self.is_negated_scope,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuantifierScope:
        return cls(
            kind=QuantifierKind(data["kind"]),
            variable=str(data.get("variable", "?x0")),
            quantity=QuantitySpec.from_dict(data["quantity"]) if data.get("quantity") else None,
            exception_concept=data.get("exception_concept"),
            exception_properties=tuple(
                (str(p[0]), str(p[1])) for p in (data.get("exception_properties") or ())
            ),
            is_negated_scope=bool(data.get("is_negated_scope", False)),
        )


@dataclass(frozen=True)
class EntitySpec:
    """Compositional entity / class / event mention inside MeaningIR."""

    ref_id: str
    concept_name: str | None = None
    ontology_id: str = ""
    properties: tuple[tuple[str, str], ...] = ()
    quantifier: QuantifierScope | None = None
    plurality: str = "singular"  # "singular", "plural", "mass", "unknown"
    specifier: str = "definite"
    is_generic: bool = False
    is_event_ref: bool = False
    raw_text: str = ""
    span: SourceSpan | None = None
    modifiers: tuple[str, ...] = ()  # Relative clauses / PPs kept symbolically

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "ref_id": _alpha_var(self.ref_id, alpha_map),
            "concept_name": self.concept_name,
            "ontology_id": self.ontology_id,
            "properties": [list(p) for p in sorted(self.properties)],
            "quantifier": self.quantifier.to_dict(alpha_map=alpha_map) if self.quantifier else None,
            "plurality": self.plurality,
            "specifier": self.specifier,
            "is_generic": self.is_generic,
            "is_event_ref": self.is_event_ref,
            "raw_text": self.raw_text,
            "span": {"start": self.span.start, "end": self.span.end, "text": self.span.text}
            if self.span
            else None,
            "modifiers": list(self.modifiers),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EntitySpec:
        sp = data.get("span")
        return cls(
            ref_id=str(data["ref_id"]),
            concept_name=data.get("concept_name"),
            ontology_id=str(data.get("ontology_id", "")),
            properties=tuple((str(k), str(v)) for k, v in (data.get("properties") or ())),
            quantifier=(
                QuantifierScope.from_dict(data["quantifier"]) if data.get("quantifier") else None
            ),
            plurality=str(data.get("plurality", "singular")),
            specifier=str(data.get("specifier", "definite")),
            is_generic=bool(data.get("is_generic", False)),
            is_event_ref=bool(data.get("is_event_ref", False)),
            raw_text=str(data.get("raw_text", "")),
            span=SourceSpan(sp["start"], sp["end"], sp.get("text", "")) if sp else None,
            modifiers=tuple(str(m) for m in (data.get("modifiers") or ())),
        )


@dataclass(frozen=True)
class InstructionConstraint:
    """Explicit constraint attached to a command or request (e.g. 'without changing either')."""

    constraint_type: str  # "read_only", "without_mutation", "conditional_guard", "manner"
    description: str
    negated_side_effect: bool = False
    target_refs: tuple[str, ...] = ()

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "constraint_type": self.constraint_type,
            "description": self.description,
            "negated_side_effect": self.negated_side_effect,
            "target_refs": [_alpha_var(r, alpha_map) for r in self.target_refs],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InstructionConstraint:
        return cls(
            constraint_type=str(data["constraint_type"]),
            description=str(data["description"]),
            negated_side_effect=bool(data.get("negated_side_effect", False)),
            target_refs=tuple(str(r) for r in (data.get("target_refs") or ())),
        )


@dataclass(frozen=True)
class PropositionIR:
    """Atomic typed event or state proposition."""

    prop_id: str
    predicate: str
    ontology_id: str = ""
    roles: tuple[tuple[str, EntitySpec], ...] = ()
    polarity: bool = True
    tense: str = "present"
    aspect: str = "simple"
    modality: str = "none"  # "none", "can", "could", "must", "should", "may", "might", "would"
    scope_id: str = "root"
    modifiers: tuple[str, ...] = ()
    constraints: tuple[InstructionConstraint, ...] = ()
    span: SourceSpan | None = None

    def get_role(self, role: ThematicRole | str) -> EntitySpec | None:
        key = role.value if isinstance(role, ThematicRole) else str(role)
        for rname, spec in self.roles:
            if rname == key:
                return spec
        return None

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "node_type": "proposition",
            "prop_id": _alpha_var(self.prop_id, alpha_map),
            "predicate": self.predicate,
            "ontology_id": self.ontology_id,
            "roles": [[r, ent.to_dict(alpha_map=alpha_map)] for r, ent in self.roles],
            "polarity": self.polarity,
            "tense": self.tense,
            "aspect": self.aspect,
            "modality": self.modality,
            "scope_id": _alpha_var(self.scope_id, alpha_map),
            "modifiers": list(self.modifiers),
            "constraints": [c.to_dict(alpha_map=alpha_map) for c in self.constraints],
            "span": {"start": self.span.start, "end": self.span.end, "text": self.span.text}
            if self.span
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PropositionIR:
        sp = data.get("span")
        return cls(
            prop_id=str(data["prop_id"]),
            predicate=str(data["predicate"]),
            ontology_id=str(data.get("ontology_id", "")),
            roles=tuple((str(r), EntitySpec.from_dict(e)) for r, e in (data.get("roles") or ())),
            polarity=bool(data.get("polarity", True)),
            tense=str(data.get("tense", "present")),
            aspect=str(data.get("aspect", "simple")),
            modality=str(data.get("modality", "none")),
            scope_id=str(data.get("scope_id", "root")),
            modifiers=tuple(str(m) for m in (data.get("modifiers") or ())),
            constraints=tuple(
                InstructionConstraint.from_dict(c) for c in (data.get("constraints") or ())
            ),
            span=SourceSpan(sp["start"], sp["end"], sp.get("text", "")) if sp else None,
        )


@dataclass(frozen=True)
class ComparisonSpec:
    """Relational or imperative comparison meaning."""

    dimension: str
    relation: ComparisonRelation
    left_ref: EntitySpec
    right_ref: EntitySpec | None = None
    quantity: QuantitySpec | None = None
    constraints: tuple[InstructionConstraint, ...] = ()
    span: SourceSpan | None = None

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "node_type": "comparison",
            "dimension": self.dimension,
            "relation": self.relation.value,
            "left_ref": self.left_ref.to_dict(alpha_map=alpha_map),
            "right_ref": self.right_ref.to_dict(alpha_map=alpha_map) if self.right_ref else None,
            "quantity": self.quantity.to_dict() if self.quantity else None,
            "constraints": [c.to_dict(alpha_map=alpha_map) for c in self.constraints],
            "span": {"start": self.span.start, "end": self.span.end, "text": self.span.text}
            if self.span
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ComparisonSpec:
        sp = data.get("span")
        return cls(
            dimension=str(data["dimension"]),
            relation=ComparisonRelation(data["relation"]),
            left_ref=EntitySpec.from_dict(data["left_ref"]),
            right_ref=EntitySpec.from_dict(data["right_ref"]) if data.get("right_ref") else None,
            quantity=QuantitySpec.from_dict(data["quantity"]) if data.get("quantity") else None,
            constraints=tuple(
                InstructionConstraint.from_dict(c) for c in (data.get("constraints") or ())
            ),
            span=SourceSpan(sp["start"], sp["end"], sp.get("text", "")) if sp else None,
        )


@dataclass(frozen=True)
class InstructionPlanIR:
    """Explicit proposed action or read-only inspection plan (Meaning != Permission)."""

    action_predicate: str
    target_specs: tuple[EntitySpec, ...] = ()
    destination_spec: EntitySpec | None = None
    constraints: tuple[InstructionConstraint, ...] = ()
    modality: str = "directive"
    is_negated: bool = False
    is_hypothetical: bool = False
    is_reported: bool = False
    is_executable: bool = True
    span: SourceSpan | None = None

    def __post_init__(self) -> None:
        if (self.is_negated or self.is_hypothetical or self.is_reported) and self.is_executable:
            raise ValueError("Negated/hypothetical/reported InstructionPlanIR cannot be executable")

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "node_type": "instruction_plan",
            "action_predicate": self.action_predicate,
            "target_specs": [t.to_dict(alpha_map=alpha_map) for t in self.target_specs],
            "destination_spec": (
                self.destination_spec.to_dict(alpha_map=alpha_map)
                if self.destination_spec
                else None
            ),
            "constraints": [c.to_dict(alpha_map=alpha_map) for c in self.constraints],
            "modality": self.modality,
            "is_negated": self.is_negated,
            "is_hypothetical": self.is_hypothetical,
            "is_reported": self.is_reported,
            "is_executable": self.is_executable,
            "span": {"start": self.span.start, "end": self.span.end, "text": self.span.text}
            if self.span
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InstructionPlanIR:
        sp = data.get("span")
        return cls(
            action_predicate=str(data["action_predicate"]),
            target_specs=tuple(EntitySpec.from_dict(t) for t in (data.get("target_specs") or ())),
            destination_spec=(
                EntitySpec.from_dict(data["destination_spec"])
                if data.get("destination_spec")
                else None
            ),
            constraints=tuple(
                InstructionConstraint.from_dict(c) for c in (data.get("constraints") or ())
            ),
            modality=str(data.get("modality", "directive")),
            is_negated=bool(data.get("is_negated", False)),
            is_hypothetical=bool(data.get("is_hypothetical", False)),
            is_reported=bool(data.get("is_reported", False)),
            is_executable=bool(data.get("is_executable", True)),
            span=SourceSpan(sp["start"], sp["end"], sp.get("text", "")) if sp else None,
        )


@dataclass(frozen=True)
class ConditionalClause:
    """Conditional, unless, causal, or concessive relation over MeaningNodes."""

    kind: ConditionalKind
    condition: MeaningNode
    consequent: MeaningNode
    alternative: MeaningNode | None = None
    span: SourceSpan | None = None

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "node_type": "conditional",
            "kind": self.kind.value,
            "condition": self.condition.to_dict(alpha_map=alpha_map),
            "consequent": self.consequent.to_dict(alpha_map=alpha_map),
            "alternative": (
                self.alternative.to_dict(alpha_map=alpha_map) if self.alternative else None
            ),
            "span": {"start": self.span.start, "end": self.span.end, "text": self.span.text}
            if self.span
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConditionalClause:
        sp = data.get("span")
        return cls(
            kind=ConditionalKind(data["kind"]),
            condition=_node_from_dict(data["condition"]),
            consequent=_node_from_dict(data["consequent"]),
            alternative=_node_from_dict(data["alternative"]) if data.get("alternative") else None,
            span=SourceSpan(sp["start"], sp["end"], sp.get("text", "")) if sp else None,
        )


@dataclass(frozen=True)
class QuotationAttribution:
    """Reported speech or quoted clause attributed to a speaker (non-executing)."""

    speaker_ref: EntitySpec
    reporting_verb: str
    embedded_meaning: MeaningNode
    addressee_ref: EntitySpec | None = None
    tense: str = "past"
    is_question_report: bool = False
    span: SourceSpan | None = None

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "node_type": "quotation",
            "speaker_ref": self.speaker_ref.to_dict(alpha_map=alpha_map),
            "reporting_verb": self.reporting_verb,
            "embedded_meaning": self.embedded_meaning.to_dict(alpha_map=alpha_map),
            "addressee_ref": (
                self.addressee_ref.to_dict(alpha_map=alpha_map) if self.addressee_ref else None
            ),
            "tense": self.tense,
            "is_question_report": self.is_question_report,
            "span": {"start": self.span.start, "end": self.span.end, "text": self.span.text}
            if self.span
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuotationAttribution:
        sp = data.get("span")
        return cls(
            speaker_ref=EntitySpec.from_dict(data["speaker_ref"]),
            reporting_verb=str(data["reporting_verb"]),
            embedded_meaning=_node_from_dict(data["embedded_meaning"]),
            addressee_ref=(
                EntitySpec.from_dict(data["addressee_ref"]) if data.get("addressee_ref") else None
            ),
            tense=str(data.get("tense", "past")),
            is_question_report=bool(data.get("is_question_report", False)),
            span=SourceSpan(sp["start"], sp["end"], sp.get("text", "")) if sp else None,
        )


@dataclass(frozen=True)
class CompoundClause:
    """Coordinated multi-clause conjunction, disjunction, contrast, or sequence."""

    operator: LogicalOperator
    operands: tuple[MeaningNode, ...]
    span: SourceSpan | None = None

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "node_type": "compound",
            "operator": self.operator.value,
            "operands": [op.to_dict(alpha_map=alpha_map) for op in self.operands],
            "span": {"start": self.span.start, "end": self.span.end, "text": self.span.text}
            if self.span
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompoundClause:
        sp = data.get("span")
        return cls(
            operator=LogicalOperator(data["operator"]),
            operands=tuple(_node_from_dict(op) for op in (data.get("operands") or ())),
            span=SourceSpan(sp["start"], sp["end"], sp.get("text", "")) if sp else None,
        )


@dataclass(frozen=True)
class QuestionSpec:
    """Structured question node with target variables and embedded body."""

    question_kind: str  # "wh", "yes_no", "choice", "compare"
    query_target: str
    target_variables: tuple[str, ...] = ()
    body: MeaningNode | None = None
    span: SourceSpan | None = None

    def to_dict(self, *, alpha_map: dict[str, str] | None = None) -> dict[str, Any]:
        return {
            "node_type": "question",
            "question_kind": self.question_kind,
            "query_target": self.query_target,
            "target_variables": [_alpha_var(v, alpha_map) for v in self.target_variables],
            "body": self.body.to_dict(alpha_map=alpha_map) if self.body else None,
            "span": {"start": self.span.start, "end": self.span.end, "text": self.span.text}
            if self.span
            else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuestionSpec:
        sp = data.get("span")
        return cls(
            question_kind=str(data["question_kind"]),
            query_target=str(data["query_target"]),
            target_variables=tuple(str(v) for v in (data.get("target_variables") or ())),
            body=_node_from_dict(data["body"]) if data.get("body") else None,
            span=SourceSpan(sp["start"], sp["end"], sp.get("text", "")) if sp else None,
        )


MeaningNode = (
    PropositionIR
    | ConditionalClause
    | QuotationAttribution
    | CompoundClause
    | QuestionSpec
    | InstructionPlanIR
    | ComparisonSpec
)


def _alpha_var(name: str, alpha_map: dict[str, str] | None) -> str:
    if alpha_map is None:
        return name
    if name not in alpha_map:
        alpha_map[name] = f"?v{len(alpha_map)}"
    return alpha_map[name]


def _node_from_dict(data: dict[str, Any]) -> MeaningNode:
    nt = data.get("node_type")
    if nt == "proposition":
        return PropositionIR.from_dict(data)
    if nt == "conditional":
        return ConditionalClause.from_dict(data)
    if nt == "quotation":
        return QuotationAttribution.from_dict(data)
    if nt == "compound":
        return CompoundClause.from_dict(data)
    if nt == "question":
        return QuestionSpec.from_dict(data)
    if nt == "instruction_plan":
        return InstructionPlanIR.from_dict(data)
    if nt == "comparison":
        return ComparisonSpec.from_dict(data)
    raise ValueError(f"Unknown MeaningNode node_type: {nt!r}")


def _node_contains_lossy_construct(node: MeaningNode) -> bool:
    """Return True if *node* requires structure beyond a single flat SemanticFrame."""
    if isinstance(node, (ConditionalClause, QuotationAttribution, CompoundClause, ComparisonSpec)):
        return True
    if isinstance(node, InstructionPlanIR):
        if (
            node.constraints
            or node.is_negated
            or node.is_hypothetical
            or node.is_reported
            or len(node.target_specs) > 1
        ):
            return True
        return any(
            t.quantifier is not None and t.quantifier.kind != QuantifierKind.NONE
            for t in node.target_specs
        )
    if isinstance(node, QuestionSpec):
        if node.body is None or isinstance(node.body, (ConditionalClause, CompoundClause)):
            return True
        if isinstance(node.body, PropositionIR):
            return _node_contains_lossy_construct(node.body)
        return True
    if isinstance(node, PropositionIR):
        if node.constraints or node.modifiers or node.modality not in ("none", ""):
            return True
        seen_roles: set[str] = set()
        for rname, ent in node.roles:
            if rname in seen_roles:
                return True
            seen_roles.add(rname)
            if ent.modifiers:
                return True
            if ent.quantifier is not None and (
                ent.quantifier.kind
                in (QuantifierKind.UNIVERSAL, QuantifierKind.NEGATIVE, QuantifierKind.NUMERIC)
                or ent.quantifier.exception_concept is not None
                or ent.quantifier.is_negated_scope
            ):
                return True
        return False
    return True


@dataclass(frozen=True)
class MeaningIR:
    """Versioned, immutable compositional semantic representation (ADR 0019)."""

    meaning_id: str
    illocutionary_act: IllocutionaryAct
    raw_text: str
    language: str
    root: MeaningNode
    schema_version: str = MEANING_IR_SCHEMA_VERSION
    tense: str = "present"
    aspect: str = "simple"
    polarity: bool = True
    modality: str = "none"
    ontology_ids: tuple[str, ...] = ()
    source_spans: tuple[SourceSpan, ...] = ()
    confidence: float = 1.0
    grounding_status: str = "ungrounded"
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.schema_version != MEANING_IR_SCHEMA_VERSION:
            raise ValueError(f"Unsupported MeaningIR schema_version: {self.schema_version!r}")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not math.isfinite(float(self.confidence))
            or not (0.0 <= float(self.confidence) <= 1.0)
        ):
            raise ValueError(f"Invalid MeaningIR confidence: {self.confidence!r}")
        if isinstance(self.root, QuotationAttribution) and self.illocutionary_act in (
            IllocutionaryAct.COMMAND,
        ):
            raise ValueError("QuotationAttribution cannot carry IllocutionaryAct.COMMAND")

    @property
    def is_lossy_for_semantic_frame(self) -> bool:
        """True if collapsing to a flat SemanticFrame would discard semantic structure."""
        if self.illocutionary_act in (
            IllocutionaryAct.HYPOTHETICAL,
            IllocutionaryAct.QUOTATION,
            IllocutionaryAct.COMPARE,
        ):
            return True
        return _node_contains_lossy_construct(self.root)

    def to_canonical_dict(self, *, alpha_normalize: bool = False) -> dict[str, Any]:
        alpha_map: dict[str, str] | None = {} if alpha_normalize else None
        return {
            "schema_version": self.schema_version,
            "meaning_id": _alpha_var(self.meaning_id, alpha_map)
            if alpha_normalize
            else self.meaning_id,
            "illocutionary_act": self.illocutionary_act.value,
            "raw_text": self.raw_text,
            "language": self.language,
            "root": self.root.to_dict(alpha_map=alpha_map),
            "tense": self.tense,
            "aspect": self.aspect,
            "polarity": self.polarity,
            "modality": self.modality,
            "ontology_ids": sorted(self.ontology_ids),
            "source_spans": [
                {"start": s.start, "end": s.end, "text": s.text} for s in self.source_spans
            ],
            "confidence": round(float(self.confidence), 6),
            "grounding_status": self.grounding_status,
            "metadata": [list(m) for m in sorted(self.metadata)],
        }

    def to_canonical_json(self, *, alpha_normalize: bool = False) -> str:
        return json.dumps(
            self.to_canonical_dict(alpha_normalize=alpha_normalize),
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def canonical_digest(self) -> str:
        return hashlib.blake2b(self.to_canonical_json().encode("utf-8"), digest_size=32).hexdigest()

    def alpha_equivalent(self, other: MeaningIR) -> bool:
        """True if *other* has identical normalized structure modulo bound variable names."""
        d1 = self.to_canonical_dict(alpha_normalize=True)
        d2 = other.to_canonical_dict(alpha_normalize=True)
        d1.pop("meaning_id", None)
        d2.pop("meaning_id", None)
        return d1 == d2

    @classmethod
    def from_canonical_dict(cls, data: dict[str, Any]) -> MeaningIR:
        ver = str(data.get("schema_version", ""))
        if ver != MEANING_IR_SCHEMA_VERSION:
            raise ValueError(f"Cannot deserialize MeaningIR version {ver!r}")
        return cls(
            schema_version=ver,
            meaning_id=str(data["meaning_id"]),
            illocutionary_act=IllocutionaryAct(data["illocutionary_act"]),
            raw_text=str(data.get("raw_text", "")),
            language=str(data.get("language", "en")),
            root=_node_from_dict(data["root"]),
            tense=str(data.get("tense", "present")),
            aspect=str(data.get("aspect", "simple")),
            polarity=bool(data.get("polarity", True)),
            modality=str(data.get("modality", "none")),
            ontology_ids=tuple(str(o) for o in (data.get("ontology_ids") or ())),
            source_spans=tuple(
                SourceSpan(s["start"], s["end"], s.get("text", ""))
                for s in (data.get("source_spans") or ())
            ),
            confidence=float(data.get("confidence", 1.0)),
            grounding_status=str(data.get("grounding_status", "ungrounded")),
            metadata=tuple((str(k), str(v)) for k, v in (data.get("metadata") or ())),
        )

    @classmethod
    def from_canonical_json(cls, raw_json: str) -> MeaningIR:
        return cls.from_canonical_dict(json.loads(raw_json))

    def to_semantic_frame(self) -> SemanticFrame | None:
        """Convert to legacy SemanticFrame ONLY when lossless; otherwise return None."""
        if self.is_lossy_for_semantic_frame:
            return None

        meta = LanguageMetadata(
            language=self.language,
            raw_text=self.raw_text,
            tense=self.tense,
            aspect=self.aspect,
            polarity=self.polarity,
            evidentiality="reported"
            if self.illocutionary_act == IllocutionaryAct.QUOTATION
            else "direct",
        )

        if isinstance(self.root, InstructionPlanIR):
            args: dict[ThematicRole, EntityReference] = {}
            if self.root.target_specs:
                t0 = self.root.target_specs[0]
                args[ThematicRole.PATIENT] = EntityReference(
                    concept_name=t0.concept_name,
                    properties=dict(t0.properties),
                    specifier=t0.specifier,
                    raw_text=t0.raw_text,
                )
            if self.root.destination_spec is not None:
                d0 = self.root.destination_spec
                args[ThematicRole.DESTINATION] = EntityReference(
                    concept_name=d0.concept_name,
                    properties=dict(d0.properties),
                    specifier=d0.specifier,
                    raw_text=d0.raw_text,
                )
            return SemanticFrame(
                frame_type=FrameType.COMMAND,
                predicate=self.root.action_predicate,
                arguments=args,
                metadata=meta,
                provenance=self.schema_version,
            )

        prop: PropositionIR | None = None
        ftype = FrameType.ASSERTION
        q_target: str | None = None
        if isinstance(self.root, QuestionSpec) and isinstance(self.root.body, PropositionIR):
            prop = self.root.body
            ftype = FrameType.QUERY
            q_target = self.root.query_target
        elif isinstance(self.root, PropositionIR):
            prop = self.root
            ftype = (
                FrameType.SOCIAL
                if self.illocutionary_act == IllocutionaryAct.SOCIAL
                else FrameType.ASSERTION
            )
        if prop is None:
            return None

        args = {}
        for rname, spec in prop.roles:
            try:
                t_role = ThematicRole(rname)
            except ValueError:
                return None
            args[t_role] = EntityReference(
                concept_name=spec.concept_name,
                properties=dict(spec.properties),
                specifier=spec.specifier,
                raw_text=spec.raw_text,
            )
        meta.polarity = prop.polarity and self.polarity
        return SemanticFrame(
            frame_type=ftype,
            predicate=prop.predicate,
            arguments=args,
            query_target=q_target,
            metadata=meta,
            provenance=self.schema_version,
        )

    @classmethod
    def from_semantic_frame(cls, frame: SemanticFrame) -> MeaningIR:
        """Lift a valid legacy SemanticFrame deterministically into MeaningIR v1."""
        raw = frame.metadata.raw_text or frame.predicate or ""
        lang = frame.metadata.language or "en"
        digest_src = f"{lang}:{frame.frame_type.value}:{frame.predicate}:{raw}".encode()
        mid = f"mir_{hashlib.blake2b(digest_src, digest_size=8).hexdigest()}"

        roles: list[tuple[str, EntitySpec]] = []
        for idx, (role, ref) in enumerate(
            sorted(frame.arguments.items(), key=lambda kv: kv[0].value)
        ):
            roles.append(
                (
                    role.value,
                    EntitySpec(
                        ref_id=f"?e{idx}",
                        concept_name=ref.concept_name,
                        properties=tuple(
                            sorted((str(k), str(v)) for k, v in ref.properties.items())
                        ),
                        specifier=ref.specifier,
                        is_generic=(
                            ref.specifier == "indefinite" and frame.frame_type != FrameType.COMMAND
                        ),
                        raw_text=ref.raw_text,
                    ),
                )
            )

        if frame.frame_type == FrameType.COMMAND:
            is_rep = getattr(frame.metadata, "evidentiality", "direct") != "direct"
            is_neg = not bool(frame.metadata.polarity)
            t_specs = tuple(
                spec
                for rname, spec in roles
                if rname in (ThematicRole.PATIENT.value, ThematicRole.THEME.value)
            )
            dest = next(
                (
                    spec
                    for rname, spec in roles
                    if rname in (ThematicRole.DESTINATION.value, ThematicRole.LOCATION.value)
                ),
                None,
            )
            root: MeaningNode = InstructionPlanIR(
                action_predicate=frame.predicate or "act",
                target_specs=t_specs,
                destination_spec=dest,
                is_negated=is_neg,
                is_reported=is_rep,
                is_executable=not (is_neg or is_rep),
            )
            act = IllocutionaryAct.QUOTATION if is_rep else IllocutionaryAct.COMMAND
        elif frame.frame_type == FrameType.QUERY:
            prop = PropositionIR(
                prop_id="?p0",
                predicate=frame.predicate or "state",
                roles=tuple(roles),
                polarity=bool(frame.metadata.polarity),
                tense=frame.metadata.tense,
                aspect=frame.metadata.aspect,
            )
            root = QuestionSpec(
                question_kind="yes_no" if frame.query_target == "verification" else "wh",
                query_target=frame.query_target or "location",
                target_variables=("?e0",),
                body=prop,
            )
            act = IllocutionaryAct.QUERY
        else:
            root = PropositionIR(
                prop_id="?p0",
                predicate=frame.predicate or "state",
                roles=tuple(roles),
                polarity=bool(frame.metadata.polarity),
                tense=frame.metadata.tense,
                aspect=frame.metadata.aspect,
            )
            act = (
                IllocutionaryAct.SOCIAL
                if frame.frame_type == FrameType.SOCIAL
                else IllocutionaryAct.ASSERT
            )

        return cls(
            meaning_id=mid,
            illocutionary_act=act,
            raw_text=raw,
            language=lang,
            root=root,
            tense=frame.metadata.tense,
            aspect=frame.metadata.aspect,
            polarity=bool(frame.metadata.polarity),
        )


@dataclass(frozen=True)
class ParseCandidate:
    """One ranked syntactic/semantic interpretation candidate."""

    meaning: MeaningIR
    status: ParseStatus
    consumed_spans: tuple[SourceSpan, ...] = ()
    unconsumed_spans: tuple[UnconsumedSpan, ...] = ()
    token_coverage: float = 1.0
    derivation: tuple[str, ...] = ()
    confidence: float = 1.0
    missing_constraints: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParseResult:
    """Span-aware compositional parse envelope returned by LanguageParsers (LICC-012)."""

    raw_text: str
    language: str
    status: ParseStatus
    primary_meaning: MeaningIR | None = None
    alternatives: tuple[ParseCandidate, ...] = ()
    consumed_spans: tuple[SourceSpan, ...] = ()
    unconsumed_spans: tuple[UnconsumedSpan, ...] = ()
    token_coverage: float = 0.0
    missing_constraints: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    confidence: float = 0.0
    derivation: tuple[str, ...] = ()
    tokenization: TokenizationResult | None = None
    legacy_frame: SemanticFrame | None = None

    @property
    def is_complete(self) -> bool:
        return (
            self.status == ParseStatus.COMPLETE
            and self.primary_meaning is not None
            and not self.unconsumed_spans
        )

    @property
    def is_executable(self) -> bool:
        """Only complete, unambiguous MeaningIR with executable act may authorize execution."""
        if not self.is_complete or self.primary_meaning is None:
            return False
        if isinstance(self.primary_meaning.root, InstructionPlanIR):
            return self.primary_meaning.root.is_executable
        return self.primary_meaning.illocutionary_act in (
            IllocutionaryAct.ASSERT,
            IllocutionaryAct.QUERY,
            IllocutionaryAct.COMMAND,
        )

    def to_semantic_frame_or_error(self) -> SemanticFrame:
        """Return lossless SemanticFrame or explicit ERROR frame (never silent loss)."""
        if (
            self.legacy_frame is not None
            and not self.unconsumed_spans
            and self.status == ParseStatus.COMPLETE
        ):
            return self.legacy_frame
        if (
            self.legacy_frame is not None
            and self.legacy_frame.is_error
            and self.status == ParseStatus.UNSUPPORTED
        ):
            return self.legacy_frame

        if self.primary_meaning is not None and self.status == ParseStatus.COMPLETE:
            adapted = self.primary_meaning.to_semantic_frame()
            if adapted is not None:
                return adapted

        err_type = LanguageErrorType.UNRESOLVED_LANGUAGE
        detail = "; ".join(self.diagnostics) or self.status.value
        if self.status == ParseStatus.AMBIGUOUS:
            err_type = LanguageErrorType.AMBIGUOUS_REFERENCE
        elif self.status == ParseStatus.PARTIAL:
            err_type = LanguageErrorType.UNSUPPORTED_CONSTRUCTION
            if self.unconsumed_spans:
                tail = " ".join(u.text for u in self.unconsumed_spans)
                detail = f"{self.status.value}: unconsumed spans ({tail})"
        return SemanticFrame(
            frame_type=FrameType.ERROR,
            error_type=err_type,
            error_detail=detail,
            metadata=LanguageMetadata(language=self.language, raw_text=self.raw_text),
            provenance=MEANING_IR_SCHEMA_VERSION,
        )
