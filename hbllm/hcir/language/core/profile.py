"""Declarative Language Profile Schema for Universal Cognitive Grammar.

Defines the typological, lexical, morphological, and realization properties of
any human language as a declarative data structure, allowing new languages to
be seeded and trained without changing cognitive core code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class TypologyConfig(BaseModel):
    """Typological parameters governing clausal syntax and word order."""

    word_order: Literal["SVO", "SOV", "VSO"] = "SVO"
    adposition_type: Literal["preposition", "postposition"] = "preposition"
    wh_movement: Literal["front", "in_situ"] = "front"
    yes_no_strategy: Literal["inversion", "particle", "tag"] = "inversion"
    copula_style: Literal["explicit_verb", "zero_copula", "postpositional_particle"] = (
        "explicit_verb"
    )
    has_articles: bool = True
    case_marking: bool = False  # e.g., accusative/dative suffixes or postpositions


class ClosedClassLexicon(BaseModel):
    """Closed-class functional vocabulary mapping surface tokens to HCIR constructs."""

    specifiers: dict[str, str] = Field(
        default_factory=dict
    )  # surface token -> "definite" | "indefinite" | "proximal" | "distal" | "generic"
    adpositions: dict[str, str] = Field(
        default_factory=dict
    )  # surface adposition -> HCIR relation predicate (e.g., "sur" -> "located_on")
    question_markers: dict[str, dict[str, str]] = Field(
        default_factory=dict
    )  # question word -> {"target": "location"|"cause"|"procedure"|"definition", "predicate": ...}
    question_particles: list[str] = Field(
        default_factory=list
    )  # particle markers for yes/no queries (e.g. "ද", "ஆ", "か")
    copula_forms: list[str] = Field(
        default_factory=list
    )  # copular verbs/particles (e.g. ["is", "are"], ["est", "sont"])
    command_verbs: dict[str, str] = Field(
        default_factory=dict
    )  # surface/lemma verb -> capability or action (e.g. "lister" -> "fs.list")
    polite_wrappers: list[str] = Field(
        default_factory=list
    )  # conversational prefixes to strip (e.g. ["s'il vous plaît", "please"])
    expository_markers: dict[str, list[str]] = Field(
        default_factory=dict
    )  # relation cues: "exemplification", "cause", "require", "enable", "because"
    concept_map: dict[str, str] = Field(
        default_factory=dict
    )  # language-neutral concept -> native surface noun (e.g. "ball" -> "බෝලය")
    color_map: dict[str, str] = Field(
        default_factory=dict
    )  # language-neutral property -> native surface word (e.g. "red" -> "රතු")


class MorphologyConfig(BaseModel):
    """Rule-based inflection and lemmatization parameters."""

    strip_suffixes: list[str] = Field(default_factory=list)
    strip_prefixes: list[str] = Field(default_factory=list)
    plural_endings: list[str] = Field(default_factory=list)
    stemming_rules: list[list[str]] = Field(
        default_factory=list
    )  # list of [target_suffix, replacement] pairs


class RealizationTemplates(BaseModel):
    """Surface realization templates for verbalizing cognitive states."""

    location_known: str = "{theme} is {adposition} {location}."
    location_probable: str = "{theme} is probably {adposition} {location}."
    location_plausible: str = "I think {theme} may be {adposition} {location}."
    location_uncertain: str = "I am not certain where {theme} is."
    location_unknown: str = "I do not know where {theme} is."
    insufficient_evidence: str = "There is not enough evidence to determine where {theme} is."
    insufficient_evidence_general: str = "I do not have enough evidence to determine {theme}."
    contradicted_evidence: str = "There is contradictory evidence regarding {theme}."
    verification_true: str = "Yes, {theme} is {adposition} {location}."
    verification_true_probable: str = "Yes, {theme} is probably {adposition} {location}."
    verification_true_plausible: str = "I think {theme} may be {adposition} {location}."
    verification_false: str = "No, {theme} is not {adposition} {location}."
    verification_false_probable: str = "No, {theme} is probably not {adposition} {location}."
    verification_false_plausible: str = "I do not think {theme} is {adposition} {location}."
    verification_uncertain: str = "I am not certain whether {theme} is {adposition} {location}."
    verification_unknown: str = "I do not know whether {theme} is {adposition} {location}."
    verification_contradicted: str = (
        "There is contradictory evidence regarding whether {theme} is {adposition} {location}."
    )
    definition_template: str = "{subject} is {definition}."
    cause_template: str = "{effect} occurs because {cause} occurs."
    procedure_template: str = "{target} requires {step}."
    command_receipt: str = "Goal accepted."
    understood_assertion: str = "Understood."
    assertion_acknowledged: str = "Understood."

    @model_validator(mode="after")
    def _validate_template_placeholders(self) -> RealizationTemplates:
        """Ensure template slots match safe expected variables without stray format fields."""
        allowed = {
            "theme",
            "location",
            "adposition",
            "subject",
            "definition",
            "effect",
            "cause",
            "target",
            "step",
        }
        import string

        fmt = string.Formatter()
        for fname in self.__class__.model_fields:
            tpl = getattr(self, fname)
            try:
                fields = {
                    field_name for _, field_name, _, _ in fmt.parse(tpl) if field_name is not None
                }
            except ValueError as exc:
                raise ValueError(f"Invalid template format in '{fname}': {exc}") from exc
            unknown = fields - allowed
            if unknown:
                raise ValueError(f"Unknown template placeholder(s) in '{fname}': {sorted(unknown)}")
        return self


class LanguageProfile(BaseModel):
    """Complete declarative definition of a natural language frontend for HCIR."""

    iso_code: str
    name: str
    profile_version: str = "1.0.0"
    typology: TypologyConfig = Field(default_factory=TypologyConfig)
    closed_class: ClosedClassLexicon = Field(default_factory=ClosedClassLexicon)
    morphology: MorphologyConfig = Field(default_factory=MorphologyConfig)
    templates: RealizationTemplates = Field(default_factory=RealizationTemplates)

    @classmethod
    def from_file(cls, path: Path | str) -> LanguageProfile:
        """Load a declarative language profile from a JSON file."""
        text = Path(path).read_text(encoding="utf-8")
        return cls.model_validate_json(text)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LanguageProfile:
        """Instantiate a profile from a Python dictionary."""
        return cls.model_validate(data)

    def to_file(self, path: Path | str) -> None:
        """Save profile to a JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.model_dump_json(indent=2), encoding="utf-8")


LANGUAGE_CAPABILITY_MATRIX: dict[str, dict[str, str]] = {
    "en": {
        "parse": "compositional_meaning_ir_v1",
        "generate": "epistemic_calibrated_templates",
        "translate": "frame_transfer_experimental",
        "dialogue": "verified_preflight_turn_context",
        "morphology": "grapheme_nfc_and_affix",
        "evaluation": "heldout_24_dev_15_b_dev",
    },
    "si": {
        "parse": "profile_universal_bounded",
        "generate": "profile_templates_verified",
        "translate": "frame_transfer_limited",
        "dialogue": "script_routed_basic",
        "morphology": "unicode_grapheme_nfc",
        "evaluation": "multilingual_heldout_subset",
    },
    "ta": {
        "parse": "profile_universal_bounded",
        "generate": "profile_templates_verified",
        "translate": "frame_transfer_limited",
        "dialogue": "script_routed_basic",
        "morphology": "unicode_grapheme_nfc",
        "evaluation": "multilingual_heldout_subset",
    },
    "de": {
        "parse": "profile_experimental",
        "generate": "profile_templates_unverified",
        "translate": "frame_transfer_experimental",
        "dialogue": "unsupported",
        "morphology": "profile_stemming_only",
        "evaluation": "p0_polarity_check_only",
    },
    "fr": {
        "parse": "profile_experimental",
        "generate": "profile_templates_unverified",
        "translate": "frame_transfer_experimental",
        "dialogue": "unsupported",
        "morphology": "profile_stemming_only",
        "evaluation": "p0_polarity_check_only",
    },
}


def get_language_capabilities(iso_code: str) -> dict[str, str]:
    """Return the verified capability matrix entry for *iso_code* without overclaiming."""
    return dict(
        LANGUAGE_CAPABILITY_MATRIX.get(
            (iso_code or "").strip().lower(),
            {
                "parse": "unsupported",
                "generate": "unsupported",
                "translate": "unsupported",
                "dialogue": "unsupported",
                "morphology": "unsupported",
                "evaluation": "none",
            },
        )
    )
