"""Declarative Language Profile Schema for Universal Cognitive Grammar.

Defines the typological, lexical, morphological, and realization properties of
any human language as a declarative data structure, allowing new languages to
be seeded and trained without changing cognitive core code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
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
    localized_messages: dict[str, str] = Field(default_factory=dict)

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
        "generate": "epistemic_calibrated_templates_and_response_plan",
        "translate": "meaning_ir_bilingual_v1",
        "dialogue": "verified_preflight_turn_context",
        "morphology": "grapheme_nfc_multisense_and_affix",
        "evaluation": "heldout_24_dev_15_b_dev_c_d",
    },
    "si": {
        "parse": "profile_universal_bounded",
        "generate": "profile_templates_verified",
        "translate": "meaning_ir_bilingual_v1",
        "dialogue": "script_routed_basic",
        "morphology": "unicode_grapheme_nfc_multisense",
        "evaluation": "multilingual_heldout_and_pkg_e",
    },
    "ta": {
        "parse": "profile_universal_bounded",
        "generate": "profile_templates_verified",
        "translate": "meaning_ir_bilingual_v1",
        "dialogue": "script_routed_basic",
        "morphology": "unicode_grapheme_nfc_multisense",
        "evaluation": "multilingual_heldout_and_pkg_e",
    },
    "de": {
        "parse": "profile_experimental",
        "generate": "profile_templates_unverified",
        "translate": "meaning_ir_experimental",
        "dialogue": "unsupported",
        "morphology": "profile_stemming_only",
        "evaluation": "p0_polarity_and_error_localization_only",
    },
    "fr": {
        "parse": "profile_experimental",
        "generate": "profile_templates_unverified",
        "translate": "meaning_ir_experimental",
        "dialogue": "unsupported",
        "morphology": "profile_stemming_only",
        "evaluation": "p0_polarity_and_error_localization_only",
    },
}


@dataclass(frozen=True)
class LanguageDetectionResult:
    """Script and language identification outcome with code-switching & ambiguity flags."""

    language: str
    confidence: float
    ambiguous: bool
    is_code_switched: bool
    scripts: dict[str, int]
    candidates: tuple[tuple[str, float], ...] = ()
    override_applied: bool = False


_DE_CUE_WORDS = frozenset(
    {"der", "die", "das", "ein", "eine", "ist", "sind", "und", "wo", "was", "nicht", "auf", "in"}
)
_FR_CUE_WORDS = frozenset(
    {
        "le",
        "la",
        "les",
        "un",
        "une",
        "est",
        "sont",
        "et",
        "où",
        "ou",
        "qu'est",
        "dans",
        "sur",
        "pas",
    }
)
_EN_CUE_WORDS = frozenset(
    {"the", "a", "an", "is", "are", "was", "and", "where", "what", "who", "not", "on", "in"}
)


def detect_language_with_confidence(
    text: str,
    *,
    explicit_override: str | None = None,
    supported_languages: Sequence[str] = ("en", "si", "ta", "de", "fr"),
) -> LanguageDetectionResult:
    """Identify script/language distribution accurately across en/si/ta/de/fr and mixed scripts."""
    if explicit_override and explicit_override.strip():
        ovr = explicit_override.strip().lower()
        return LanguageDetectionResult(
            language=ovr,
            confidence=1.0,
            ambiguous=False,
            is_code_switched=False,
            scripts={},
            candidates=((ovr, 1.0),),
            override_applied=True,
        )

    clean = (text or "").strip()
    if not clean:
        return LanguageDetectionResult(
            language="en",
            confidence=0.0,
            ambiguous=True,
            is_code_switched=False,
            scripts={},
            candidates=(("en", 0.0),),
        )

    si_chars = sum(1 for c in clean if "\u0d80" <= c <= "\u0dff")
    ta_chars = sum(1 for c in clean if "\u0b80" <= c <= "\u0bff")
    latin_chars = sum(
        1 for c in clean if ("A" <= c <= "Z") or ("a" <= c <= "z") or ("\u00c0" <= c <= "\u024f")
    )
    scripts: dict[str, int] = {}
    if si_chars:
        scripts["Sinhala"] = si_chars
    if ta_chars:
        scripts["Tamil"] = ta_chars
    if latin_chars:
        scripts["Latin"] = latin_chars

    active_scripts = sum(1 for v in scripts.values() if v > 0)
    is_code_switched = active_scripts >= 2
    total_alpha = max(1, si_chars + ta_chars + latin_chars)

    if si_chars > 0 or ta_chars > 0:
        if si_chars >= ta_chars and si_chars >= latin_chars * 0.25:
            conf = round(
                min(0.99, si_chars / float(total_alpha) + (0.2 if not is_code_switched else 0.0)), 4
            )
            return LanguageDetectionResult(
                language="si",
                confidence=conf,
                ambiguous=is_code_switched and abs(si_chars - latin_chars) <= 3,
                is_code_switched=is_code_switched,
                scripts=scripts,
                candidates=(("si", conf), ("en", round(latin_chars / float(total_alpha), 4)))
                if latin_chars
                else (("si", conf),),
            )
        if ta_chars > si_chars and ta_chars >= latin_chars * 0.25:
            conf = round(
                min(0.99, ta_chars / float(total_alpha) + (0.2 if not is_code_switched else 0.0)), 4
            )
            return LanguageDetectionResult(
                language="ta",
                confidence=conf,
                ambiguous=is_code_switched and abs(ta_chars - latin_chars) <= 3,
                is_code_switched=is_code_switched,
                scripts=scripts,
                candidates=(("ta", conf), ("en", round(latin_chars / float(total_alpha), 4)))
                if latin_chars
                else (("ta", conf),),
            )

    # Latin-script disambiguation across en / de / fr
    tokens = [w.strip(".,!?;:\"'()").lower() for w in clean.split() if w.strip(".,!?;:\"'()")]
    scores: dict[str, float] = {"en": 0.05, "de": 0.0, "fr": 0.0}
    for tok in tokens:
        if tok in _EN_CUE_WORDS:
            scores["en"] += 1.0
        if tok in _DE_CUE_WORDS or any(ch in tok for ch in "äöüß"):
            scores["de"] += 1.2 if any(ch in tok for ch in "äöüß") else 1.0
        if tok in _FR_CUE_WORDS or any(ch in tok for ch in "àâçéèêëîïôùûü"):
            scores["fr"] += 1.2 if any(ch in tok for ch in "àâçéèêëîïôùûü") else 1.0

    sup = {s.lower() for s in supported_languages}
    ranked = sorted(
        ((k, v) for k, v in scores.items() if k in sup or k == "en"),
        key=lambda kv: (-kv[1], 0 if kv[0] == "en" else 1, kv[0]),
    )
    top_lang, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    total_s = sum(v for _, v in ranked) or 1.0
    conf = round(max(0.35, min(0.98, top_score / total_s)), 4)
    ambiguous = len(tokens) <= 2 or (top_score > 0 and (top_score - second_score) <= 0.35)
    return LanguageDetectionResult(
        language=top_lang,
        confidence=conf,
        ambiguous=ambiguous,
        is_code_switched=is_code_switched,
        scripts=scripts,
        candidates=tuple((k, round(v / total_s, 4)) for k, v in ranked if v > 0),
    )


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
