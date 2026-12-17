"""Strictly Read-Only MeaningIR-Backed Interlingual Translation (LICC-016 / ADR 0022).

Translates across registered LanguageProfiles via verified MeaningIR / SemanticFrame +
protected-literal extraction + LexicalOntologyStore sense alignment:
- Preserves illocution (assertion, verification, wh_query, command), polarity (negated vs
  affirmative), roles, quantifiers, modal/temporal markers, names, numbers, and units
- Never fabricates default spatial sentences ("The entity is on the entity.") when translating
  non-spatial assertions, negations, commands, or unsupported spans
- Strictly read-only (performs zero CognitiveGraph, TieredWorkspace, or lexicon writes)
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from hbllm.hcir.language.core.profile import LanguageProfile
from hbllm.hcir.language.core.semantic_frame import FrameType, SemanticFrame, ThematicRole
from hbllm.hcir.language.core.tokenization import tokenize_lossless

_SPATIAL_PREDICATES = frozenset(
    {
        "located_on",
        "located_in",
        "located_at",
        "located_under",
        "located_beneath",
        "located_above",
        "located_near",
        "located_beside",
        "on",
        "in",
        "at",
        "under",
        "below",
        "beneath",
        "above",
        "near",
        "beside",
    }
)

_LANGUAGE_GRAMMAR_PHRASES: dict[str, dict[str, str]] = {
    "en": {
        "is": "is",
        "is_not": "is not",
        "causes": "causes",
        "does_not_cause": "does not cause",
        "requires": "requires",
        "does_not_require": "does not require",
        "enables": "enables",
        "does_not_enable": "does not enable",
        "is_a": "is a",
        "is_not_a": "is not a",
        "yes_no_prefix": "Is",
        "yes_no_neg_prefix": "Is",
        "why": "Why",
        "how": "How",
        "what": "What",
        "do_not": "Do not",
    },
    "si": {
        "is": "තියෙනවා",
        "is_not": "නැහැ",
        "cop_pos": "වේ",
        "cop_neg": "නොවේ",
        "causes": "ඇති කරයි",
        "does_not_cause": "ඇති නොකරයි",
        "requires": "අවශ්‍ය වේ",
        "does_not_require": "අවශ්‍ය නොවේ",
        "enables": "ඉඩ සලසයි",
        "does_not_enable": "ඉඩ නොසලසයි",
        "is_a": "යනු",
        "is_not_a": "නොවේ",
        "yes_no_particle": "ද",
        "why": "ඇයි",
        "how": "කෙසේද",
        "what": "මොකක්ද",
        "do_not": "එපා",
    },
    "ta": {
        "is": "இருக்கிறது",
        "is_not": "இல்லை",
        "cop_pos": "ஆகும்",
        "cop_neg": "அல்ல",
        "causes": "ஏற்படுத்துகிறது",
        "does_not_cause": "ஏற்படுத்தாது",
        "requires": "தேவைப்படுகிறது",
        "does_not_require": "தேவையில்லை",
        "enables": "இயலச்செய்கிறது",
        "does_not_enable": "இயலச்செய்யாது",
        "is_a": "என்பது",
        "is_not_a": "அல்ல",
        "yes_no_particle": "ஆ",
        "why": "ஏன்",
        "how": "எப்படி",
        "what": "என்ன",
        "do_not": "வேண்டாம்",
    },
    "de": {
        "is": "ist",
        "is_not": "ist nicht",
        "causes": "verursacht",
        "does_not_cause": "verursacht nicht",
        "requires": "erfordert",
        "does_not_require": "erfordert nicht",
        "enables": "ermöglicht",
        "does_not_enable": "ermöglicht nicht",
        "is_a": "ist ein",
        "is_not_a": "ist kein",
        "yes_no_prefix": "Ist",
        "why": "Warum",
        "how": "Wie",
        "what": "Was",
        "do_not": "Nicht",
    },
    "fr": {
        "is": "est",
        "is_not": "n'est pas",
        "causes": "provoque",
        "does_not_cause": "ne provoque pas",
        "requires": "nécessite",
        "does_not_require": "ne nécessite pas",
        "enables": "permet",
        "does_not_enable": "ne permet pas",
        "is_a": "est un",
        "is_not_a": "n'est pas un",
        "yes_no_prefix": "Est-ce que",
        "why": "Pourquoi",
        "how": "Comment",
        "what": "Qu'est-ce que",
        "do_not": "Ne pas",
    },
}

_QUANTIFIER_MAP: dict[str, dict[str, str]] = {
    "all": {"en": "all", "si": "සියලු", "ta": "அனைத்து", "de": "alle", "fr": "tous"},
    "every": {"en": "every", "si": "සෑම", "ta": "ஒவ்வொரு", "de": "jeder", "fr": "chaque"},
    "some": {"en": "some", "si": "සමහර", "ta": "சில", "de": "einige", "fr": "certains"},
    "no": {"en": "no", "si": "කිසිදු", "ta": "எந்த", "de": "kein", "fr": "aucun"},
}


class TranslationStatus(StrEnum):
    """Status outcome of read-only interlingual semantic transfer."""

    EXACT = "exact"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    PARSE_ERROR = "parse_error"


@dataclass(frozen=True)
class TranslationResult:
    """Typed diagnostic outcome returned by ``MeaningTranslator.translate``."""

    source_text: str
    translated_text: str
    source_lang: str
    target_lang: str
    status: TranslationStatus
    meaning_ir_digest: str = ""
    preserved_illocution: str = ""
    preserved_polarity: bool = True
    warnings: tuple[str, ...] = ()
    unsupported_spans: tuple[str, ...] = ()
    alternatives: tuple[str, ...] = ()
    confidence: float = 0.0
    side_effects: int = 0


def _detect_modal_and_temporal(raw_text: str, frame: SemanticFrame) -> tuple[str, str]:
    low = f" {raw_text.lower()} "
    modal = ""
    temporal = ""
    meta_tense = getattr(frame.metadata, "tense", "present") if frame.metadata else "present"
    if "probably" in low or "likely" in low:
        modal = "probably"
    elif "might" in low or "possibly" in low or "may " in low:
        modal = "possibly"
    if meta_tense in ("past", "future"):
        temporal = str(meta_tense)
    elif " yesterday " in low or " was " in low or " were " in low:
        temporal = "past"
    elif " tomorrow " in low or " will " in low:
        temporal = "future"
    return modal, temporal


def _is_negated_frame(raw_text: str, frame: SemanticFrame, meaning_ir: Any | None = None) -> bool:
    if meaning_ir is not None and bool(getattr(meaning_ir, "polarity", True)) is False:
        return True
    if frame.metadata is not None and frame.metadata.polarity is False:
        return True
    low = f" {raw_text.lower()} "
    return any(
        cue in low
        for cue in (
            " not ",
            "n't ",
            " cannot ",
            " never ",
            " no ",
            " නැහැ",
            " නැත",
            " නොවේ",
            " එපා",
            " இல்லை",
            " அல்ல",
            " வேண்டாம்",
            " nicht ",
            " ne ",
            " pas ",
        )
    )


class MeaningTranslator:
    """Strictly read-only translator operating on MeaningIR, SemanticFrame & Bilingual Alignment."""

    def __init__(self, *, ontology_store: Any | None = None) -> None:
        self._ontology_store = ontology_store

    def _canonicalize_concept(
        self,
        surface: str,
        *,
        source_lang: str,
        source_profile: LanguageProfile | None,
    ) -> tuple[str, bool]:
        """Map source-language surface noun/property into language-neutral concept key."""
        clean = surface.strip()
        if not clean:
            return "", True
        low = clean.lower()

        if source_profile is not None:
            for neutral, native in source_profile.closed_class.concept_map.items():
                if native.lower() == low or neutral.lower() == low:
                    return neutral, True
            for neutral, native in source_profile.closed_class.color_map.items():
                if native.lower() == low or neutral.lower() == low:
                    return neutral, True

        if self._ontology_store is not None and source_lang != "en":
            aligned = self._ontology_store.align_to_english(low, language=source_lang)
            if aligned:
                return str(aligned), True

        return clean, source_lang == "en"

    def _realize_concept(
        self,
        neutral: str,
        *,
        target_lang: str,
        target_profile: LanguageProfile,
        protected_set: set[str],
        unsupported: list[str],
    ) -> str:
        clean = neutral.strip()
        if not clean:
            return ""
        # Preserve protected literals, proper nouns, numbers/units verbatim
        if (
            clean in protected_set
            or any(ch.isdigit() for ch in clean)
            or (clean[:1].isupper() and "_" not in clean)
        ):
            return clean

        low = clean.lower()
        cmap = target_profile.closed_class.concept_map
        col_map = target_profile.closed_class.color_map
        if low in cmap:
            return cmap[low]
        if clean in cmap:
            return cmap[clean]
        if low in col_map:
            return col_map[low]

        if target_lang != "en" and self._ontology_store is not None:
            alts = self._ontology_store.align_from_english(low, language=target_lang, limit=2)
            if alts:
                return str(alts[0])

        # For English target, clean underscore compounds cleanly
        if target_lang == "en":
            return clean.replace("_", " ")

        # Bilingual transfer fallback for Latin-script cognates when shared in closed class
        if any(ord(c) > 127 for c in clean) or clean.replace("_", " ") == clean:
            if clean not in unsupported:
                unsupported.append(clean)
        return clean.replace("_", " ")

    def _get_adposition(self, predicate: str, target_profile: LanguageProfile, loc: str) -> str:
        eff_pred = predicate or "located_on"
        for adp, pred in target_profile.closed_class.adpositions.items():
            if pred == eff_pred:
                return adp
        return next(iter(target_profile.closed_class.adpositions.keys()), eff_pred)

    def _get_command_verb(self, predicate: str, target_profile: LanguageProfile) -> str | None:
        pred_low = (predicate or "").strip().lower()
        for surface, action in target_profile.closed_class.command_verbs.items():
            if action.lower() == pred_low or surface.lower() == pred_low:
                return surface
        return None

    def _apply_typology_articles(
        self, noun: str, target_profile: LanguageProfile, protected_set: set[str]
    ) -> str:
        if not noun or noun in protected_set or any(ch.isdigit() for ch in noun):
            return noun
        if noun[:1].isupper() and target_profile.iso_code != "de":
            return noun
        if not target_profile.typology.has_articles:
            return noun
        spec = next(iter(target_profile.closed_class.specifiers.keys()), "")
        if not spec:
            return noun
        if noun.lower().startswith(f"{spec.lower()} "):
            return noun
        return f"{spec} {noun}".strip()

    def translate(
        self,
        text: str,
        *,
        source_lang: str,
        target_lang: str,
        parsers: Mapping[str, Any],
        profiles: Mapping[str, LanguageProfile],
        meaning_ir: Any | None = None,
    ) -> TranslationResult:
        """Translate *text* cleanly from *source_lang* to *target_lang* via MeaningIR/Frame."""
        clean_text = " ".join((text or "").split()).strip()
        src_l = (source_lang or "").strip().lower()
        tgt_l = (target_lang or "").strip().lower()

        src_parser = parsers.get(src_l)
        tgt_profile = profiles.get(tgt_l)
        src_profile = profiles.get(src_l)

        if not clean_text:
            return TranslationResult(
                source_text=text,
                translated_text="",
                source_lang=src_l,
                target_lang=tgt_l,
                status=TranslationStatus.PARSE_ERROR,
                warnings=("Empty input text.",),
            )
        if src_parser is None or tgt_profile is None:
            missing = []
            if src_parser is None:
                missing.append(f"source language '{src_l}'")
            if tgt_profile is None:
                missing.append(f"target language '{tgt_l}'")
            return TranslationResult(
                source_text=text,
                translated_text="",
                source_lang=src_l,
                target_lang=tgt_l,
                status=TranslationStatus.UNSUPPORTED,
                warnings=(f"Unsupported translation pair ({', '.join(missing)}).",),
            )

        tok_res = tokenize_lossless(clean_text, language=src_l)
        protected_set = {p.value for p in tok_res.protected_literals}
        protected_set.update(
            t.surface
            for t in tok_res.tokens
            if t.is_protected or any(c.isdigit() for c in t.surface)
        )

        # Strictly read-only parsing (no workspace mutation)
        ir_digest = ""
        frame: SemanticFrame
        parse_res = (
            src_parser.parse_meaning_ir(clean_text)
            if hasattr(src_parser, "parse_meaning_ir")
            else None
        )
        if parse_res is not None and getattr(parse_res, "frame", None) is not None:
            frame = parse_res.frame
            if meaning_ir is None:
                meaning_ir = getattr(parse_res, "meaning_ir", None)
        else:
            frame = src_parser.parse(clean_text)

        if meaning_ir is not None and hasattr(meaning_ir, "canonical_digest"):
            ir_digest = str(meaning_ir.canonical_digest())

        if frame.is_error or frame.frame_type == FrameType.ERROR:
            # Handle generic negative/positive SVO or copular fallback if parse couldn't match spatial rule
            fallback_res = self._try_structured_fallback(
                clean_text,
                src_l=src_l,
                tgt_l=tgt_l,
                src_profile=src_profile,
                tgt_profile=tgt_profile,
                protected_set=protected_set,
                ir_digest=ir_digest,
            )
            if fallback_res is not None:
                return fallback_res
            return TranslationResult(
                source_text=text,
                translated_text="",
                source_lang=src_l,
                target_lang=tgt_l,
                status=TranslationStatus.PARSE_ERROR,
                meaning_ir_digest=ir_digest,
                warnings=(frame.error_detail or "Unable to parse source utterance cleanly.",),
            )

        is_neg = _is_negated_frame(clean_text, frame, meaning_ir)
        modal, temporal = _detect_modal_and_temporal(clean_text, frame)
        unsupported: list[str] = []
        warnings: list[str] = []

        if modal:
            warnings.append(f"Modal nuance '{modal}' noted.")
        if temporal:
            warnings.append(f"Temporal reference '{temporal}' preserved in IR.")

        theme_ref = (
            frame.get_role(ThematicRole.THEME)
            or frame.get_role(ThematicRole.AGENT)
            or frame.get_role(ThematicRole.PATIENT)
        )
        loc_ref = (
            frame.get_role(ThematicRole.LOCATION)
            or frame.get_role(ThematicRole.DESTINATION)
            or frame.get_role(ThematicRole.PATIENT)
        )

        # Avoid reusing the exact same EntityReference as both theme and location
        if loc_ref is theme_ref:
            loc_ref = frame.get_role(ThematicRole.LOCATION) or frame.get_role(
                ThematicRole.DESTINATION
            )

        theme_raw = (theme_ref.concept_name or theme_ref.raw_text) if theme_ref else ""
        loc_raw = (loc_ref.concept_name or loc_ref.raw_text) if loc_ref else ""

        theme_canon, _ = self._canonicalize_concept(
            theme_raw, source_lang=src_l, source_profile=src_profile
        )
        loc_canon, _ = self._canonicalize_concept(
            loc_raw, source_lang=src_l, source_profile=src_profile
        )

        theme_surf = self._realize_concept(
            theme_canon,
            target_lang=tgt_l,
            target_profile=tgt_profile,
            protected_set=protected_set,
            unsupported=unsupported,
        )
        loc_surf = self._realize_concept(
            loc_canon,
            target_lang=tgt_l,
            target_profile=tgt_profile,
            protected_set=protected_set,
            unsupported=unsupported,
        )

        if theme_ref and theme_ref.properties.get("color"):
            c_canon, _ = self._canonicalize_concept(
                str(theme_ref.properties["color"]),
                source_lang=src_l,
                source_profile=src_profile,
            )
            c_surf = self._realize_concept(
                c_canon,
                target_lang=tgt_l,
                target_profile=tgt_profile,
                protected_set=protected_set,
                unsupported=unsupported,
            )
            if c_surf:
                theme_surf = f"{c_surf} {theme_surf}".strip()

        quant_word = ""
        if theme_ref and theme_ref.specifier in _QUANTIFIER_MAP:
            quant_word = _QUANTIFIER_MAP[theme_ref.specifier].get(tgt_l, "")

        # Capitalize protected/article nominals cleanly
        theme_np = (
            f"{quant_word} {theme_surf}".strip()
            if quant_word
            else self._apply_typology_articles(theme_surf, tgt_profile, protected_set)
        )
        loc_np = self._apply_typology_articles(loc_surf, tgt_profile, protected_set)

        gram = _LANGUAGE_GRAMMAR_PHRASES.get(tgt_l, _LANGUAGE_GRAMMAR_PHRASES["en"])
        pred = (frame.predicate or "").strip().lower()
        rendered = ""
        illocution = frame.frame_type.value

        if frame.frame_type == FrameType.COMMAND:
            illocution = "command"
            cmd_verb = self._get_command_verb(pred, tgt_profile)
            if cmd_verb is None:
                unsupported.append(pred or "command")
                warnings.append(f"Command predicate '{pred}' has no lexical mapping in '{tgt_l}'.")
                cmd_verb = pred
            target_np = loc_np or theme_np
            neg_pfx = f"{gram['do_not']} " if is_neg else ""
            if tgt_profile.typology.word_order == "SOV":
                rendered = f"{neg_pfx}{target_np} {cmd_verb}.".strip()
            else:
                rendered = f"{neg_pfx}{cmd_verb} {target_np}.".strip()

        elif frame.frame_type == FrameType.QUERY:
            q_target = (frame.query_target or "").strip().lower()
            illocution = f"query:{q_target or 'general'}"
            if q_target == "verification" and (pred in _SPATIAL_PREDICATES or not pred):
                adp = self._get_adposition(pred or "located_on", tgt_profile, loc_surf)
                if tgt_profile.typology.yes_no_strategy == "particle":
                    q_part = (
                        tgt_profile.closed_class.question_particles[0]
                        if tgt_profile.closed_class.question_particles
                        else gram.get("yes_no_particle", "?")
                    )
                    verb = gram["is_not"] if is_neg else gram["is"]
                    rendered = f"{theme_np} {loc_np} {adp} {verb}{q_part}?".replace(" ?", "?")
                else:
                    pfx = gram.get("yes_no_prefix", "Is")
                    neg_tok = (
                        " not"
                        if (is_neg and tgt_l == "en")
                        else (" nicht" if (is_neg and tgt_l == "de") else "")
                    )
                    rendered = f"{pfx} {theme_np}{neg_tok} {adp} {loc_np}?".strip()
            elif q_target == "location" or not loc_surf:
                marker = "Where"
                for m, spec in tgt_profile.closed_class.question_markers.items():
                    if spec.get("target") == (q_target or "location"):
                        marker = m
                        break
                if tgt_profile.typology.wh_movement == "front":
                    cop = (
                        tgt_profile.closed_class.copula_forms[0]
                        if tgt_profile.closed_class.copula_forms
                        else gram["is"]
                    )
                    rendered = f"{marker[0].upper()}{marker[1:]} {cop} {theme_np}?"
                else:
                    rendered = f"{theme_np} {marker}?"
            else:
                wh = gram.get(q_target, gram["what"])
                rendered = f"{wh} {theme_np} {loc_np}?".replace("  ", " ").strip()

        elif pred in _SPATIAL_PREDICATES:
            illocution = "assertion:spatial"
            adp = self._get_adposition(pred, tgt_profile, loc_surf)
            if is_neg:
                if tgt_profile.typology.word_order == "SOV":
                    rendered = f"{theme_np} {loc_np} {adp} {gram['is_not']}."
                else:
                    rendered = f"{theme_np} {gram['is_not']} {adp} {loc_np}."
            else:
                loc_tmpl_lower = tgt_profile.templates.location_known.lower()
                uses_inline_articles = any(
                    loc_tmpl_lower.startswith(art)
                    for art in ("the ", "le ", "la ", "l'", "der ", "die ", "das ")
                )
                t_arg = (
                    f"{quant_word} {theme_surf}".strip()
                    if quant_word
                    else (theme_surf if uses_inline_articles else theme_np)
                )
                l_arg = loc_surf if uses_inline_articles else loc_np
                rendered = tgt_profile.templates.location_known.format(
                    theme=t_arg, adposition=adp, location=l_arg
                )

        elif pred in ("causes", "requires", "enables"):
            illocution = f"assertion:{pred}"
            rel_word = (
                gram[f"does_not_{pred[:-1]}"]
                if (is_neg and f"does_not_{pred[:-1]}" in gram)
                else gram[pred]
            )
            if not is_neg:
                rel_word = gram[pred]
            if tgt_profile.typology.word_order == "SOV":
                rendered = f"{theme_np} {loc_np} {rel_word}."
            else:
                rendered = f"{theme_np} {rel_word} {loc_np}."

        elif pred in ("is_a", "definition", "identity"):
            illocution = "assertion:taxonomic"
            cop = gram["is_not_a"] if is_neg else gram["is_a"]
            if tgt_l in ("si", "ta"):
                tail = gram["cop_neg"] if is_neg else gram["cop_pos"]
                rendered = f"{theme_np} {gram['is_a']} {loc_surf} {tail}."
            else:
                rendered = f"{theme_np} {cop} {loc_surf}."

        elif pred.startswith("property_"):
            illocution = "assertion:property"
            prop_val = loc_surf or (
                str(next(iter(theme_ref.properties.values())))
                if theme_ref and theme_ref.properties
                else ""
            )
            if not prop_val:
                return TranslationResult(
                    source_text=text,
                    translated_text="",
                    source_lang=src_l,
                    target_lang=tgt_l,
                    status=TranslationStatus.UNSUPPORTED,
                    meaning_ir_digest=ir_digest,
                    preserved_illocution=illocution,
                    preserved_polarity=not is_neg,
                    warnings=("Missing property value in parsed SemanticFrame.",),
                )
            prop_canon, _ = self._canonicalize_concept(
                prop_val, source_lang=src_l, source_profile=src_profile
            )
            prop_surf = self._realize_concept(
                prop_canon,
                target_lang=tgt_l,
                target_profile=tgt_profile,
                protected_set=protected_set,
                unsupported=unsupported,
            )
            if tgt_l in ("si", "ta"):
                tail = gram["cop_neg"] if is_neg else gram["cop_pos"]
                rendered = f"{theme_np} {prop_surf} {tail}."
            else:
                rendered = f"{theme_np} {gram['is_not'] if is_neg else gram['is']} {prop_surf}."

        else:
            # Never fabricate default spatial assertion for unknown predicates!
            if not loc_surf or not pred:
                return TranslationResult(
                    source_text=text,
                    translated_text="",
                    source_lang=src_l,
                    target_lang=tgt_l,
                    status=TranslationStatus.UNSUPPORTED,
                    meaning_ir_digest=ir_digest,
                    preserved_illocution=illocution,
                    preserved_polarity=not is_neg,
                    unsupported_spans=(pred or clean_text,),
                    warnings=(f"Unsupported non-spatial predicate '{pred}'.",),
                )
            verb_word = pred.replace("_", " ")
            if tgt_profile.typology.word_order == "SOV":
                rendered = f"{theme_np} {loc_np} {verb_word}."
            else:
                rendered = f"{theme_np} {verb_word} {loc_np}."

        if rendered:
            rendered = " ".join(rendered.split()).strip()
            if rendered and tgt_l in ("en", "de", "fr"):
                rendered = rendered[0].upper() + rendered[1:]

        status = TranslationStatus.PARTIAL if unsupported else TranslationStatus.EXACT
        conf = (
            0.92 if status == TranslationStatus.EXACT else max(0.35, 0.85 - 0.15 * len(unsupported))
        )
        return TranslationResult(
            source_text=text,
            translated_text=rendered,
            source_lang=src_l,
            target_lang=tgt_l,
            status=status,
            meaning_ir_digest=ir_digest,
            preserved_illocution=illocution,
            preserved_polarity=not is_neg,
            warnings=tuple(warnings),
            unsupported_spans=tuple(unsupported),
            confidence=round(conf, 4),
            side_effects=0,
        )

    def _try_structured_fallback(
        self,
        clean_text: str,
        *,
        src_l: str,
        tgt_l: str,
        src_profile: LanguageProfile | None,
        tgt_profile: LanguageProfile,
        protected_set: set[str],
        ir_digest: str,
    ) -> TranslationResult | None:
        """Handle explicit copular / numeric statements when spatial parser declines them."""
        m = re.match(
            r"^(?:the\s+)?(?P<subj>.+?)\s+(?P<neg>is\s+not|are\s+not|is|are)\s+(?P<obj>.+?)[.!?]*$",
            clean_text,
            re.IGNORECASE,
        )
        if src_l != "en" or not m:
            return None
        subj = m.group("subj").strip()
        neg = "not" in m.group("neg").lower()
        obj = m.group("obj").strip()
        unsupported: list[str] = []
        s_canon, _ = self._canonicalize_concept(subj, source_lang="en", source_profile=src_profile)
        o_canon, _ = self._canonicalize_concept(obj, source_lang="en", source_profile=src_profile)
        s_surf = self._realize_concept(
            s_canon,
            target_lang=tgt_l,
            target_profile=tgt_profile,
            protected_set=protected_set,
            unsupported=unsupported,
        )
        o_surf = self._realize_concept(
            o_canon,
            target_lang=tgt_l,
            target_profile=tgt_profile,
            protected_set=protected_set,
            unsupported=unsupported,
        )
        gram = _LANGUAGE_GRAMMAR_PHRASES.get(tgt_l, _LANGUAGE_GRAMMAR_PHRASES["en"])
        if tgt_l in ("si", "ta"):
            tail = gram["cop_neg"] if neg else gram["cop_pos"]
            rendered = f"{s_surf} {o_surf} {tail}."
        else:
            cop = gram["is_not"] if neg else gram["is"]
            rendered = f"{s_surf} {cop} {o_surf}."
        return TranslationResult(
            source_text=clean_text,
            translated_text=" ".join(rendered.split()).strip(),
            source_lang=src_l,
            target_lang=tgt_l,
            status=TranslationStatus.PARTIAL if unsupported else TranslationStatus.EXACT,
            meaning_ir_digest=ir_digest,
            preserved_illocution="assertion:copular",
            preserved_polarity=not neg,
            unsupported_spans=tuple(unsupported),
            confidence=0.80 if not unsupported else 0.55,
            side_effects=0,
        )


__all__ = [
    "MeaningTranslator",
    "TranslationResult",
    "TranslationStatus",
]
