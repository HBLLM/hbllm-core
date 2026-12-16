"""Universal Declarative Cognitive Language Engine.

Provides language-independent parsing and realization parameterized entirely
by declarative `LanguageProfile` instances, enabling training and seeding
of new human languages without modifying Python source code.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import Any

from hbllm.hcir.language.core.epistemic_policy import (
    CognitiveEpistemicState,
    EpistemicRealizationPolicy,
)
from hbllm.hcir.language.core.profile import LanguageProfile
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    LanguageErrorType,
    LanguageMetadata,
    SemanticFrame,
    ThematicRole,
)

logger = logging.getLogger(__name__)


class UniversalLanguageParser:
    """Language-agnostic parser driven entirely by a declarative LanguageProfile."""

    def __init__(
        self,
        profile: LanguageProfile,
        *,
        lexicon: Any | None = None,
        ontology_store: Any | None = None,
    ) -> None:
        self.profile = profile
        self.lexicon = lexicon
        self._ontology_store = ontology_store
        self._dynamic_vocab: set[str] = set()
        self._dynamic_command_verbs: dict[str, str] = {}

    def register_command_verbs(self, verbs: Iterable[str]) -> None:
        """Register dynamically learned command verbs from graph constructions."""
        for v in verbs:
            clean = str(v).strip().lower()
            if clean:
                self._dynamic_command_verbs.setdefault(clean, clean)

    def set_command_verbs(self, verbs: Iterable[str]) -> None:
        """Atomically replace dynamic command verbs so stale/removed capabilities clear."""
        self._dynamic_command_verbs = {
            str(v).strip().lower(): str(v).strip().lower() for v in verbs if str(v).strip()
        }

    def set_dynamic_vocabulary(self, words: set[str]) -> None:
        """Update active entities and concepts for vocabulary matching."""
        self._dynamic_vocab = {w.lower() for w in words if w}

    def parse(self, text: str) -> SemanticFrame:
        """Parse natural language text into a language-neutral SemanticFrame."""
        meta = LanguageMetadata(language=self.profile.iso_code, raw_text=text)

        cleaned = text.strip()
        if not cleaned:
            return SemanticFrame(
                frame_type=FrameType.ERROR,
                error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                error_detail="Empty utterance.",
                metadata=meta,
            )

        # 1. Strip polite conversational wrappers (e.g. "s'il vous plaît", "please can you")
        cleaned_no_wrapper = self._strip_polite_wrappers(cleaned, meta=meta)

        # Tokenize preserving word and punctuation boundaries
        tokens = self._tokenize(cleaned_no_wrapper)
        if not tokens:
            return SemanticFrame(
                frame_type=FrameType.ERROR,
                error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
                error_detail="No content tokens after normalisation.",
                metadata=meta,
            )

        # 2. Wh-Question Detection
        wh_frame = self._try_parse_wh_question(tokens, meta)
        if wh_frame is not None:
            return wh_frame

        # 3. Yes/No Verification Query Detection
        yn_frame = self._try_parse_yes_no_question(tokens, meta)
        if yn_frame is not None:
            return yn_frame

        # 4. Command Detection (Imperatives, Capabilities, Tool dispatch)
        cmd_frame = self._try_parse_command(tokens, meta, cleaned_no_wrapper)
        if cmd_frame is not None:
            return cmd_frame

        # 5. Expository Causal/Dependency Assertions (SOV expository markers)
        exp_frame = self._try_parse_expository_assertion(tokens, meta)
        if exp_frame is not None:
            return exp_frame

        # 6. Spatial Assertion Detection (Prepositional or Postpositional)
        spatial_frame = self._try_parse_spatial_assertion(tokens, meta)
        if spatial_frame is not None:
            return spatial_frame

        # 7. Copular Definition Assertion (NP + BE + NP -> is_a)
        def_frame = self._try_parse_copular_assertion(tokens, meta)
        if def_frame is not None:
            return def_frame

        # Default fallback
        return SemanticFrame(
            frame_type=FrameType.ERROR,
            error_type=LanguageErrorType.UNRESOLVED_LANGUAGE,
            error_detail=f"Could not parse utterance under {self.profile.name} grammar.",
            metadata=meta,
        )

    # ── Internal Parsing Subroutines ──────────────────────────────────

    def _strip_polite_wrappers(self, text: str, *, meta: LanguageMetadata | None = None) -> str:
        s = text.strip()
        low = s.lower()
        for wrapper in sorted(self.profile.closed_class.polite_wrappers, key=len, reverse=True):
            w_low = wrapper.lower()
            if low.startswith(w_low):
                rem = s[len(wrapper) :].strip()
                rem = rem.lstrip(",:;").strip()
                if meta is not None:
                    meta.conversational_wrappers.append(s[: len(wrapper)].strip())
                return rem
            if low.endswith(w_low):
                rem = s[: -len(wrapper)].strip()
                rem = rem.rstrip(",:;").strip()
                if meta is not None:
                    meta.conversational_wrappers.append(s[-len(wrapper) :].strip())
                return rem
        return s

    def _tokenize(self, text: str) -> list[str]:
        # Split on whitespace while separating terminal and inverted punctuation (e.g. ¿, ¡)
        s = re.sub(r"([?.!,;:¿¡«»\"'()])", r" \1 ", text)
        toks = []
        for t in s.split():
            clean = t.strip("¿¡?.!,;:\"'()")
            if clean:
                toks.append(clean)
            elif t in ("?", "!", "¿", "¡"):
                toks.append(t)
        return toks

    def _try_parse_wh_question(
        self, tokens: list[str], meta: LanguageMetadata
    ) -> SemanticFrame | None:
        q_markers = self.profile.closed_class.question_markers
        clean_tokens = [t for t in tokens if t not in ("?", ".", "!", ",", "¿", "¡", ";", ":")]

        if self.profile.typology.wh_movement == "front":
            if not clean_tokens:
                return None
            first_tok = clean_tokens[0].lower()
            # Multi-word marker check (e.g. "est-ce que")
            matched_marker: str | None = None
            if len(clean_tokens) >= 2:
                two_word = f"{clean_tokens[0]} {clean_tokens[1]}".lower()
                if two_word in q_markers:
                    matched_marker = two_word
            if matched_marker is None and first_tok in q_markers:
                matched_marker = first_tok

            if matched_marker is not None:
                spec = q_markers[matched_marker]
                rem_tokens = clean_tokens[2:] if " " in matched_marker else clean_tokens[1:]
                # Filter out copula
                copulas = set(self.profile.closed_class.copula_forms)
                filtered = [t for t in rem_tokens if t.lower() not in copulas]
                subj_ref = self._extract_entity_ref(filtered)

                target = spec.get("target", "location")
                pred = spec.get("predicate", "located_on")
                frame = SemanticFrame(
                    frame_type=FrameType.QUERY,
                    predicate=pred,
                    query_target=target,
                    metadata=meta,
                )
                if subj_ref is not None:
                    frame.set_role(ThematicRole.THEME, subj_ref)
                return frame

        else:
            # in_situ Wh-question (Sinhala, Tamil, Japanese)
            for tok in clean_tokens:
                tok_low = tok.lower()
                if tok_low in q_markers:
                    spec = q_markers[tok_low]
                    copulas = set(self.profile.closed_class.copula_forms)
                    subj_tokens = [
                        t for t in clean_tokens if t.lower() != tok_low and t.lower() not in copulas
                    ]
                    subj_ref = self._extract_entity_ref(subj_tokens)
                    target = spec.get("target", "location")
                    pred = spec.get("predicate", "located_on")
                    frame = SemanticFrame(
                        frame_type=FrameType.QUERY,
                        predicate=pred,
                        query_target=target,
                        metadata=meta,
                    )
                    if subj_ref is not None:
                        frame.set_role(ThematicRole.THEME, subj_ref)
                    return frame

        return None

    def _try_parse_yes_no_question(
        self, tokens: list[str], meta: LanguageMetadata
    ) -> SemanticFrame | None:
        clean_tokens = [t for t in tokens if t not in ("?", ".", "!", ",")]
        if not clean_tokens:
            return None

        # Strategy A: Question particle (Sinhala "ද", Tamil "ஆ")
        if self.profile.typology.yes_no_strategy == "particle":
            particles = self.profile.closed_class.question_particles
            has_particle = any(
                any(tok.endswith(p) or tok == p for p in particles) for tok in clean_tokens
            )
            if has_particle:
                # Remove particle from token
                stripped_tokens: list[str] = []
                for t in clean_tokens:
                    cleaned_t = t
                    for p in particles:
                        if cleaned_t.endswith(p) and len(cleaned_t) > len(p):
                            cleaned_t = cleaned_t[: -len(p)]
                            break
                    if cleaned_t not in particles:
                        stripped_tokens.append(cleaned_t)

                theme_toks, loc_toks, pred = self._split_spatial_tokens(stripped_tokens)
                theme_ref = self._extract_entity_ref(theme_toks)
                loc_ref = self._extract_entity_ref(loc_toks)

                frame = SemanticFrame(
                    frame_type=FrameType.QUERY,
                    predicate=pred or "located_on",
                    query_target="verification",
                    metadata=meta,
                )
                if theme_ref:
                    frame.set_role(ThematicRole.THEME, theme_ref)
                if loc_ref:
                    frame.set_role(ThematicRole.LOCATION, loc_ref)
                return frame

        # Strategy B: Aux/Copula Inversion (English, German)
        elif self.profile.typology.yes_no_strategy == "inversion":
            copulas = set(self.profile.closed_class.copula_forms)
            if clean_tokens[0].lower() in copulas:
                rem = clean_tokens[1:]
                theme_toks, loc_toks, pred = self._split_spatial_tokens(rem)
                theme_ref = self._extract_entity_ref(theme_toks)
                loc_ref = self._extract_entity_ref(loc_toks)
                if theme_ref and loc_ref:
                    frame = SemanticFrame(
                        frame_type=FrameType.QUERY,
                        predicate=pred or "located_on",
                        query_target="verification",
                        metadata=meta,
                    )
                    frame.set_role(ThematicRole.THEME, theme_ref)
                    frame.set_role(ThematicRole.LOCATION, loc_ref)
                    return frame

        # Strategy C: Tag Question (French "est-ce que")
        elif self.profile.typology.yes_no_strategy == "tag":
            tag_markers = ["est-ce que", "est-ce qu'", "est-ce qu"]
            raw_low = " ".join(clean_tokens).lower()
            for tm in tag_markers:
                if raw_low.startswith(tm):
                    rem_words = clean_tokens[len(tm.split()) :]
                    theme_toks, loc_toks, pred = self._split_spatial_tokens(rem_words)
                    theme_ref = self._extract_entity_ref(theme_toks)
                    loc_ref = self._extract_entity_ref(loc_toks)
                    frame = SemanticFrame(
                        frame_type=FrameType.QUERY,
                        predicate=pred or "located_on",
                        query_target="verification",
                        metadata=meta,
                    )
                    if theme_ref:
                        frame.set_role(ThematicRole.THEME, theme_ref)
                    if loc_ref:
                        frame.set_role(ThematicRole.LOCATION, loc_ref)
                    return frame

        return None

    def _try_parse_command(
        self, tokens: list[str], meta: LanguageMetadata, raw_text: str
    ) -> SemanticFrame | None:
        cmd_verbs = {**self.profile.closed_class.command_verbs, **self._dynamic_command_verbs}
        clean_tokens = [t for t in tokens if t not in ("?", ".", "!", ",")]
        if not clean_tokens:
            return None

        # Check multi-word command verbs first (e.g. "විවෘත කරන්න", "qu'est-ce que")
        matched_verb: str | None = None
        matched_cap: str | None = None
        rem_tokens: list[str] = []

        is_sov = self.profile.typology.word_order == "SOV"

        if is_sov:
            # Check tail of sentence for command verbs (e.g. "ඉදිරිපස දොර අරින්න")
            for length in (3, 2, 1):
                if len(clean_tokens) >= length:
                    candidate = " ".join(clean_tokens[-length:]).lower()
                    if candidate in cmd_verbs:
                        matched_verb = candidate
                        matched_cap = cmd_verbs[candidate]
                        rem_tokens = clean_tokens[:-length]
                        break

        if matched_verb is None or matched_cap is None:
            # Check head of sentence for command verbs (e.g. "open the door")
            for length in (3, 2, 1):
                if len(clean_tokens) >= length:
                    candidate = " ".join(clean_tokens[:length]).lower()
                    if candidate in cmd_verbs:
                        matched_verb = candidate
                        matched_cap = cmd_verbs[candidate]
                        rem_tokens = clean_tokens[length:]
                        break

        if matched_verb is None or matched_cap is None:
            return None

        target_ref = self._extract_entity_ref(rem_tokens) if rem_tokens else None

        frame = SemanticFrame(
            frame_type=FrameType.COMMAND,
            predicate=matched_cap,
            metadata=meta,
        )
        if target_ref is not None:
            frame.set_role(ThematicRole.THEME, target_ref)
            frame.set_role(ThematicRole.PATIENT, target_ref)

        return frame

    def _try_parse_spatial_assertion(
        self, tokens: list[str], meta: LanguageMetadata
    ) -> SemanticFrame | None:
        clean_tokens = [t for t in tokens if t not in ("?", ".", "!", ",")]
        theme_toks, loc_toks, pred = self._split_spatial_tokens(clean_tokens)
        if not theme_toks or not loc_toks or not pred:
            return None

        theme_ref = self._extract_entity_ref(theme_toks)
        loc_ref = self._extract_entity_ref(loc_toks)
        if theme_ref is None or loc_ref is None:
            return None

        frame = SemanticFrame(
            frame_type=FrameType.ASSERTION,
            predicate=pred,
            metadata=meta,
        )
        frame.set_role(ThematicRole.THEME, theme_ref)
        frame.set_role(ThematicRole.LOCATION, loc_ref)
        return frame

    def _try_parse_expository_assertion(
        self, tokens: list[str], meta: LanguageMetadata
    ) -> SemanticFrame | None:
        if "?" in tokens or self.profile.typology.word_order != "SOV":
            return None
        clean_tokens = [t for t in tokens if t not in ("?", ".", "!", ",")]
        if len(clean_tokens) < 3:
            return None

        markers = self.profile.closed_class.expository_markers
        rel_map = {
            "cause": "causes",
            "require": "requires",
            "enable": "enables",
        }
        candidates: list[tuple[int, str, str]] = []
        for cue_key, pred in rel_map.items():
            for phrase in markers.get(cue_key, ()):
                phrase_parts = phrase.strip().lower().split()
                if phrase_parts:
                    candidates.append((len(phrase_parts), " ".join(phrase_parts), pred))
        candidates.sort(key=lambda item: item[0], reverse=True)

        matched_len = 0
        matched_pred = ""
        for m_len, m_phrase, pred in candidates:
            if len(clean_tokens) - m_len >= 2:
                tail = " ".join(t.lower() for t in clean_tokens[-m_len:])
                if tail == m_phrase:
                    matched_len = m_len
                    matched_pred = pred
                    break

        if not matched_pred:
            return None

        rem = clean_tokens[:-matched_len]
        split_idx = 1
        for i in range(1, len(rem) - 1):
            if rem[i] in ("යනු", "என்பது"):
                split_idx = i
                lhs = rem[:split_idx]
                rhs = rem[split_idx + 1 :]
                break
        else:
            lhs = rem[:1]
            rhs = rem[1:]

        theme_ref = self._extract_entity_ref(lhs)
        pat_ref = self._extract_entity_ref(rhs)
        if theme_ref is None or pat_ref is None:
            return None

        frame = SemanticFrame(
            frame_type=FrameType.ASSERTION,
            predicate=matched_pred,
            metadata=meta,
        )
        frame.set_role(ThematicRole.THEME, theme_ref)
        frame.set_role(ThematicRole.PATIENT, pat_ref)
        return frame

    def _try_parse_copular_assertion(
        self, tokens: list[str], meta: LanguageMetadata
    ) -> SemanticFrame | None:
        if "?" in tokens:
            return None
        clean_tokens = [t for t in tokens if t not in ("?", ".", "!", ",")]
        copulas = {c.lower() for c in self.profile.closed_class.copula_forms}

        cop_idx = -1
        for i, tok in enumerate(clean_tokens):
            if tok.lower() in copulas and 0 < i < len(clean_tokens) - 1:
                cop_idx = i
                break

        if cop_idx > 0:
            lhs = clean_tokens[:cop_idx]
            rhs = clean_tokens[cop_idx + 1 :]
        elif (
            self.profile.typology.word_order == "SOV"
            and len(clean_tokens) >= 3
            and clean_tokens[-1].lower() in copulas
        ):
            body = clean_tokens[:-1]
            topic_idx = -1
            for i in range(1, len(body) - 1):
                if body[i] in ("යනු", "என்பது"):
                    topic_idx = i
                    break
            if topic_idx > 0:
                lhs = body[:topic_idx]
                rhs = body[topic_idx + 1 :]
            else:
                lhs = body[:1]
                rhs = body[1:]
        else:
            return None

        theme_ref = self._extract_entity_ref(lhs)
        attr_ref = self._extract_entity_ref(rhs)
        if theme_ref is None or attr_ref is None:
            return None

        frame = SemanticFrame(
            frame_type=FrameType.ASSERTION,
            predicate="is_a",
            metadata=meta,
        )
        frame.set_role(ThematicRole.THEME, theme_ref)
        frame.set_role(ThematicRole.PATIENT, attr_ref)
        return frame

    def _split_spatial_tokens(self, tokens: list[str]) -> tuple[list[str], list[str], str | None]:
        adpositions = self.profile.closed_class.adpositions
        copulas = set(self.profile.closed_class.copula_forms)

        if self.profile.typology.adposition_type == "preposition":
            # [Theme NP] [Copula] [Preposition] [Location NP]
            adp_idx = -1
            pred: str | None = None
            for i, t in enumerate(tokens):
                t_low = t.lower()
                if t_low in adpositions:
                    adp_idx = i
                    pred = adpositions[t_low]
                    break

            if adp_idx <= 0:
                return [], [], None

            lhs = tokens[:adp_idx]
            rhs = tokens[adp_idx + 1 :]
            # Filter copula from lhs
            theme_toks = [t for t in lhs if t.lower() not in copulas]
            loc_toks = rhs
            return theme_toks, loc_toks, pred

        else:
            # Postposition: [Theme NP] [Location NP] [Postposition] [Copula]
            adp_idx = -1
            pred = None
            for i, t in enumerate(tokens):
                t_low = t.lower()
                if t_low in adpositions:
                    adp_idx = i
                    pred = adpositions[t_low]
                    break

            if adp_idx <= 0:
                return [], [], None

            # In postpositional SOV, the noun directly preceding the postposition is the location
            lhs = tokens[:adp_idx]
            if len(lhs) >= 2:
                theme_toks = lhs[:-1]
                loc_toks = [lhs[-1]]
            else:
                theme_toks = lhs
                loc_toks = []
            return theme_toks, loc_toks, pred

    def _apply_stemming(self, token: str) -> str:
        t_low = token.lower()
        for rule in self.profile.morphology.stemming_rules:
            if len(rule) == 2:
                suf, rep = rule
                if t_low.endswith(suf) and len(t_low) > len(suf):
                    return t_low[: -len(suf)] + rep
        for suf in self.profile.morphology.strip_suffixes:
            if t_low.endswith(suf) and len(t_low) > len(suf):
                return t_low[: -len(suf)]
        return t_low

    def _extract_entity_ref(self, tokens: list[str]) -> EntityReference | None:
        if not tokens:
            return None

        specifiers = self.profile.closed_class.specifiers
        spec_type = "definite" if self.profile.typology.has_articles else "generic"

        clean_words: list[str] = []
        for t in tokens:
            t_low = t.lower()
            if t_low in specifiers:
                spec_type = specifiers[t_low]
            else:
                clean_words.append(t)

        if not clean_words:
            return None

        # 1. Check attached lexicon if available (e.g. SinhalaLexicon / TamilLexicon)
        if self.lexicon is not None and hasattr(self.lexicon, "lookup"):

            def _is_nominal_pos(pos_val: Any) -> bool:
                p_low = str(pos_val or "").lower()
                return "noun" in p_low or p_low == "unknown"

            if len(tokens) >= 2:
                full_phrase = " ".join(tokens)
                stemmed_phrase = " ".join(self._apply_stemming(t) for t in tokens)
                for cand_phrase in (full_phrase, stemmed_phrase):
                    phrase_entries = self.lexicon.lookup(cand_phrase)
                    if phrase_entries and _is_nominal_pos(getattr(phrase_entries[0], "pos", "")):
                        return EntityReference(
                            concept_name=phrase_entries[0].semantic_predicate,
                            properties=getattr(phrase_entries[0], "properties", {}) or {},
                            specifier=spec_type,
                            raw_text=full_phrase,
                        )

            lex_props: dict[str, Any] = {}
            lex_concept: str | None = None
            lex_concept_from_noun = False
            i = 0
            while i < len(clean_words):
                matched = False
                if i + 1 < len(clean_words):
                    bg_raw = f"{clean_words[i]} {clean_words[i + 1]}"
                    bg_stem = f"{clean_words[i]} {self._apply_stemming(clean_words[i + 1])}"
                    for bg in (bg_raw, bg_stem):
                        entries = self.lexicon.lookup(bg)
                        if entries and _is_nominal_pos(getattr(entries[0], "pos", "")):
                            lex_concept = entries[0].semantic_predicate
                            lex_concept_from_noun = (
                                "noun" in str(getattr(entries[0], "pos", "")).lower()
                            )
                            matched = True
                            i += 2
                            break
                    if matched:
                        continue
                w = clean_words[i]
                w_stem = self._apply_stemming(w)
                raw_entries = self.lexicon.lookup(w)
                stem_entries = self.lexicon.lookup(w_stem) if w_stem != w else []
                entries = raw_entries or stem_entries
                if raw_entries and stem_entries:
                    raw_pred = getattr(raw_entries[0], "semantic_predicate", "")
                    stem_pred = getattr(stem_entries[0], "semantic_predicate", "")
                    store = getattr(self.lexicon, "_ontology_store", None)
                    if (
                        raw_pred
                        and stem_pred
                        and raw_pred != stem_pred
                        and store is not None
                        and hasattr(store, "get_word_frequency")
                    ):
                        raw_freq = store.get_word_frequency(raw_pred, language="en")
                        stem_freq = store.get_word_frequency(stem_pred, language="en")
                        if stem_freq >= max(50, raw_freq * 5):
                            entries = stem_entries
                if entries:
                    noun_entry = next(
                        (
                            cand
                            for cand in entries
                            if "noun" in str(getattr(cand, "pos", "")).lower()
                        ),
                        None,
                    )
                    adj_entry = next(
                        (
                            cand
                            for cand in entries
                            if "adj" in str(getattr(cand, "pos", "")).lower()
                        ),
                        None,
                    )
                    e = noun_entry or adj_entry or entries[0]
                    p_str = str(getattr(e, "pos", "")).lower()
                    if "noun" in p_str:
                        lex_concept = e.semantic_predicate
                        lex_concept_from_noun = True
                    elif "adj" in p_str:
                        lex_props.update(getattr(e, "properties", {}) or {})
                        if e.semantic_predicate and "color" not in lex_props:
                            lex_props["color"] = e.semantic_predicate
                    elif p_str == "unknown" and e.semantic_predicate and not lex_concept_from_noun:
                        lex_concept = e.semantic_predicate
                i += 1

            if lex_concept:
                return EntityReference(
                    concept_name=lex_concept,
                    properties=lex_props,
                    specifier=spec_type,
                    raw_text=" ".join(tokens),
                )

        # 2. Known colors & declarative concept map
        inv_concept = {v.lower(): k for k, v in self.profile.closed_class.concept_map.items()}
        inv_color = {v.lower(): k for k, v in self.profile.closed_class.color_map.items()}

        full_phrase = " ".join(clean_words).lower()
        full_stemmed = " ".join(self._apply_stemming(t) for t in clean_words).lower()
        if full_phrase in inv_concept:
            return EntityReference(concept_name=inv_concept[full_phrase], specifier=spec_type)
        if full_stemmed in inv_concept:
            return EntityReference(concept_name=inv_concept[full_stemmed], specifier=spec_type)

        # Known colors / properties
        color_candidates = {
            "red",
            "blue",
            "green",
            "yellow",
            "black",
            "white",
            "brown",
            "silver",
            "rouge",
            "bleu",
            "vert",
            "jaune",
            "noir",
            "blanc",
            "marron",
            "argent",
            "rot",
            "blau",
            "grün",
            "gelb",
            "schwarz",
            "weiß",
            "braun",
            "රතු",
            "නිල්",
            "කොළ",
            "කහ",
            "කළු",
            "සුදු",
            "சிவப்பு",
            "நீலம்",
            "பச்சை",
            "மஞ்சள்",
            "கருப்பு",
            "வெள்ளை",
        }

        props: dict[str, Any] = {}
        noun_parts: list[str] = []
        mapped_concept: str | None = None

        i = 0
        while i < len(clean_words):
            matched = False
            if i + 1 < len(clean_words):
                bg_raw = f"{clean_words[i]} {clean_words[i + 1]}".lower()
                bg_stem = f"{clean_words[i]} {self._apply_stemming(clean_words[i + 1])}".lower()
                for bg in (bg_raw, bg_stem):
                    if bg in inv_concept:
                        mapped_concept = inv_concept[bg]
                        matched = True
                        i += 2
                        break
                if matched:
                    continue

            w = clean_words[i]
            w_low = w.lower()
            w_stem = self._apply_stemming(w_low)

            if w_low in inv_color:
                props["color"] = inv_color[w_low]
            elif w_stem in inv_color:
                props["color"] = inv_color[w_stem]
            elif w_low in color_candidates:
                props["color"] = w_low
            elif w_stem in color_candidates:
                props["color"] = w_stem
            elif w_low in inv_concept:
                mapped_concept = inv_concept[w_low]
            elif w_stem in inv_concept:
                mapped_concept = inv_concept[w_stem]
            else:
                noun_parts.append(w_low)
            i += 1

        concept_name = mapped_concept or (
            " ".join(noun_parts) if noun_parts else " ".join(clean_words)
        )
        return EntityReference(
            concept_name=concept_name,
            specifier=spec_type,
            properties=props,
        )


class UniversalLanguageRealizer:
    """Language-agnostic realizer verbalizing epistemic states using a LanguageProfile."""

    def __init__(
        self,
        profile: LanguageProfile,
        epistemic_policy: EpistemicRealizationPolicy | None = None,
    ) -> None:
        self.profile = profile
        self.policy = epistemic_policy or EpistemicRealizationPolicy()

    def realize(
        self,
        epistemic_state: CognitiveEpistemicState,
        original_frame: SemanticFrame | None = None,
    ) -> str:
        """Verbalize CognitiveEpistemicState into natural language text."""
        from hbllm.hcir.language.core.epistemic_policy import (
            EpistemicVerbalizationLevel,
            TruthState,
        )

        target = (
            original_frame.query_target
            if original_frame and original_frame.query_target
            else ("location" if epistemic_state.target_object else "definition")
        )
        is_verification = target == "verification"
        decision = self.policy.decide(epistemic_state, is_verification=is_verification)
        level = decision.level
        deg_hedge = decision.degree_hedge

        subj = epistemic_state.target_subject
        obj = epistemic_state.target_object or ""
        pred = epistemic_state.target_predicate

        subj_str = self.profile.closed_class.concept_map.get(subj, subj)
        obj_str = self.profile.closed_class.concept_map.get(obj, obj)
        adp_word = self._get_adposition_for_predicate(pred, location=obj_str or obj)
        if deg_hedge is not None and adp_word:
            from hbllm.hcir.seed.loader import load_constructions_spec

            lang_rules = load_constructions_spec(self.profile.iso_code).get("lexical_rules", {})
            loc_hedge = str((lang_rules.get("degree_realization") or {}).get(deg_hedge, deg_hedge))
            adp_word = f"{loc_hedge} {adp_word}".strip()

        # 0. Epistemic Gating FIRST: Contradiction / Insufficient Evidence / Uncertainty
        if level == EpistemicVerbalizationLevel.CONTRADICTED or decision.is_contradicted:
            if is_verification and obj_str:
                tmpl = (
                    self.profile.templates.verification_contradicted
                    or self.profile.templates.contradicted_evidence
                )
                return " ".join(
                    tmpl.format(theme=subj_str, adposition=adp_word, location=obj_str).split()
                )
            return self.profile.templates.contradicted_evidence.format(theme=subj_str)

        if (
            level == EpistemicVerbalizationLevel.INSUFFICIENT_EVIDENCE
            or decision.truth_state == TruthState.UNKNOWN
            or not epistemic_state.is_known
        ):
            if is_verification:
                tmpl = (
                    self.profile.templates.verification_unknown
                    or self.profile.templates.insufficient_evidence_general
                    or self.profile.templates.insufficient_evidence
                    or self.profile.templates.location_unknown
                )
                return " ".join(
                    tmpl.format(theme=subj_str, adposition=adp_word, location=obj_str).split()
                )
            if pred in ("definition", "causes", "enables", "requires", "is_a", "identity") or (
                target in ("definition", "identity", "cause", "procedure", "property")
            ):
                tmpl = (
                    self.profile.templates.insufficient_evidence_general
                    or self.profile.templates.insufficient_evidence
                    or self.profile.templates.location_unknown
                )
                return tmpl.format(theme=subj_str)
            tmpl = (
                self.profile.templates.insufficient_evidence
                if self.profile.templates.insufficient_evidence
                else self.profile.templates.location_unknown
            )
            return tmpl.format(theme=subj_str)

        if level == EpistemicVerbalizationLevel.UNCERTAIN:
            if is_verification:
                tmpl = (
                    self.profile.templates.verification_uncertain
                    or self.profile.templates.verification_unknown
                    or self.profile.templates.insufficient_evidence_general
                )
                return " ".join(
                    tmpl.format(theme=subj_str, adposition=adp_word, location=obj_str).split()
                )
            tmpl = (
                self.profile.templates.location_uncertain or self.profile.templates.location_unknown
            )
            return tmpl.format(theme=subj_str)

        # 1. Verification queries (Yes / No) strictly gated by TruthState
        if is_verification:
            if decision.truth_state == TruthState.FALSE:
                if level == EpistemicVerbalizationLevel.PROBABLE:
                    tmpl = (
                        self.profile.templates.verification_false_probable
                        or self.profile.templates.verification_false
                    )
                elif level == EpistemicVerbalizationLevel.PLAUSIBLE:
                    tmpl = (
                        self.profile.templates.verification_false_plausible
                        or self.profile.templates.verification_false
                    )
                else:
                    tmpl = self.profile.templates.verification_false
            else:
                if level == EpistemicVerbalizationLevel.PROBABLE:
                    tmpl = self.profile.templates.verification_true_probable
                elif level == EpistemicVerbalizationLevel.PLAUSIBLE:
                    tmpl = self.profile.templates.verification_true_plausible
                else:
                    tmpl = self.profile.templates.verification_true
            return " ".join(
                tmpl.format(theme=subj_str, adposition=adp_word, location=obj_str).split()
            )

        # 2. Discourse explanation / long answers (only when truth is known and verified)
        if pred in ("definition", "causes", "requires") and obj:
            if ("." in obj or "\n" in obj) and len(obj) > 30:
                return obj
            if target == "cause":
                tmpl = self.profile.templates.cause_template
                return tmpl.format(cause=subj_str, effect=obj_str)
            elif target == "procedure":
                tmpl = self.profile.templates.procedure_template
                return tmpl.format(target=subj_str, step=obj_str)
            else:
                tmpl = self.profile.templates.definition_template
                return tmpl.format(subject=subj_str, definition=obj_str)

        # 3. Location / general state queries
        if not obj_str:
            tmpl = self.profile.templates.location_unknown
            return tmpl.format(theme=subj_str)
        if level == EpistemicVerbalizationLevel.PROBABLE:
            tmpl = self.profile.templates.location_probable
        elif level == EpistemicVerbalizationLevel.PLAUSIBLE:
            tmpl = self.profile.templates.location_plausible
        else:
            tmpl = self.profile.templates.location_known
        return " ".join(tmpl.format(theme=subj_str, adposition=adp_word, location=obj_str).split())

    def realize_frame(self, frame: SemanticFrame) -> str:
        """Verbalize a SemanticFrame preserving illocution, polarity, predicates & typology."""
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
        if loc_ref is theme_ref:
            loc_ref = frame.get_role(ThematicRole.LOCATION) or frame.get_role(
                ThematicRole.DESTINATION
            )
        theme_name: str = (
            (theme_ref.concept_name or theme_ref.raw_text or "entity") if theme_ref else "entity"
        )
        loc_name: str = (loc_ref.concept_name or loc_ref.raw_text or "") if loc_ref else ""

        concept_map = self.profile.closed_class.concept_map
        color_map = self.profile.closed_class.color_map
        is_neg = frame.metadata is not None and frame.metadata.polarity is False

        theme_surface = concept_map.get(theme_name, theme_name)
        loc_surface = concept_map.get(loc_name, loc_name) if loc_name else ""

        if theme_ref and theme_ref.properties.get("color"):
            color_val = str(theme_ref.properties["color"])
            color_surface = color_map.get(color_val, color_val)
            theme_with_color = f"{color_surface} {theme_surface}".strip()
        else:
            theme_with_color = theme_surface

        if self.profile.typology.has_articles and not (
            theme_surface[:1].isupper() or any(ch.isdigit() for ch in theme_surface)
        ):
            spec_word = next(iter(self.profile.closed_class.specifiers.keys()), "the")
            loc_lower = self.profile.templates.location_known.lower()
            if not any(
                loc_lower.startswith(art)
                for art in ("the ", "le ", "la ", "l'", "der ", "die ", "das ")
            ):
                theme_with_color = f"{spec_word} {theme_with_color}".strip()
                if loc_surface and not (
                    loc_surface[:1].isupper() or any(ch.isdigit() for ch in loc_surface)
                ):
                    loc_surface = f"{spec_word} {loc_surface}".strip()

        if frame.frame_type == FrameType.COMMAND:
            pred_low = (frame.predicate or "").lower()
            cmd_surf = next(
                (
                    k
                    for k, v in self.profile.closed_class.command_verbs.items()
                    if v.lower() == pred_low
                ),
                pred_low or "act",
            )
            target_surf = loc_surface or theme_with_color
            if self.profile.typology.word_order == "SOV":
                return f"{target_surf} {cmd_surf}.".strip()
            return f"{cmd_surf} {target_surf}.".strip()

        if frame.frame_type == FrameType.QUERY:
            if frame.query_target == "location" or not loc_surface:
                marker = "Where"
                for m, spec in self.profile.closed_class.question_markers.items():
                    if spec.get("target") == (frame.query_target or "location"):
                        marker = m
                        break
                if self.profile.typology.wh_movement == "front":
                    cop = (
                        self.profile.closed_class.copula_forms[0]
                        if self.profile.closed_class.copula_forms
                        else "is"
                    )
                    marker_cap = marker.capitalize()
                    return f"{marker_cap} {cop} {theme_with_color}?"
                return f"{theme_with_color} {marker}?"
            adp_word = self._get_adposition_for_predicate(
                frame.predicate or "located_on", location=loc_surface
            )
            tmpl = (
                self.profile.templates.verification_false
                if is_neg
                else self.profile.templates.verification_true
            )
            return tmpl.format(theme=theme_with_color, adposition=adp_word, location=loc_surface)

        rel_pred = (frame.predicate or "located_on").lower()
        if rel_pred == "causes" and loc_surface:
            return self.profile.templates.cause_template.format(
                cause=theme_with_color, effect=loc_surface
            )
        if rel_pred == "requires" and loc_surface:
            return self.profile.templates.procedure_template.format(
                target=theme_with_color, step=loc_surface
            )
        if rel_pred in ("is_a", "definition", "identity") and loc_surface:
            return self.profile.templates.definition_template.format(
                subject=theme_with_color, definition=loc_surface
            )

        adp_word = self._get_adposition_for_predicate(rel_pred, location=loc_surface)
        if not adp_word and rel_pred not in ("located_on", "located_in"):
            # Preserve non-spatial predicate directly instead of fabricating a spatial relation
            return f"{theme_with_color} {'not ' if is_neg else ''}{rel_pred.replace('_', ' ')} {loc_surface}.".strip()
        if is_neg:
            return self.profile.templates.verification_false.format(
                theme=theme_with_color, adposition=adp_word, location=loc_surface
            )
        tmpl = self.profile.templates.location_known
        return tmpl.format(theme=theme_with_color, adposition=adp_word, location=loc_surface)

    def _get_adposition_for_predicate(self, predicate: str, location: str = "") -> str:
        effective_pred = predicate
        if predicate in ("located_in", "in") and location:
            loc_low = location.lower().strip()
            # Physical support surface vs container: flat support surfaces use "on"
            surface_markers = (
                "table",
                "shelf",
                "floor",
                "desk",
                "chair",
                "counter",
                "මේසය",
                "මේසේ",
                "රාක්කය",
                "පුටුව",
                "බිම",
                "மேசை",
                "மேசையின்",
                "நாற்காலி",
                "தரை",
            )
            if any(surf in loc_low for surf in surface_markers):
                effective_pred = "located_on"

        for adp, pred in self.profile.closed_class.adpositions.items():
            if pred == effective_pred:
                return adp
        for adp, pred in self.profile.closed_class.adpositions.items():
            if pred == predicate:
                return adp
        # Only fall back to spatial adpositions for spatial predicates
        spatial_preds = frozenset(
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
        if predicate in spatial_preds or effective_pred in spatial_preds:
            if self.profile.closed_class.adpositions:
                return next(iter(self.profile.closed_class.adpositions.keys()))
            return effective_pred
        return ""

    def realize_plan(self, plan: Any, *, seed: int | None = None) -> Any:
        """Realize a typed ``ResponsePlan`` into verified multi-modal output."""
        from hbllm.hcir.language.core.response_planner import ResponsePlanner

        planner = ResponsePlanner()
        eff_seed = plan.seed if seed is None else int(seed)
        return planner.generate(
            topic=plan.topic,
            claims=plan.required_claims,
            mode=plan.mode,
            output_format=plan.output_format,
            language=plan.language,
            audience=plan.audience,
            style=plan.style,
            target_word_count=plan.target_word_count,
            min_words=plan.min_words,
            max_words=plan.max_words,
            uncertainty_notes=plan.uncertainty_notes,
            assumptions=plan.assumptions,
            unsupported_portions=plan.unsupported_portions,
            proof_ids=plan.proof_ids,
            creative_mode=plan.creative_mode,
            seed=eff_seed,
        )
