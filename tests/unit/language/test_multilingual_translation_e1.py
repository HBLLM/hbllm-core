"""Unit tests for Work Package E1 — MeaningIR Translation, Multilingual Lookup, Detection & Profiles (LICC-015..017)."""

from __future__ import annotations

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.language.core.profile import detect_language_with_confidence
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    LanguageMetadata,
    SemanticFrame,
    ThematicRole,
)
from hbllm.hcir.language.core.translation import TranslationStatus
from hbllm.hcir.language.ontology_bootstrap import LexicalOntologyRecord
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.language.sinhala.lexicon import SinhalaLexicon, SinhalaPOS
from hbllm.hcir.language.tamil.lexicon import TamilLexicon, TamilPOS
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore


def test_meaning_translator_preserves_polarity_commands_queries_literals_and_zero_writes() -> None:
    """MeaningTranslator preserves negation, commands, queries, numbers, names & performs 0 graph writes."""
    store = LexicalOntologyStore(":memory:")
    store.upsert_concept_alignments(
        [
            ("si", "දොර", "front_door", 0.9, "test"),
            ("si", "ටයිටේනියම්", "titanium", 0.95, "test"),
            ("ta", "டைட்டானியம்", "titanium", 0.95, "test"),
        ]
    )
    graph = CognitiveGraph()
    before_nodes = len(graph.nodes)
    before_edges = len(graph.edges)
    rt = MultilingualLanguageRuntime(graph, ontology_store=store)

    # 1. Negated assertion preserves negation (never flips positive or fabricates spatial)
    neg_si = rt.translate_rich("The ball is not on the table.", source_lang="en", target_lang="si")
    assert neg_si.status in (TranslationStatus.EXACT, TranslationStatus.PARTIAL)
    assert neg_si.preserved_polarity is False
    assert "නැහැ" in neg_si.translated_text
    assert "බෝලය" in neg_si.translated_text
    assert neg_si.side_effects == 0

    neg_ta = rt.translate_rich("The ball is not on the table.", source_lang="en", target_lang="ta")
    assert neg_ta.preserved_polarity is False
    assert "இல்லை" in neg_ta.translated_text

    # 2. Yes/no verification query preserves question illocution
    yn_si = rt.translate_rich("Is the ball on the table?", source_lang="en", target_lang="si")
    assert "query:verification" in yn_si.preserved_illocution
    assert "?" in yn_si.translated_text

    # 3. Command directive preserves command illocution and verb (not spatial assertion)
    cmd_si = rt.translate_rich("Open the front door.", source_lang="en", target_lang="si")
    assert cmd_si.preserved_illocution == "command"
    assert "අරින්න" in cmd_si.translated_text or "විවෘත" in cmd_si.translated_text

    # 4. Protected numbers/units and proper nouns preserved cleanly
    cop_si = rt.translate_rich("Titanium is 1668 C.", source_lang="en", target_lang="si")
    assert "1668" in cop_si.translated_text
    assert "ටයිටේනියම්" in cop_si.translated_text

    # 5. Unsupported language pair / empty text yields typed diagnostics, zero silent fabrication
    bad_lang = rt.translate_rich("The ball is on the table.", source_lang="en", target_lang="zz")
    assert bad_lang.status == TranslationStatus.UNSUPPORTED
    assert bad_lang.translated_text == ""
    assert bad_lang.warnings

    empty_res = rt.translate_rich("", source_lang="en", target_lang="si")
    assert empty_res.status == TranslationStatus.PARSE_ERROR

    assert len(graph.nodes) == before_nodes
    assert len(graph.edges) == before_edges


def test_realize_frame_respects_negation_and_non_spatial_predicates() -> None:
    """realize_frame never turns unknown/non-spatial/negated frames into positive spatial claims."""
    graph = CognitiveGraph()
    rt = MultilingualLanguageRuntime(graph)
    en_realizer = rt._realizers["en"]
    si_realizer = rt._realizers["si"]

    neg_frame = SemanticFrame(
        frame_type=FrameType.ASSERTION,
        predicate="located_on",
        arguments={
            ThematicRole.THEME: EntityReference(concept_name="ball", raw_text="ball"),
            ThematicRole.LOCATION: EntityReference(concept_name="table", raw_text="table"),
        },
        metadata=LanguageMetadata(language="en", polarity=False),
    )
    en_out = en_realizer.realize_frame(neg_frame)
    assert "is not on" in en_out
    si_out = si_realizer.realize_frame(neg_frame)
    assert "නැහැ" in si_out

    causal_frame = SemanticFrame(
        frame_type=FrameType.ASSERTION,
        predicate="causes",
        arguments={
            ThematicRole.THEME: EntityReference(concept_name="heat", raw_text="heat"),
            ThematicRole.LOCATION: EntityReference(
                concept_name="evaporation", raw_text="evaporation"
            ),
        },
    )
    causal_en = en_realizer.realize_frame(causal_frame)
    assert "causes" in causal_en
    assert " on " not in causal_en


def test_script_detection_code_switch_ambiguity_and_localized_errors() -> None:
    """Detect code-switching, Latin ambiguity, overrides, localized errors & multi-sense lookup."""
    d_si = detect_language_with_confidence("බෝලය මේසය මත තියෙනවා.")
    assert d_si.language == "si"
    assert d_si.is_code_switched is False

    d_mix = detect_language_with_confidence("Server status හොඳින් ක්‍රියාත්මක වේ.")
    assert d_mix.is_code_switched is True
    assert "Sinhala" in d_mix.scripts and "Latin" in d_mix.scripts

    d_de = detect_language_with_confidence("Wo ist der rote Ball auf dem Tisch?")
    assert d_de.language == "de"

    d_fr = detect_language_with_confidence("Où est le ballon rouge sur la table?")
    assert d_fr.language == "fr"

    d_ambig = detect_language_with_confidence("ok")
    assert d_ambig.ambiguous is True

    d_ovr = detect_language_with_confidence("The ball is on the table.", explicit_override="ta")
    assert d_ovr.language == "ta"
    assert d_ovr.override_applied is True

    # Unknown Sinhala/Tamil token does NOT coerce silently to NOUN
    si_store = LexicalOntologyStore(":memory:")
    si_store.upsert_concept_alignments([("si", "x_unknown_code", "x_unknown_code", 0.9, "test")])
    si_lex = SinhalaLexicon(ontology_store=si_store)
    unk = si_lex.lookup("x_unknown_code")
    assert unk and unk[0].pos == SinhalaPOS.UNKNOWN

    # Multi-sense non-masking lookup: local seed NOUN + store VERB both returned
    si_store.upsert_many(
        [
            LexicalOntologyRecord("බෝලය", "verb", "si", "verb sense"),
        ]
    )
    multi = si_lex.lookup("බෝලය")
    assert len(multi) >= 2
    assert {e.pos for e in multi} >= {SinhalaPOS.NOUN, SinhalaPOS.VERB}

    # Unknown Tamil returns TamilPOS.UNKNOWN cleanly if aligned without POS
    ta_store = LexicalOntologyStore(":memory:")
    ta_store.upsert_concept_alignments([("ta", "z_term", "z_term", 0.9, "test")])
    ta_lex = TamilLexicon(ontology_store=ta_store)
    assert ta_lex.lookup("z_term")[0].pos == TamilPOS.UNKNOWN

    # Localized profile messages load cleanly across languages
    graph = CognitiveGraph()
    rt = MultilingualLanguageRuntime(graph)
    assert rt.get_profile("si") is not None
    assert "භාෂාව" in (rt.get_profile("si").localized_messages or {}).get("unsupported_language", "")
    assert "மொழி" in (rt.get_profile("ta").localized_messages or {}).get("unsupported_language", "")
