"""Package B3 tests: Revision-keyed cache invalidation, lexical safety, and LanguageProfile validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hbllm.hcir.graph import (
    CognitiveGraph,
    ConceptNode,
    ConstructionNode,
    SkillNode,
)
from hbllm.hcir.language.core.profile import LanguageProfile, get_language_capabilities
from hbllm.hcir.language.core.universal_engine import UniversalLanguageParser
from hbllm.hcir.language.english.lexicon import EnglishLexicalEntry, EnglishLexicon, EnglishPOS
from hbllm.hcir.language.english.morphology import EnglishMorphology
from hbllm.hcir.language.runtime import MultilingualLanguageRuntime
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore, StoredLexicalEntry


def test_b3_equal_count_graph_and_lexicon_invalidation_and_command_scoping() -> None:
    """Equal-count graph edits, EN->SI switch, and equal-length lexicon edits invalidate caches cleanly."""
    graph = CognitiveGraph()
    graph.add_node(ConceptNode(id="c_1", label="alpha"))
    runtime = MultilingualLanguageRuntime(graph, ontology_store=LexicalOntologyStore(":memory:"))

    en_parser = runtime._parsers["en"]
    si_parser = runtime._parsers["si"]
    runtime._sync_dynamic_vocabulary(en_parser)
    runtime._sync_dynamic_vocabulary(si_parser)
    assert len(runtime._dyn_vocab_sigs) == 2

    # Equal-count replace in CognitiveGraph MUST increment revision and invalidate vocab cache
    prev_rev = graph.revision
    graph.remove_node("c_1")
    graph.add_node(ConceptNode(id="c_2", label="zyxwvut"))
    assert graph.node_count == 1
    assert graph.revision > prev_rev
    runtime._sync_dynamic_vocabulary(en_parser)
    assert "zyxwvut" in en_parser._morphology._normalizer._dynamic_vocab

    # Non-command ConstructionNode ("realize") MUST NOT be promoted to executable command verbs
    graph.add_node(
        ConstructionNode(
            id="cxn_realize_only",
            intent_type="realize",
            trigger_tokens=["foobarize"],
            syntactic_template="{?subj} foobarize {?obj}",
        )
    )
    # Valid command SkillNode WITH EXECUTE opcode IS promoted, and removed cleanly when deleted
    graph.add_node(
        SkillNode(
            id="sk_exec_1",
            skill_name="levitate",
            bytecode_stream={
                "instructions": [{"opcode": "execute", "params": {"capability": "sim.step"}}]
            },
        )
    )
    runtime._sync_dynamic_vocabulary(en_parser)
    assert "levitate" in en_parser._dynamic_command_verbs
    assert "foobarize" not in en_parser._dynamic_command_verbs

    graph.remove_node("sk_exec_1")
    runtime._sync_dynamic_vocabulary(en_parser)
    assert "levitate" not in en_parser._dynamic_command_verbs

    # Equal-length lexicon replacement invalidates EnglishMorphology cache via revision
    lex = EnglishLexicon()
    morph = EnglishMorphology(lex)
    b1 = morph._get_ed_suffix_bias()
    lex.remove_word("move")
    lex.add_entry(EnglishLexicalEntry(lemma="florb", pos=EnglishPOS.VERB))
    b2 = morph._get_ed_suffix_bias()
    assert b2 is not b1


def test_b3_profile_validation_reload_and_capability_matrix() -> None:
    """Strict LanguageProfile validation rejects invalid typology/placeholders; reloads apply live."""
    with pytest.raises(ValidationError):
        LanguageProfile.from_dict(
            {"iso_code": "xx", "name": "Bad", "typology": {"word_order": "OVS_BAD"}}
        )

    with pytest.raises(ValidationError):
        LanguageProfile.from_dict(
            {
                "iso_code": "xx",
                "name": "BadTpl",
                "templates": {"location_known": "{theme} is {invalid_placeholder}"},
            }
        )

    graph = CognitiveGraph()
    runtime = MultilingualLanguageRuntime(graph, ontology_store=LexicalOntologyStore(":memory:"))
    p_v1 = LanguageProfile.from_dict(
        {
            "iso_code": "zz",
            "name": "ZedLang",
            "profile_version": "1.0.0",
            "closed_class": {"command_verbs": {"zap": "device.zap"}},
        }
    )
    runtime.register_profile(p_v1)
    assert isinstance(runtime._parsers["zz"], UniversalLanguageParser)
    assert "zap" in runtime._parsers["zz"].profile.closed_class.command_verbs

    p_v2 = LanguageProfile.from_dict(
        {
            "iso_code": "zz",
            "name": "ZedLang",
            "profile_version": "2.0.0",
            "closed_class": {"command_verbs": {"glow": "device.glow"}},
        }
    )
    runtime.register_profile(p_v2)
    assert "glow" in runtime._parsers["zz"].profile.closed_class.command_verbs
    assert "zap" not in runtime._parsers["zz"].profile.closed_class.command_verbs

    mat = runtime.capability_matrix()
    assert mat["en"]["parse"] == "compositional_meaning_ir_v1"
    assert mat["de"]["dialogue"] == "unsupported"
    assert get_language_capabilities("xx")["parse"] == "unsupported"


def test_b3_lexicon_merges_ontology_senses_without_masking_and_protects_literals() -> None:
    """Local seeds do not hide distinct stored POS senses; normalizer protects literals."""
    store = LexicalOntologyStore(":memory:")
    store.upsert_many(
        [StoredLexicalEntry(language="en", lemma="move", pos="noun", definition="a turn")]
    )
    lex = EnglishLexicon(ontology_store=store)
    entries = lex.lookup("move")
    pos_tags = {e.pos for e in entries}
    assert EnglishPOS.VERB in pos_tags
    assert EnglishPOS.NOUN in pos_tags

    morph = EnglishMorphology(lex)
    norm = morph._normalizer
    assert (
        norm.normalize_token("https://example.org/move", is_sentence_start=False)
        == "https://example.org/move"
    )
    assert norm.normalize_token("foo_bar_id", is_sentence_start=False) == "foo_bar_id"
    assert norm.normalize_token("Blorfquax", is_sentence_start=False) == "Blorfquax"
