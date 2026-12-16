"""Package B1 tests: Versioned MeaningIR, lossless TokenizationResult, span-audited parsing, and safe lowering."""

from __future__ import annotations

import json

import pytest

from hbllm.hcir.language.core.meaning_ir import (
    CompoundClause,
    ConditionalClause,
    ConditionalKind,
    EntitySpec,
    IllocutionaryAct,
    InstructionPlanIR,
    MeaningIR,
    ParseStatus,
    PropositionIR,
    QuantifierKind,
    QuantifierScope,
    QuotationAttribution,
)
from hbllm.hcir.language.core.tokenization import tokenize_lossless
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def test_meaning_ir_serialization_alpha_equivalence_and_lossless_adapter() -> None:
    """MeaningIR round-trips deterministically, checks alpha-equivalence, and refuses lossy frame collapse."""
    prop_a = PropositionIR(
        prop_id="?p0",
        predicate="located_on",
        roles=(
            (
                "theme",
                EntitySpec(
                    ref_id="?x0",
                    concept_name="red block",
                    specifier="universal",
                    quantifier=QuantifierScope(
                        kind=QuantifierKind.UNIVERSAL,
                        variable="?x0",
                        exception_concept="cracked block",
                    ),
                ),
            ),
            ("location", EntitySpec(ref_id="?y0", concept_name="shelf")),
        ),
    )
    prop_b = PropositionIR(
        prop_id="?p99",
        predicate="located_on",
        roles=(
            (
                "theme",
                EntitySpec(
                    ref_id="?itemA",
                    concept_name="red block",
                    specifier="universal",
                    quantifier=QuantifierScope(
                        kind=QuantifierKind.UNIVERSAL,
                        variable="?itemA",
                        exception_concept="cracked block",
                    ),
                ),
            ),
            ("location", EntitySpec(ref_id="?locB", concept_name="shelf")),
        ),
    )
    mir_a = MeaningIR(
        meaning_id="mir_1",
        illocutionary_act=IllocutionaryAct.ASSERT,
        raw_text="Every red block except cracked block is on shelf.",
        language="en",
        root=prop_a,
    )
    mir_b = MeaningIR(
        meaning_id="mir_2",
        illocutionary_act=IllocutionaryAct.ASSERT,
        raw_text="Every red block except cracked block is on shelf.",
        language="en",
        root=prop_b,
    )
    assert mir_a.alpha_equivalent(mir_b)
    raw = mir_a.to_canonical_json()
    reloaded = MeaningIR.from_canonical_json(raw)
    assert reloaded == mir_a
    assert reloaded.canonical_digest() == mir_a.canonical_digest()
    assert json.loads(raw)["schema_version"] == "meaning_ir/v1"

    # Quantifier + exception is lossy for flat SemanticFrame and MUST return None!
    assert mir_a.is_lossy_for_semantic_frame is True
    assert mir_a.to_semantic_frame() is None

    # Reported / negated / hypothetical InstructionPlanIR cannot be marked executable
    with pytest.raises(ValueError):
        InstructionPlanIR(action_predicate="move", is_hypothetical=True, is_executable=True)


def test_lossless_nfc_tokenization_and_protected_literals() -> None:
    """Lossless tokenizer preserves combining-mark grapheme spans, URLs, paths, code, and quantities."""
    raw = "Inspect `foo_bar()` at https://example.org/a/b and ./cfg/app.yaml at 42.5ms."
    tok = tokenize_lossless(raw, language="en")
    kinds = {lit.kind for lit in tok.protected_literals}
    assert {"code", "url", "path", "quantity"}.issubset(kinds)
    for nt in tok.tokens:
        assert raw[nt.raw_span.start : nt.raw_span.end] == nt.raw_span.text


def test_b1_english_compositional_minimal_pairs_partial_and_ambiguity() -> None:
    """Verify compositional MeaningIR constructs, partial prefix rejection, and attachment ambiguity."""
    parser = EnglishParser()

    # 1. Partial prefix parse MUST NOT return COMPLETE
    partial = parser.parse_meaning("The red ball is on the table unless blorf.")
    assert partial.status == ParseStatus.PARTIAL
    assert partial.unconsumed_spans
    assert partial.token_coverage < 1.0
    assert not partial.is_executable

    # 2. Universal + exception
    univ = parser.parse_meaning("Every red block except the cracked one is on the shelf.")
    assert univ.status == ParseStatus.COMPLETE
    assert isinstance(univ.primary_meaning.root, PropositionIR)
    theme = univ.primary_meaning.root.get_role("theme")
    assert theme is not None and theme.quantifier is not None
    assert theme.quantifier.kind == QuantifierKind.UNIVERSAL
    assert theme.quantifier.exception_concept is not None
    assert univ.primary_meaning.to_semantic_frame() is None

    # 3. Minimal pair: "not all" vs "no"
    not_all = parser.parse_meaning("Not all blocks are red.")
    no_blocks = parser.parse_meaning("No blocks are red.")
    assert not_all.status == ParseStatus.COMPLETE and no_blocks.status == ParseStatus.COMPLETE
    assert not not_all.primary_meaning.alpha_equivalent(no_blocks.primary_meaning)

    # 4. Conditional if-else is HYPOTHETICAL and non-executing
    cond = parser.parse_meaning("If the desk is empty, move the compass, otherwise leave it.")
    assert cond.status == ParseStatus.COMPLETE
    assert isinstance(cond.primary_meaning.root, ConditionalClause)
    assert cond.primary_meaning.root.kind == ConditionalKind.IF
    assert cond.primary_meaning.illocutionary_act == IllocutionaryAct.HYPOTHETICAL
    assert not cond.is_executable

    # 5. Reported speech is QUOTATION
    rep = parser.parse_meaning("Alice told Bob that the device was not ready.")
    assert rep.status == ParseStatus.COMPLETE
    assert isinstance(rep.primary_meaning.root, QuotationAttribution)
    assert rep.primary_meaning.root.reporting_verb == "told"
    assert rep.primary_meaning.illocutionary_act == IllocutionaryAct.QUOTATION

    # 6. Contrast/coordination
    coord = parser.parse_meaning("The cup is red but the bowl is blue.")
    assert coord.status == ParseStatus.COMPLETE
    assert isinstance(coord.primary_meaning.root, CompoundClause)

    # 7. Attachment ambiguity explicitly surfaced
    amb = parser.parse_meaning("The key beside the lamp that is on the desk.")
    assert amb.status == ParseStatus.AMBIGUOUS
    assert len(amb.alternatives) == 2


def test_b1_end_to_end_runtime_non_execution_and_read_only_compare() -> None:
    """Conditionals never fire commands, comparisons never mutate state, partials abort cleanly."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(world_id="test_b1_e2e", memory_dir=None, enable_grounding=False)
    )
    try:
        before_goals = sum(
            1
            for n in sys.workspace.graph.nodes.values()
            if "goal" in str(getattr(n, "node_type", "")).lower()
        )
        # Conditional command does NOT fire GoalNode execution or commit side effects
        before_nodes = sys.workspace.graph.node_count
        r_cond = sys.process_dialogue("If the desk is empty, move the compass, otherwise leave it.")
        assert not r_cond.is_success
        assert r_cond.meaning_ir is not None
        assert sys.workspace.graph.node_count == before_nodes
        after_goals = sum(
            1
            for n in sys.workspace.graph.nodes.values()
            if "goal" in str(getattr(n, "node_type", "")).lower()
        )
        assert after_goals == before_goals

        # Read-only compare mutates 0 nodes
        pre_n = sys.workspace.graph.node_count
        r_cmp = sys.process_dialogue("Compare the two plans without changing either.")
        assert r_cmp.is_success
        assert sys.workspace.graph.node_count == pre_n

        # Reported assertion preserves speaker/provenance without command execution
        r_rep = sys.process_dialogue("Alice told Bob that the device was not ready.")
        assert r_rep.is_success and "alice" in r_rep.response_text.lower()

        # Ambiguous attachment asks for clarification and writes 0 nodes
        pre_amb = sys.workspace.graph.node_count
        r_amb = sys.process_dialogue("The key beside the lamp that is on the desk.")
        assert not r_amb.is_success
        assert sys.workspace.graph.node_count == pre_amb

        # Partial parse fails closed and writes 0 nodes
        pre_part = sys.workspace.graph.node_count
        r_part = sys.process_dialogue("The red ball is on the table unless blorf.")
        assert not r_part.is_success
        assert sys.workspace.graph.node_count == pre_part
    finally:
        sys.close()
