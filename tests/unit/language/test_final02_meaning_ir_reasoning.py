"""FINAL-02 (P0/P1): Recursive MeaningIR grounding, lossless persistence, and typed reasoning."""

from __future__ import annotations

from typing import Any

from hbllm.hcir.graph import PhysicalEntityNode
from hbllm.hcir.language.core.meaning_ir import (
    ConditionalClause,
    MeaningIR,
    PropositionIR,
    QuotationAttribution,
)
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _meaning_nodes(sys_obj: Any) -> list[tuple[Any, MeaningIR]]:
    out: list[tuple[Any, MeaningIR]] = []
    for n in sys_obj.workspace.graph.nodes_by_type(HCIRNodeType.EVIDENCE):
        props = getattr(n, "properties", None) or {}
        if "meaning_ir_json" in props:
            out.append((n, MeaningIR.from_canonical_json(props["meaning_ir_json"])))
    return out


def test_final02_recursive_grounding_rejects_ambiguity_and_unresolved_anaphor() -> None:
    """Lossy MeaningIR must recursively ground targets/anaphors instead of stamping grounding_success=True."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="f02_ground", memory_dir=None, enable_grounding=False)
    )
    try:
        lang_rt = sys_obj.dialogue_service._ensure_language_runtime()  # type: ignore[union-attr]
        # 1. Dangling anaphor inside compositional comparison fails grounding
        early, _frame, grounded, _ctx = lang_rt.analyze_turn(
            "Compare it with the red cube.", speaker="alice"
        )
        assert early is None and grounded is not None
        assert grounded.grounding_success is False
        assert "it" in [m.lower() for m in grounded.unresolved_mentions]

        # 2. Ambiguous physical referent across two tied entities fails closed with AMBIGUOUS_REFERENCE
        b1 = PhysicalEntityNode(
            id="ent_block_1",
            entity_type="block",
            entity_name="block_1",
            name="block_1",
            scope=Scope(tenant_id="default"),
        )
        b2 = PhysicalEntityNode(
            id="ent_block_2",
            entity_type="block",
            entity_name="block_2",
            name="block_2",
            scope=Scope(tenant_id="default"),
        )
        tx = sys_obj.workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=b1.id, node_data=b1.model_dump()
                ),
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=b2.id, node_data=b2.model_dump()
                ),
            ],
            author="test_seed",
        )
        assert tx.is_committed

        early2, _frame2, grounded2, _ctx2 = lang_rt.analyze_turn(
            "Compare the block and the shelf without changing either.", speaker="alice"
        )
        assert early2 is None and grounded2 is not None
        assert grounded2.grounding_success is False
        assert grounded2.grounding_error is not None
        assert "ambiguous" in grounded2.grounding_error.value.lower()
    finally:
        sys_obj.close()


def test_final02_lossless_meaning_ir_roundtrip_persistence() -> None:
    """Persisted EvidenceNode stores full canonical MeaningIR (children, variables, scope, attribution, spans)."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="f02_persist", memory_dir=None, enable_grounding=False)
    )
    try:
        sys_obj.process_dialogue("Every red block except the cracked block is on the shelf.")
        sys_obj.process_dialogue("Alice told Bob that the valve was closed.")
        sys_obj.process_dialogue("If the box is red, the cup is blue, otherwise it is green.")

        # Conditional command must refuse without executing or writing
        pre_n = sys_obj.workspace.graph.node_count
        r_cmd = sys_obj.process_dialogue("If the alarm fires, evacuate the room, otherwise stay.")
        assert not r_cmd.is_success
        assert sys_obj.workspace.graph.node_count == pre_n

        persisted = _meaning_nodes(sys_obj)
        roots = [type(mir.root) for _, mir in persisted]
        assert PropositionIR in roots
        assert QuotationAttribution in roots
        assert ConditionalClause in roots

        for node, mir in persisted:
            props = node.properties
            assert props["meaning_ir_schema"] == "meaning_ir/v1"
            assert props["meaning_ir_digest"] == mir.canonical_digest()
            assert mir.source_spans
            if isinstance(mir.root, PropositionIR):
                theme = mir.root.get_role("theme")
                assert theme is not None and theme.quantifier is not None
                assert theme.quantifier.variable.startswith("?")
                assert theme.quantifier.exception_concept is not None
            if isinstance(mir.root, QuotationAttribution):
                assert props["embedded_truth_asserted"] is False
            if isinstance(mir.root, ConditionalClause):
                assert props["embedded_truth_asserted"] is False
                assert props["is_executable"] is False
    finally:
        sys_obj.close()


def test_final02_conjunction_disjunction_quantifiers_and_exceptions() -> None:
    """Conjunction asserts both; OR leaves branches unknown; quantifiers enforce exceptions and minimal pairs."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="f02_logic", memory_dir=None, enable_grounding=False)
    )
    try:
        # Conjunction vs Disjunction
        sys_obj.process_dialogue("The cup is red and the bowl is blue.")
        sys_obj.process_dialogue("The valve is open or the pump is active.")

        r_cup = sys_obj.process_dialogue("Is the cup red?")
        assert r_cup.epistemic_state is not None and r_cup.epistemic_state.is_known is True
        assert r_cup.epistemic_state.support_count >= 1

        r_valve = sys_obj.process_dialogue("Is the valve open?")
        assert r_valve.epistemic_state is not None
        assert r_valve.epistemic_state.is_known is False
        assert (
            "disjunction" in r_valve.response_text.lower()
            or "unknown" in r_valve.response_text.lower()
        )

        # Universal + Exception
        sys_obj.process_dialogue("Every red block except the cracked block is on the shelf.")
        r_exc = sys_obj.process_dialogue("Is the cracked block on the shelf?")
        assert r_exc.epistemic_state is not None
        assert r_exc.epistemic_state.is_known is True
        assert r_exc.epistemic_state.contradiction_count >= 1
        assert "no" in r_exc.response_text.lower()

        r_inc = sys_obj.process_dialogue("Is a smooth red block on the shelf?")
        assert r_inc.epistemic_state is not None
        assert r_inc.epistemic_state.is_known is True
        assert r_inc.epistemic_state.support_count >= 1

        # Minimal pair: Not all vs No
        sys_obj.process_dialogue("Not all crates are heavy.")
        r_crate = sys_obj.process_dialogue("Is crate_1 heavy?")
        assert r_crate.epistemic_state is not None and r_crate.epistemic_state.is_known is False
    finally:
        sys_obj.close()


def test_final02_dimensional_unit_comparisons_no_substring_cheat() -> None:
    """Dimensional comparisons normalize SI units, reject incompatible dimensions, and refuse substring fakes."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="f02_units", memory_dir=None, enable_grounding=False)
    )
    try:
        # Without measurements, even mentioning both terms in prose MUST NOT return is_known=True
        sys_obj.process_dialogue("Pipe A is metal and Pipe B is plastic.")
        r_empty = sys_obj.process_dialogue("Is Pipe A longer than Pipe B?")
        assert r_empty.epistemic_state is not None
        assert r_empty.epistemic_state.is_known is False

        # Add dimensional measurements in mixed compatible units (2 m vs 150 cm -> 2.0 m > 1.5 m)
        sys_obj.process_dialogue("Pipe A length is 2 m.")
        sys_obj.process_dialogue("Pipe B length is 150 cm.")
        r_longer = sys_obj.process_dialogue("Is Pipe A longer than Pipe B?")
        assert r_longer.epistemic_state is not None
        assert r_longer.epistemic_state.is_known is True
        assert r_longer.epistemic_state.support_count >= 1
        assert r_longer.response_text.lower().startswith("yes")

        r_shorter = sys_obj.process_dialogue("Is Pipe A shorter than Pipe B?")
        assert r_shorter.epistemic_state is not None
        assert r_shorter.epistemic_state.is_known is True
        assert r_shorter.epistemic_state.contradiction_count >= 1
        assert r_shorter.response_text.lower().startswith("no")

        # Incompatible dimensions (length in m vs mass in kg) MUST refuse numeric comparison
        sys_obj.process_dialogue("Box C mass is 5 kg.")
        r_incompat = sys_obj.process_dialogue("Compare Pipe A and Box C.")
        assert r_incompat.epistemic_state is not None
        assert r_incompat.epistemic_state.is_known is False
        assert "incompatible" in r_incompat.response_text.lower()
    finally:
        sys_obj.close()


def test_final02_temporal_qualifiers_and_attributed_reports() -> None:
    """Historical facts do not masquerade as current facts; reported claims never auto-verify."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(world_id="f02_temp_rep", memory_dir=None, enable_grounding=False)
    )
    try:
        # Temporal scoping: "Before 2020" vs "now"
        sys_obj.process_dialogue("Before 2020, the server used port 8080.")
        r_now = sys_obj.process_dialogue("Does the server use port 8080 now?")
        assert r_now.epistemic_state is not None
        assert r_now.epistemic_state.is_known is False

        # Attributed report: embedded clause is NOT promoted to world truth
        sys_obj.process_dialogue("Alice told Bob that the turbine is overheating.")
        r_direct = sys_obj.process_dialogue("Is the turbine overheating?")
        assert r_direct.epistemic_state is not None
        assert r_direct.epistemic_state.is_known is False
        assert "alice" in r_direct.response_text.lower()

        r_rep = sys_obj.process_dialogue("Did Alice say that the turbine is overheating?")
        assert r_rep.epistemic_state is not None
        assert r_rep.epistemic_state.is_known is True
    finally:
        sys_obj.close()
