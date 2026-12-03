"""Unit tests for HCIRCompiler 4-step unknown-instruction QUERY/WAIT resolution."""

from __future__ import annotations

from hbllm.hcir.bytecode import Opcode
from hbllm.hcir.compiler import HCIRCompiler, IntentType, SemanticAST, SemanticSlot
from hbllm.hcir.graph import BeliefNode, HCIRNodeType, SkillNode
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace_tiers import TieredWorkspace


def test_unknown_verb_resolves_from_persistent_definition_and_commits_construction() -> None:
    store = SQLiteEventStore(":memory:")
    tw = TieredWorkspace(persistent_store=store, tenant_id="t_comp")
    defn_belief = BeliefNode(
        id="belief_def_bloop",
        claim="To bloop an object means to push the object",
        statement="To bloop an object means to push the object",
        epistemic_confidence=0.95,
        scope=Scope(tenant_id="t_comp"),
        provenance=Provenance(created_by="reading"),
    )
    tw.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=defn_belief.id,
                node_data=defn_belief.model_dump(),
            )
        ],
        author="test_seed",
        grant=tw.system_grant,
        tenant_id="t_comp",
    )

    compiler = HCIRCompiler(tenant_id="t_comp", tiered_workspace=tw, language="en")
    ast = SemanticAST(
        intent=IntentType.ACT,
        action="bloop",
        subject="crate_1",
        raw_text="bloop crate_1",
        slots=[SemanticSlot(name="unknown_verb", value="bloop")],
    )
    stream = compiler.resolve_unknown_instruction(ast, author="test")
    opcodes = [ins.opcode for ins in stream.instructions]
    assert Opcode.CALL in opcodes

    cxn_ids = {n.id for n in tw.brain.graph.nodes_by_type(HCIRNodeType.CONSTRUCTION)}
    assert "cxn_en_bloop" in cxn_ids
    skill_ids = {n.id for n in tw.brain.graph.nodes_by_type(HCIRNodeType.SKILL)}
    assert any("bloop" in sid for sid in skill_ids)

    # Subsequent lookup finds the learned construction/skill without probing again
    stream2 = compiler.resolve_unknown_instruction(ast, author="test")
    assert Opcode.CALL in [ins.opcode for ins in stream2.instructions]
    store.close()


def test_truly_unknown_verb_emits_fork_query_rollback_wait_pipeline() -> None:
    store = SQLiteEventStore(":memory:")
    tw = TieredWorkspace(persistent_store=store, tenant_id="t_comp")
    compiler = HCIRCompiler(tenant_id="t_comp", tiered_workspace=tw, language="en")
    ast = SemanticAST(
        intent=IntentType.ACT,
        action="frobnicate",
        subject="valve_7",
        raw_text="frobnicate valve_7",
        slots=[SemanticSlot(name="unknown_verb", value="frobnicate")],
    )
    stream = compiler.resolve_unknown_instruction(ast, author="test")
    opcodes = [ins.opcode for ins in stream.instructions]
    assert opcodes == [
        Opcode.ASSERT,
        Opcode.FORK,
        Opcode.QUERY,
        Opcode.ROLLBACK,
        Opcode.WAIT,
    ]
    wait_ins = stream.instructions[-1]
    assert wait_ins.params["pattern"]["nodes"][0]["id"] == "cxn_en_frobnicate"
    unknowns = tw.brain.graph.nodes_by_type(HCIRNodeType.UNKNOWN)
    assert len(unknowns) == 1
    assert "frobnicate" in unknowns[0].question
    store.close()


def test_collect_skill_nodes_enforces_tenant_isolation() -> None:
    store = SQLiteEventStore(":memory:")
    tw = TieredWorkspace(persistent_store=store, tenant_id="t_a")
    other_skill = SkillNode(
        id="skill_other_tenant",
        skill_name="secret_verb",
        description="belongs to another tenant",
        scope=Scope(tenant_id="t_b"),
    )
    tw.brain.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=other_skill.id,
                node_data=other_skill.model_dump(),
            )
        ],
        author="test",
        grant=tw.system_grant,
        tenant_id="t_b",
    )
    compiler = HCIRCompiler(tenant_id="t_a", tiered_workspace=tw, language="en")
    assert compiler._find_skill_for_verb("secret_verb") is None
    store.close()
