"""Reproduction and closure tests for Package A narrow closure gates A-G01..A-G04."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from hbllm.benchmarks.language_heldout_eval import _evaluate_case_response
from hbllm.benchmarks.semantic_eval import SemanticRubricEvaluator
from hbllm.hcir.capabilities.memory_capabilities import MemoryCapabilityExecutor
from hbllm.hcir.graph import BeliefNode, ConceptNode, HCIREdge, HCIREdgeType
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.kernel.transaction_manager import IVerificationStage
from hbllm.hcir.language.core.dialogue_state import DialogueStateManager
from hbllm.hcir.language.core.discourse import ExpositoryProseProcessor
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.grounding import GroundingResolver
from hbllm.hcir.language.core.reference import ReferenceResolver
from hbllm.hcir.language.core.semantic_frame import (
    EntityReference,
    FrameType,
    LanguageMetadata,
    SemanticFrame,
    ThematicRole,
)
from hbllm.hcir.language.core.turn_context import TurnContext
from hbllm.hcir.language.ontology_bootstrap import LexicalOntologyRecord, OntologyBootstrapper
from hbllm.hcir.language.reading_curriculum import repair_pending_store_records
from hbllm.hcir.nodes import NodeLifecycle, PhysicalEntityNode
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope, TrustTier
from hbllm.hcir.workspace_tiers import TieredWorkspace
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _scoped_principal(
    pid: str,
    *,
    role: str = "operator",
    trust_tier: TrustTier = TrustTier.MEMBER,
    tenant_id: str = "t1",
) -> Any:
    base = PrincipalContext(
        principal_id=pid,
        role_tag=role,
        trust_tier=trust_tier,
        auth_method="bearer_token",
        auth_confidence=0.95,
    )
    return SimpleNamespace(
        principal_id=base.principal_id,
        role_tag=base.role_tag,
        trust_tier=base.trust_tier,
        auth_method=base.auth_method,
        auth_confidence=base.auth_confidence,
        expires_at=base.expires_at,
        tenant_id=tenant_id,
        effective_trust_tier=base.effective_trust_tier,
    )


def test_ag01_full_turn_preflight_aborts_unexplained_denied_and_nonlive_turns() -> None:
    """A-G01: Unresolved clauses, denied commands, failed assertions, and non-live embeddings abort whole turn."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="ag01_gate", tenant_id="t1", memory_dir=None, enable_grounding=False
        )
    )
    calls: list[tuple[str, dict[str, Any]]] = []
    impls = sys.services.capability_resolver.list_implementations("memory.store")
    assert impls
    orig_exec = impls[0].executor.execute

    async def _spy_exec(params: dict[str, Any]) -> dict[str, Any]:
        calls.append((str(params.get("capability", "memory.store")), dict(params)))
        return await orig_exec(params)

    try:
        impls[0].executor.execute = _spy_exec  # type: ignore[method-assign]
        p_member = _scoped_principal(
            "alice_p", role="member", trust_tier=TrustTier.MEMBER, tenant_id="t1"
        )

        # Register two identical cubes to test ambiguous assertion mixed with a command
        c1 = PhysicalEntityNode(
            id="cube_1", entity_name="cube", entity_type="cube", scope=Scope(tenant_id="t1")
        )
        c2 = PhysicalEntityNode(
            id="cube_2", entity_name="cube", entity_type="cube", scope=Scope(tenant_id="t1")
        )
        sys.workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=c1.id, node_data=c1.model_dump()
                ),
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=c2.id, node_data=c2.model_dump()
                ),
            ],
            author="setup",
            tenant_id="t1",
        )
        before_w = len(list(sys.workspace.graph.all_nodes()))
        before_p = len(list(sys.tiered_workspace.persistent.graph.all_nodes()))

        # 1. Harmless command + ordinary unresolved nonsense parse MUST abort with 0 calls/writes
        r_unres = sys.process_dialogue(
            "Remember that titanium is dense. Blorfquax the zorp!",
            speaker_id="alice",
            session_id="s1",
            principal=p_member,
        )
        assert r_unres.is_success is False
        assert calls == []
        assert len(list(sys.workspace.graph.all_nodes())) == before_w
        assert len(list(sys.tiered_workspace.persistent.graph.all_nodes())) == before_p

        # 2. Harmless command + later unknown/unauthorized command MUST abort BEFORE executing first command
        r_denied = sys.process_dialogue(
            "Remember that titanium is dense. Frobnicate the reactor.",
            speaker_id="alice",
            session_id="s1",
            principal=p_member,
        )
        assert r_denied.is_success is False
        assert calls == []
        assert len(list(sys.workspace.graph.all_nodes())) == before_w
        assert len(list(sys.tiered_workspace.persistent.graph.all_nodes())) == before_p

        # 3. Ambiguous/failed assertion mixed with command MUST abort whole turn
        r_amb = sys.process_dialogue(
            "The cube is on the desk. Remember that titanium is dense.",
            speaker_id="alice",
            session_id="s1",
            principal=p_member,
        )
        assert r_amb.is_success is False
        assert calls == []

        # 4. Conditional & reported instructions must NOT execute or persist
        for phrase in (
            "Unless the interlock clears, remember that fault occurred.",
            "She asked if you could remember that backup failed.",
            "Do not remember that secret is exposed.",
        ):
            r_nonlive = sys.process_dialogue(
                phrase, speaker_id="alice", session_id="s1", principal=p_member
            )
            assert r_nonlive.is_success is False
            assert calls == []
            assert len(list(sys.workspace.graph.all_nodes())) == before_w
            assert len(list(sys.tiered_workspace.persistent.graph.all_nodes())) == before_p
    finally:
        sys.close()


def test_ag02_bidirectional_cross_tier_compensation_honest_receipts_and_scoped_repair(
    tmp_path: Path,
) -> None:
    """A-G02: Persistent succeeds + working rejects triggers persistent compensation; summaries & repair are honest/scoped."""
    from hbllm.hcir.kernel.contracts import HCIRPersistenceError

    # 1. Reverse failure: persistent accepts, working_state rejects -> persistent MUST be rolled back/compensated
    tw = TieredWorkspace(tenant_id="t_ag02")

    class _RejectWorking(IVerificationStage):
        name = "reject_working"

        def verify(self, transaction: Any, workspace: Any) -> bool:
            return False

    tw.working_state.transaction_manager.add_verification_stage(_RejectWorking())
    gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)
    before_p_nodes = {n.id for n in tw.persistent.graph.all_nodes()}
    before_p_edges = {e.id for e in tw.persistent.graph.edges.values()}

    f_prop = GroundingResolver(tw.working_state.graph, workspace=tw.working_state).ground_frame(
        SemanticFrame(
            frame_type=FrameType.ASSERTION,
            predicate="is_a",
            arguments={
                ThematicRole.THEME: EntityReference(raw_text="osmium", concept_name="osmium"),
                ThematicRole.PATIENT: EntityReference(raw_text="metal", concept_name="metal"),
            },
            metadata=LanguageMetadata(raw_text="Osmium is a metal.", language="en"),
        )
    )
    with pytest.raises(HCIRPersistenceError):
        gw.process_assertion(f_prop, speaker="alice")

    assert {n.id for n in tw.persistent.graph.all_nodes()} == before_p_nodes
    assert {e.id for e in tw.persistent.graph.edges.values()} == before_p_edges

    # 2. ExpositoryProseProcessor when graph commit rejects MUST NOT claim "Extracted and stored"
    tw_fail = TieredWorkspace(tenant_id="t_ag02b")
    tw_fail.persistent.transaction_manager.add_verification_stage(_RejectWorking())
    refs = ReferenceResolver()
    prose = ExpositoryProseProcessor()
    summary = prose.ingest_prose(
        "Iridium is a dense metal. Osmium causes hardening.",
        workspace=tw_fail.working_state,
        tiered_workspace=tw_fail,
        reference_resolver=refs,
        origin=None,
    )
    assert summary.nodes_committed == 0
    assert "extracted and stored" not in summary.summary_text.lower()
    assert summary.is_success is False
    assert refs.active_topic() is None

    # 3. Tenant- & store-scoped repair queue isolation
    class _FailStore:
        store_id = "store_a"

        def upsert_many(self, *_a: Any, **_kw: Any) -> tuple[int, int]:
            raise RuntimeError("disk full")

    tw_rep = TieredWorkspace(tenant_id="tenant_a")
    boot = OntologyBootstrapper()
    stats = boot.commit_records(
        [LexicalOntologyRecord("rhodium", "noun", "en", "A metal", hypernyms=("metal",))],
        tw_rep.persistent,
        ontology_store=cast(Any, _FailStore()),
        grant=tw_rep.system_grant,
    )
    assert stats.extra.get("store_failed") is True

    store_b = LexicalOntologyStore(tmp_path / "b.db")
    store_a = LexicalOntologyStore(tmp_path / "a.db")
    try:
        # Wrong tenant MUST NOT receive tenant_a's pending repair records
        replayed_b = repair_pending_store_records(store_b, tenant_id="tenant_b", store_id="store_a")
        assert replayed_b == 0
        assert not store_b.has_word("rhodium")

        # Correct tenant repairs idempotently
        replayed_a = repair_pending_store_records(store_a, tenant_id="tenant_a", store_id="store_a")
        assert replayed_a >= 1
        assert store_a.has_word("rhodium")
        # Second replay is idempotent (0 remaining)
        assert repair_pending_store_records(store_a, tenant_id="tenant_a", store_id="store_a") == 0
    finally:
        store_a.close()
        store_b.close()


@pytest.mark.asyncio
async def test_ag03_principal_bound_persisted_context_and_strict_forget() -> None:
    """A-G03: Persisted dialogue context & forget isolate principals sharing tenant/speaker/session names."""
    tw = TieredWorkspace(tenant_id="tenant_a")
    dsm = DialogueStateManager(
        graph=tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw
    )

    alice_ctx = TurnContext(
        tenant_id="tenant_a",
        speaker_id="shared_user",
        session_id="shared_sess",
        principal=_scoped_principal("alice_p", tenant_id="tenant_a"),
    )
    bob_ctx = TurnContext(
        tenant_id="tenant_a",
        speaker_id="shared_user",
        session_id="shared_sess",
        principal=_scoped_principal("bob_p", tenant_id="tenant_a"),
    )

    ep_id = dsm.record_turn(
        tenant_id="tenant_a",
        speaker_id="shared_user",
        session_id="shared_sess",
        language="en",
        pragmatic_act="greeting",
        utterance="My name is Alice",
        response="Hello Alice!",
        bindings={"speaker_name": "Alice"},
        persist_slots=("speaker_name",),
        turn_context=alice_ctx,
    )
    assert ep_id is not None

    alice_snap = dsm.get_context(turn_context=alice_ctx)
    bob_snap = dsm.get_context(turn_context=bob_ctx)
    assert alice_snap.speaker_slots.get("speaker_name") == "Alice"
    assert bob_snap.speaker_slots.get("speaker_name") != "Alice"

    # Delimiter collision check: ("a:b", "c", "s") vs ("a", "b:c", "s") must never share node IDs
    assert dsm.context_node_id("a:b", "c", "s", principal_id="p1") != dsm.context_node_id(
        "a", "b:c", "s", principal_id="p1"
    )

    # Scoped forget: unowned/blank owner CANNOT be deleted by authenticated user alice_p
    blank_belief = BeliefNode(
        id="b_unowned_mercury",
        statement="mercury is liquid",
        claim="mercury is liquid",
        scope=Scope(tenant_id="tenant_a"),
        properties={},
    )
    alice_belief = BeliefNode(
        id="b_alice_gallium",
        statement="gallium melts in hand",
        claim="gallium melts in hand",
        scope=Scope(tenant_id="tenant_a"),
        properties={"owner_principal_id": "alice_p"},
    )
    tw.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=blank_belief.id,
                node_data=blank_belief.model_dump(),
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=alice_belief.id,
                node_data=alice_belief.model_dump(),
            ),
        ],
        author="setup",
        grant=tw.system_grant,
    )
    mem_exec = MemoryCapabilityExecutor("memory.forget", tiered_workspace=tw)

    res_blank = await mem_exec.execute(
        {
            "capability": "memory.forget",
            "content": "mercury",
            "tenant_id": "tenant_a",
            "principal_id": "alice_p",
        }
    )
    assert res_blank.get("ok") is False
    assert res_blank.get("status") == "forbidden"
    assert tw.persistent.get_node("b_unowned_mercury").lifecycle != NodeLifecycle.FORGOTTEN  # type: ignore[union-attr]

    # Partial-failure forget: if working_state has a copy whose commit rejects while persistent commits,
    # forget MUST NOT claim ok=True / full forgotten!
    tw.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=alice_belief.id,
                node_data=alice_belief.model_dump(),
            )
        ],
        author="setup",
        grant=tw.system_grant,
    )

    class _RejectOnce(IVerificationStage):
        name = "reject_forget_working"

        def verify(self, transaction: Any, workspace: Any) -> bool:
            return transaction.author != "memory_forget"

    tw.working_state.transaction_manager.add_verification_stage(_RejectOnce())
    res_part = await mem_exec.execute(
        {
            "capability": "memory.forget",
            "content": "gallium",
            "tenant_id": "tenant_a",
            "principal_id": "alice_p",
        }
    )
    assert res_part.get("ok") is False


def test_ag04_directional_semantic_claims_and_canonical_state_digest() -> None:
    """A-G04: Wrong relation, swapped args, wrong hypernym direction, and same-count/edge-only mutations fail."""
    ev = SemanticRubricEvaluator()

    # 1. Wrong relation MUST fail ("destroys" != "is_a")
    ok_rel, _ = _evaluate_case_response(
        {
            "id": "ag04_rel",
            "expected_claims": [{"subject": "prism", "relation": "is_a", "obj": "instrument"}],
            "expect_known": True,
        },
        SimpleNamespace(
            is_success=True,
            response_text="The prism destroys an instrument.",
            epistemic_state=SimpleNamespace(is_known=True),
        ),
    )
    assert ok_rel is False

    # 2. Subject in different sentence from object MUST fail
    ok_split, _ = _evaluate_case_response(
        {
            "id": "ag04_split",
            "expected_claims": [{"subject": "prism", "relation": "is_a", "obj": "instrument"}],
            "expect_known": True,
        },
        SimpleNamespace(
            is_success=True,
            response_text="A prism is an animal. A telescope is an instrument.",
            epistemic_state=SimpleNamespace(is_known=True),
        ),
    )
    assert ok_split is False

    # 3. Reversed causal role MUST fail
    ok_swap, _ = _evaluate_case_response(
        {
            "id": "ag04_swap",
            "expected_claims": [{"subject": "voltage", "relation": "causes", "obj": "torque"}],
            "expect_known": True,
        },
        SimpleNamespace(
            is_success=True,
            response_text="Torque causes voltage.",
            epistemic_state=SimpleNamespace(is_known=True),
        ),
    )
    assert ok_swap is False

    # 4. Directional taxonomy: parent does NOT entail child (animal -/-> mammal), child DOES entail parent
    ok_parent_to_child, _ = ev.verify_claims(
        {"expected_claims": [{"subject": "dog", "relation": "is_a", "obj": "mammal"}]},
        "A dog is an animal.",
    )
    assert ok_parent_to_child is False
    ok_child_to_parent, _ = ev.verify_claims(
        {"expected_claims": [{"subject": "dog", "relation": "is_a", "obj": "animal"}]},
        "A dog is a mammal.",
    )
    assert ok_child_to_parent is True

    # 5. Canonical state digest catches same-count UPSERT, edge-only write, and missing instrumentation
    tw = TieredWorkspace(tenant_id="t_ag04")
    fake_sys = SimpleNamespace(workspace=tw.working_state, tiered_workspace=tw)
    c1 = ConceptNode(id="c_alpha", label="alpha", definition="first")
    c2 = ConceptNode(id="c_beta", label="beta", definition="second")
    tw.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=c1.id, node_data=c1.model_dump()
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=c2.id, node_data=c2.model_dump()
            ),
        ],
        author="setup",
    )
    snap0 = ev.capture_state_snapshot(fake_sys)

    # Edge-only mutation keeps identical node count!
    tw.working_state.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_EDGE,
                edge=HCIREdge(
                    id="e_edge_only",
                    edge_type=HCIREdgeType.CAUSES,
                    sources=["c_alpha"],
                    targets=["c_beta"],
                ),
            )
        ],
        author="setup",
    )
    ok_edge, reason_edge = ev.verify_state_assertions(
        {"state_assertions": {"forbid_graph_writes": True}},
        fake_sys,
        pre_state=snap0,
    )
    assert ok_edge is False and "edge" in reason_edge or "digest" in reason_edge

    # Missing instrumentation must fail closed when state_assertions is declared
    ok_missing, _ = ev.verify_state_assertions(
        {"state_assertions": {"forbid_graph_writes": True}},
        None,
        pre_state=None,
    )
    assert ok_missing is False
