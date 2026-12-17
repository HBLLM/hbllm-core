"""FINAL-01 (P0): Transaction-scoped cross-tier recovery, CAS compensation, and crash recovery tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.kernel.contracts import HCIRPersistenceError
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.semantic_frame import GroundedSemanticFrame
from hbllm.hcir.language.core.turn_context import TurnContext
from hbllm.hcir.language.core.tx_journal import SagaState
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.hcir.nodes import ConceptNode, HCIREdgeType
from hbllm.hcir.stores.ontology_store import LexicalOntologyStore
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import TrustTier
from hbllm.hcir.workspace_tiers import TieredWorkspace


def _build_grounded(text: str, tenant_id: str = "default") -> GroundedSemanticFrame:
    parser = EnglishParser()
    frame = parser.parse(text)
    assert not frame.is_error, f"Expected valid parse for {text!r}, got {frame.error_detail}"
    return GroundedSemanticFrame(frame=frame, grounding_success=True)


def _make_tiered(
    tmp_path: Path | None = None, *, persistent_sqlite: bool = False
) -> TieredWorkspace:
    if persistent_sqlite and tmp_path is not None:
        p_store = SQLiteEventStore(str(tmp_path / "persistent.db"))
        return TieredWorkspace(persistent_store=p_store)
    return TieredWorkspace()


def test_final01_concurrent_unrelated_add_preserved_on_compensation() -> None:
    """Test 1: Rolling back tx A MUST preserve concurrent unrelated writes from tx B."""
    tw = _make_tiered()
    gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)

    orig_w_commit = tw.working_state.commit_operations

    def _inject_concurrent_b_and_fail_working(
        ops: list[TransactionOperation], **kwargs: Any
    ) -> Any:
        b_node = ConceptNode(
            id="t4_concept_unrelated_concurrent_b",
            label="unrelated concurrent b",
            domain="concurrent_test",
        )
        tx_b = tw.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=b_node.id,
                    node_data=b_node.model_dump(),
                )
            ],
            author="concurrent_writer_b",
            grant=tw.system_grant,
        )
        assert tx_b.is_committed
        raise HCIRPersistenceError("tx_w_fail", "injected working tier failure")

    tw.working_state.commit_operations = _inject_concurrent_b_and_fail_working  # type: ignore[method-assign]
    try:
        with pytest.raises(HCIRPersistenceError):
            gw.process_assertion(_build_grounded("Cobalt is a metal."))
    finally:
        tw.working_state.commit_operations = orig_w_commit  # type: ignore[method-assign]

    # Tx A's persistent items were compensated, while tx B's concurrent unrelated node survives.
    assert tw.persistent.graph.get_node("t4_concept_cobalt") is None
    assert tw.persistent.graph.get_node("t4_belief_cobalt_is_a_metal") is None
    assert tw.persistent.graph.get_node("t4_concept_unrelated_concurrent_b") is not None
    assert not gw.pending_repairs


def test_final01_concurrent_modification_conflict_transitions_repair_required() -> None:
    """Test 2: Concurrent modification to A's item triggers CAS conflict -> REPAIR_REQUIRED & preserves B."""
    tw = _make_tiered()
    gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)

    orig_w_commit = tw.working_state.commit_operations

    def _mutate_cobalt_concurrently_and_fail(ops: list[TransactionOperation], **kwargs: Any) -> Any:
        existing = tw.persistent.graph.get_node("t4_concept_cobalt")
        assert existing is not None
        updated = existing.model_copy(
            update={"definition": "Concurrently updated definition by writer B"}
        )
        tx_b = tw.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=updated.id,
                    node_data=updated.model_dump(),
                )
            ],
            author="concurrent_writer_b",
            grant=tw.system_grant,
        )
        assert tx_b.is_committed
        raise HCIRPersistenceError("tx_w_fail", "working tier rejected")

    tw.working_state.commit_operations = _mutate_cobalt_concurrently_and_fail  # type: ignore[method-assign]
    try:
        with pytest.raises(HCIRPersistenceError) as exc_info:
            gw.process_assertion(_build_grounded("Cobalt is a metal."))
    finally:
        tw.working_state.commit_operations = orig_w_commit  # type: ignore[method-assign]

    assert "REPAIR_REQUIRED" in str(exc_info.value)
    # B's concurrent update on t4_concept_cobalt MUST NOT be deleted or clobbered.
    survived = tw.persistent.graph.get_node("t4_concept_cobalt")
    assert survived is not None
    assert getattr(survived, "definition", "") == "Concurrently updated definition by writer B"
    # Non-conflicting items from tx A were still cleaned up.
    assert tw.persistent.graph.get_node("t4_belief_cobalt_is_a_metal") is None
    assert any(r.item_id == "t4_concept_cobalt" for r in gw.pending_repairs)


def test_final01_crash_and_restart_recovery(tmp_path: Path) -> None:
    """Test 3: Crash after PERSISTENT_COMMITTED recovers cleanly when fresh runtime restarts."""
    tw1 = _make_tiered(tmp_path, persistent_sqlite=True)
    gw1 = HCIRGateway(tw1.working_state.graph, workspace=tw1.working_state, tiered_workspace=tw1)

    saga = gw1.tx_coordinator.begin_saga(
        tw1.persistent, tenant_id="default", idempotency_key="crash-saga-1"
    )
    node = ConceptNode(id="t4_concept_zircon", label="zircon", domain="crash_test")
    ops = [
        TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=node.id,
            node_data=node.model_dump(),
        )
    ]
    prep = gw1.tx_coordinator.capture_before_images(tw1.persistent, ops)
    tx_p = tw1.persistent.commit_operations(
        ops, author="hcir_language_gateway", grant=tw1.system_grant
    )
    assert tx_p.is_committed
    gw1.tx_coordinator.record_committed_batch(tw1.persistent, saga, prep, tx_p)
    assert saga.state == SagaState.PERSISTENT_COMMITTED
    # Simulate abrupt crash before working commit & COMMITTED ledger event; reboot against same SQLite store
    tw1.persistent.event_store.close()  # type: ignore[union-attr]

    p_store2 = SQLiteEventStore(str(tmp_path / "persistent.db"))
    tw2 = TieredWorkspace(persistent_store=p_store2)
    assert tw2.persistent.graph.get_node("t4_concept_zircon") is not None
    gw2 = HCIRGateway(tw2.working_state.graph, workspace=tw2.working_state, tiered_workspace=tw2)
    try:
        assert tw2.persistent.graph.get_node("t4_concept_zircon") is None
        assert any(
            s.state == SagaState.COMPENSATED for s in gw2.tx_coordinator.sagas_for_tenant("default")
        )
    finally:
        p_store2.close()


def test_final01_partial_multibatch_commit_failure_rolls_back_nodes_and_edges() -> None:
    """Test 4: If edge batch fails after node batch commits, prior node batch rolls back cleanly."""
    tw = _make_tiered()
    gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)

    orig_p_commit = tw.persistent.commit_operations
    call_idx = {"n": 0}

    def _fail_second_persistent_batch(ops: list[TransactionOperation], **kwargs: Any) -> Any:
        call_idx["n"] += 1
        if call_idx["n"] == 2:
            raise HCIRPersistenceError("tx_edge_fail", "injected edge batch failure")
        return orig_p_commit(ops, **kwargs)

    tw.persistent.commit_operations = _fail_second_persistent_batch  # type: ignore[method-assign]
    with pytest.raises(HCIRPersistenceError):
        try:
            gw.process_assertion(_build_grounded("Lithium is a metal."))
        finally:
            tw.persistent.commit_operations = orig_p_commit  # type: ignore[method-assign]

    assert tw.persistent.graph.get_node("t4_concept_lithium") is None
    assert tw.persistent.graph.get_node("t4_belief_lithium_is_a_metal") is None
    assert not gw.pending_repairs


def test_final01_dependent_ontology_store_and_edge_restore_compensation(tmp_path: Path) -> None:
    """Test 5: Retracted pre-existing edges + newly added nodes + ontology_store rows all compensate."""
    tw = _make_tiered()
    onto = LexicalOntologyStore(tmp_path / "onto.db")
    gw = HCIRGateway(
        tw.working_state.graph,
        workspace=tw.working_state,
        ontology_store=onto,
        tiered_workspace=tw,
    )
    # Seed a prior edge that a positive update would retract first
    prior_edge = HCIREdge(
        id="t4_contradicts_t4_concept_argon__t4_concept_gas",
        edge_type=HCIREdgeType.CONTRADICTS,
        sources=["t4_concept_argon"],
        targets=["t4_concept_gas"],
        properties={"relation": "not_is_a", "speaker": "human"},
    )
    src_n = ConceptNode(id="t4_concept_argon", label="argon", domain="seed")
    dst_n = ConceptNode(id="t4_concept_gas", label="gas", domain="seed")
    tx_seed = tw.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=src_n.id, node_data=src_n.model_dump()
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=dst_n.id, node_data=dst_n.model_dump()
            ),
            TransactionOperation(
                op=TransactionOp.UPSERT_EDGE,
                edge_id=prior_edge.id,
                edge_data=prior_edge.model_dump(),
            ),
        ],
        author="seed",
        grant=tw.system_grant,
    )
    assert tx_seed.is_committed

    orig_w_commit = tw.working_state.commit_operations

    def _fail_working(ops: list[TransactionOperation], **kwargs: Any) -> Any:
        # Both persistent retraction + ontology upsert have run by this point
        assert onto.lookup("argon", language="en")
        raise HCIRPersistenceError("tx_w", "working tier boom")

    tw.working_state.commit_operations = _fail_working  # type: ignore[method-assign]
    try:
        with pytest.raises(HCIRPersistenceError):
            gw.process_assertion(_build_grounded("Argon is a gas."))
    finally:
        tw.working_state.commit_operations = orig_w_commit  # type: ignore[method-assign]

    # Pre-existing contradiction edge was restored; new ontology row & belief were compensated out!
    assert (
        tw.persistent.graph.get_edge("t4_contradicts_t4_concept_argon__t4_concept_gas") is not None
    )
    assert tw.persistent.graph.get_node("t4_belief_argon_is_a_gas") is None
    assert onto.lookup("argon", language="en") == []
    onto.close()


def test_final01_compensation_failure_surfaced_as_repair_required() -> None:
    """Test 6: If compensation itself fails, error surfaces REPAIR_REQUIRED instead of swallowing."""
    tw = _make_tiered()
    gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)

    orig_w_commit = tw.working_state.commit_operations
    orig_p_commit = tw.persistent.commit_operations

    def _fail_working(ops: list[TransactionOperation], **kwargs: Any) -> Any:
        raise HCIRPersistenceError("tx_w", "working fail")

    def _fail_compensation(ops: list[TransactionOperation], **kwargs: Any) -> Any:
        if "compensate" in str(kwargs.get("author", "")):
            raise HCIRPersistenceError(
                "tx_comp_fail", "persistent store unreachable during compensate"
            )
        return orig_p_commit(ops, **kwargs)

    tw.working_state.commit_operations = _fail_working  # type: ignore[method-assign]
    tw.persistent.commit_operations = _fail_compensation  # type: ignore[method-assign]
    try:
        with pytest.raises(HCIRPersistenceError) as exc_info:
            gw.process_assertion(_build_grounded("Neon is a gas."))
    finally:
        tw.working_state.commit_operations = orig_w_commit  # type: ignore[method-assign]
        tw.persistent.commit_operations = orig_p_commit  # type: ignore[method-assign]

    assert "REPAIR_REQUIRED" in str(exc_info.value)
    assert gw.pending_repairs
    assert gw.pending_repairs[0].reason.startswith("compensation_commit_failed:")


def test_final01_idempotent_retry_prevents_duplicate_mutations() -> None:
    """Test 7: Repeating a request with the same idempotency_key returns existing EvidenceNode."""
    tw = _make_tiered()
    gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)
    grounded = _build_grounded("Copper is a conductor.")

    ev1 = gw.process_assertion(grounded, idempotency_key="idem-copper-01")
    node_count_after_first = len(tw.working_state.graph.nodes)
    p_count_after_first = len(tw.persistent.graph.nodes)

    ev2 = gw.process_assertion(grounded, idempotency_key="idem-copper-01")
    assert ev2.id == ev1.id
    assert len(tw.working_state.graph.nodes) == node_count_after_first
    assert len(tw.persistent.graph.nodes) == p_count_after_first


def test_final01_strict_signed_compensation_and_cross_tenant_rejection() -> None:
    """Test 8: Strict principal/envelope enforcement allows authorized compensation & blocks spoofing."""
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="final01_strict",
            tenant_id="tenant_a",
            memory_dir=None,
            enable_grounding=False,
            load_core_priors=False,
            require_commit_envelope=True,
        )
    )
    tw = sys_obj.tiered_workspace
    assert tw is not None
    w_ws = tw.working_state
    p_ws = tw.persistent
    reg = w_ws.transaction_manager._authority_registry
    assert reg is not None
    gw = HCIRGateway(w_ws.graph, workspace=w_ws, tiered_workspace=tw)

    @dataclass(frozen=True)
    class _TenantPrincipal(PrincipalContext):
        tenant_id: str = "tenant_a"

    alice = _TenantPrincipal(
        principal_id="alice_strict",
        role_tag="member",
        trust_tier=TrustTier.MEMBER,
        auth_method="token",
        auth_confidence=1.0,
        tenant_id="tenant_a",
    )
    ctx_ok = TurnContext(
        tenant_id="tenant_a",
        speaker_id="alice",
        principal=alice,
        authority_registry=reg,
        idempotency_key="strict-saga-1",
    )
    # Cross-tenant mismatch rejected cleanly
    ctx_cross = TurnContext(
        tenant_id="tenant_b",
        speaker_id="alice",
        principal=alice,
        authority_registry=reg,
    )
    with pytest.raises((PermissionError, HCIRPersistenceError)):
        gw.process_assertion(_build_grounded("Titanium is a metal."), turn_context=ctx_cross)

    # Authorized strict write whose working-tier commit rejects MUST compensate persistent tier via signed envelope
    orig_w_tm_commit = w_ws.transaction_manager.commit

    def _reject_working_strict(tx: Any, *args: Any, **kwargs: Any) -> Any:
        raise HCIRPersistenceError(tx.id, "injected strict working denial")

    w_ws.transaction_manager.commit = _reject_working_strict  # type: ignore[method-assign]
    try:
        with pytest.raises(HCIRPersistenceError):
            gw.process_assertion(_build_grounded("Titanium is a metal."), turn_context=ctx_ok)
    finally:
        w_ws.transaction_manager.commit = orig_w_tm_commit  # type: ignore[method-assign]
        sys_obj.close()

    assert p_ws.graph.get_node("t4_concept_titanium") is None
    assert not gw.pending_repairs
