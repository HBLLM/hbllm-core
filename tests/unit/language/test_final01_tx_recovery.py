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


def test_fr01_subprocess_crash_after_sqlite_commit_before_post_batch_record_recovers(
    tmp_path: Path,
) -> None:
    """Real subprocess os._exit immediately after persistent SQLite batch commit must undo via atomic WAL."""
    import subprocess
    import sys

    db_path = tmp_path / "persistent_wal.db"
    # Pre-seed an unrelated node cleanly in parent
    tw0 = TieredWorkspace(persistent_store=SQLiteEventStore(str(db_path)))
    seed_n = ConceptNode(id="t4_concept_unrelated_seed", label="unrelated seed", domain="seed")
    tw0.persistent.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=seed_n.id, node_data=seed_n.model_dump()
            )
        ],
        author="seed",
        grant=tw0.system_grant,
    )
    tw0.persistent.event_store.close()  # type: ignore[union-attr]

    # Child subprocess: begins saga, runs commit_propositions which commits SQLite batch_cm + WAL atomically,
    # then dies via os._exit(1) inside record_committed_batch BEFORE emitting PERSISTENT_COMMITTED.
    child_code = f"""
import os
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.semantic_frame import GroundedSemanticFrame
from hbllm.hcir.language.core.turn_context import TurnContext
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.hcir.workspace_tiers import TieredWorkspace

tw = TieredWorkspace(persistent_store=SQLiteEventStore({str(db_path)!r}))
gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)
def _crash_before_post_record(*args, **kwargs):
    os._exit(1)
gw.tx_coordinator.record_committed_batch = _crash_before_post_record
frame = EnglishParser().parse("Cobalt is a metal.")
ctx = TurnContext(tenant_id="default", speaker_id="alice", idempotency_key="crash-wal-1")
gw.process_assertion(GroundedSemanticFrame(frame=frame, grounding_success=True), turn_context=ctx)
"""
    proc = subprocess.run([sys.executable, "-c", child_code], check=False)
    assert proc.returncode != 0

    # Fresh parent restart reads persistent_wal.db: must detect WAL PREPARED_BATCH and undo Cobalt while preserving seed!
    tw_rec = TieredWorkspace(persistent_store=SQLiteEventStore(str(db_path)))
    try:
        from hbllm.hcir.language.core.tx_journal import CrossTierSagaCoordinator

        assert tw_rec.persistent.graph.get_node("t4_concept_cobalt") is not None
        coord_rec = CrossTierSagaCoordinator()
        summary = coord_rec.reconcile_incomplete_sagas(
            tw_rec.persistent,
            working_ws=tw_rec.working_state,
            grant=tw_rec.system_grant,
        )
        assert summary["compensated"] == 1
        assert summary["repair_required"] == 0
        assert tw_rec.persistent.graph.get_node("t4_concept_cobalt") is None
        assert tw_rec.persistent.graph.get_node("t4_concept_unrelated_seed") is not None
    finally:
        tw_rec.persistent.event_store.close()  # type: ignore[union-attr]


def test_fr01_subprocess_crash_after_working_commit_before_terminal_event_completes(
    tmp_path: Path,
) -> None:
    """Crash after durable working commit before terminal mark_committed must recognize committed EvidenceNode."""
    import subprocess
    import sys

    p_db = tmp_path / "p_done.db"
    w_db = tmp_path / "w_done.db"
    child_code = f"""
import os
from hbllm.hcir.language.core.gateway import HCIRGateway
from hbllm.hcir.language.core.semantic_frame import GroundedSemanticFrame
from hbllm.hcir.language.core.turn_context import TurnContext
from hbllm.hcir.language.english.parser import EnglishParser
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.hcir.tier_types import WorkspaceTier
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.workspace_tiers import TieredWorkspace

tw = TieredWorkspace(persistent_store=SQLiteEventStore({str(p_db)!r}))
w_ws = HCIRWorkspaceState(tier=WorkspaceTier.WORKING, event_store=SQLiteEventStore({str(w_db)!r}))
gw = HCIRGateway(w_ws.graph, workspace=w_ws, tiered_workspace=tw)
def _crash_before_mark_committed(*args, **kwargs):
    os._exit(1)
gw.tx_coordinator.mark_committed = _crash_before_mark_committed
frame = EnglishParser().parse("Nickel is a metal.")
ctx = TurnContext(tenant_id="default", speaker_id="alice", idempotency_key="crash-term-1")
gw.process_assertion(GroundedSemanticFrame(frame=frame, grounding_success=True), turn_context=ctx)
"""
    proc = subprocess.run([sys.executable, "-c", child_code], check=False)
    assert proc.returncode != 0

    from hbllm.hcir.language.core.tx_journal import CrossTierSagaCoordinator
    from hbllm.hcir.tier_types import WorkspaceTier
    from hbllm.hcir.workspace import HCIRWorkspaceState

    tw_rec = TieredWorkspace(persistent_store=SQLiteEventStore(str(p_db)))
    w_rec = HCIRWorkspaceState(tier=WorkspaceTier.WORKING, event_store=SQLiteEventStore(str(w_db)))
    try:
        coord_rec = CrossTierSagaCoordinator()
        summary = coord_rec.reconcile_incomplete_sagas(
            tw_rec.persistent,
            working_ws=w_rec,
            grant=tw_rec.system_grant,
        )
        assert summary["committed"] == 1
        assert summary["compensated"] == 0
        assert tw_rec.persistent.graph.get_node("t4_concept_nickel") is not None
        gw_rec = HCIRGateway(w_rec.graph, workspace=w_rec, tiered_workspace=tw_rec)
        retry_ev = gw_rec.process_assertion(
            _build_grounded("Nickel is a metal."),
            turn_context=TurnContext(
                tenant_id="default", speaker_id="alice", idempotency_key="crash-term-1"
            ),
        )
        assert retry_ev.properties.get("tx_saga_id")
    finally:
        tw_rec.persistent.event_store.close()  # type: ignore[union-attr]
        w_rec.event_store.close()  # type: ignore[union-attr]


def test_fr01_ledger_unavailable_idempotency_conflict_and_concurrent_writer_b(
    tmp_path: Path,
) -> None:
    """Prove durable ledger errors fail closed, conflicting idempotency digests reject, and concurrent writer B is caught."""
    tw = _make_tiered(tmp_path, persistent_sqlite=True)
    try:
        gw = HCIRGateway(tw.working_state.graph, workspace=tw.working_state, tiered_workspace=tw)

        # 1. Durable ledger write failure must NOT succeed silently
        orig_rec = tw.persistent.snapshot_manager.record_kernel_event

        def _broken_ledger(*args: Any, **kwargs: Any) -> Any:
            raise OSError("disk full on saga ledger")

        tw.persistent.snapshot_manager.record_kernel_event = _broken_ledger  # type: ignore[method-assign]
        try:
            with pytest.raises(HCIRPersistenceError, match="ledger write failed"):
                gw.process_assertion(
                    _build_grounded("Zinc is a metal."),
                    turn_context=TurnContext(
                        tenant_id="default", speaker_id="alice", idempotency_key="k-ledger-fail"
                    ),
                )
        finally:
            tw.persistent.snapshot_manager.record_kernel_event = orig_rec  # type: ignore[method-assign]

        # 2. Idempotency key reused with DIFFERENT payload digest must raise conflict
        ev1 = gw.process_assertion(
            _build_grounded("Zinc is a metal."),
            turn_context=TurnContext(
                tenant_id="default", speaker_id="alice", idempotency_key="k-idem-payload"
            ),
        )
        assert ev1 is not None
        with pytest.raises(HCIRPersistenceError, match="conflicting payload digest"):
            gw.process_assertion(
                _build_grounded("Zinc is a gas."),
                turn_context=TurnContext(
                    tenant_id="default", speaker_id="alice", idempotency_key="k-idem-payload"
                ),
            )

        # 3. Same-item concurrent writer B caught by expected_before_digests inside batch lock BEFORE mutating
        b_node = ConceptNode(id="t4_concept_race_item", label="original", domain="seed")
        tw.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=b_node.id, node_data=b_node.model_dump()
                )
            ],
            author="writer_a",
            grant=tw.system_grant,
        )
        from hbllm.hcir.language.core.tx_journal import _serialize_model, canonical_item_digest

        stale_digest = canonical_item_digest(_serialize_model(b_node))
        # Writer B mutates node before Writer A enters persistent commit
        b_mut = b_node.model_copy(update={"label": "writer_b_won"})
        tw.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=b_mut.id, node_data=b_mut.model_dump()
                )
            ],
            author="writer_b",
            grant=tw.system_grant,
        )
        saga_race = gw.tx_coordinator.begin_saga(
            tw.persistent, tenant_id="default", idempotency_key="k-race-lock"
        )
        with pytest.raises(HCIRPersistenceError, match="concurrent_modification_before_commit"):
            gw._persistent_commit(
                tw.persistent,
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=b_node.id,
                        node_data=b_node.model_copy(
                            update={"label": "writer_a_stale"}
                        ).model_dump(),
                    )
                ],
                grant=tw.system_grant,
                saga=saga_race,
                expected_before_digests={("node", b_node.id): stale_digest},
            )
        cur = tw.persistent.graph.get_node("t4_concept_race_item")
        assert cur is not None and cur.label == "writer_b_won"
    finally:
        tw.persistent.event_store.close()  # type: ignore[union-attr]


def test_fr01_edge_only_op_inverse_crash_and_same_source_ontology_cas(tmp_path: Path) -> None:
    """Prove edge-only ops (edge without edge_id), post-inverse crash recovery, and full-row ontology CAS."""
    tw = _make_tiered(tmp_path, persistent_sqlite=True)
    onto = LexicalOntologyStore(tmp_path / "onto_cas.db")
    try:
        gw = HCIRGateway(
            tw.working_state.graph,
            workspace=tw.working_state,
            tiered_workspace=tw,
            ontology_store=onto,
        )
        # 1. Edge-only TransactionOperation(edge=HCIREdge(...), edge_id=None) is captured & compensated
        n1 = ConceptNode(id="t4_concept_e1", label="e1", domain="test")
        n2 = ConceptNode(id="t4_concept_e2", label="e2", domain="test")
        tw.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=n1.id, node_data=n1.model_dump()
                ),
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=n2.id, node_data=n2.model_dump()
                ),
            ],
            author="seed",
            grant=tw.system_grant,
        )
        edge_only = HCIREdge(
            id="t4_edge_only_case",
            edge_type=HCIREdgeType.CAUSES,
            sources=[n1.id],
            targets=[n2.id],
        )
        saga_e = gw.tx_coordinator.begin_saga(
            tw.persistent, tenant_id="default", idempotency_key="edge-only-1"
        )
        gw._persistent_commit(
            tw.persistent,
            [TransactionOperation(op=TransactionOp.UPSERT_EDGE, edge=edge_only)],
            grant=tw.system_grant,
            saga=saga_e,
        )
        assert tw.persistent.graph.get_edge("t4_edge_only_case") is not None
        ok_comp, _ = gw.tx_coordinator.compensate_saga(tw.persistent, saga_e, grant=tw.system_grant)
        assert ok_comp
        assert tw.persistent.graph.get_edge("t4_edge_only_case") is None

        # 2. Simulate post-INVERSE_COMMITTED crash followed by unrelated third writer update
        # (compensation in COMPENSATING state must NOT clobber later writes when original entry already absent)
        saga_inv = gw.tx_coordinator.begin_saga(
            tw.persistent, tenant_id="default", idempotency_key="inv-crash-1"
        )
        third_node = ConceptNode(id="t4_concept_third", label="third_v1", domain="test")
        gw._persistent_commit(
            tw.persistent,
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=third_node.id,
                    node_data=third_node.model_dump(),
                )
            ],
            grant=tw.system_grant,
            saga=saga_inv,
        )
        # Inverse runs atomically, then third writer writes the node cleanly with new label
        ok_c2, _ = gw.tx_coordinator.compensate_saga(tw.persistent, saga_inv, grant=tw.system_grant)
        assert ok_c2
        writer3 = ConceptNode(id="t4_concept_third", label="third_v3_keep", domain="test")
        tw.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=writer3.id,
                    node_data=writer3.model_dump(),
                )
            ],
            author="third_writer",
            grant=tw.system_grant,
        )
        # Force saga back into COMPENSATING and replay reconciliation -> must NOT delete writer3
        saga_inv.state = SagaState.COMPENSATING
        saga_inv.inverse_committed = True
        ok_c3, rep3 = gw.tx_coordinator.compensate_saga(
            tw.persistent, saga_inv, grant=tw.system_grant
        )
        assert not ok_c3 and rep3
        kept = tw.persistent.graph.get_node("t4_concept_third")
        assert kept is not None and kept.label == "third_v3_keep"

        # 3. Same-source concurrent modification in ontology_store caught by full-row CAS
        from types import SimpleNamespace

        rec_a = SimpleNamespace(
            language="en",
            lemma="xenon_cas",
            pos="noun",
            hypernyms=[],
            synonyms=[],
            thematic_roles=[],
            definition="writer A def",
            domain="t4",
            frequency=0,
        )
        snaps: dict[str, Any] = {}
        onto.upsert_many([rec_a], source="hcir_language_gateway", snapshot_out=snaps)
        # Another writer using the EXACT SAME source label modifies the definition
        rec_b = SimpleNamespace(
            language="en",
            lemma="xenon_cas",
            pos="noun",
            hypernyms=[],
            synonyms=[],
            thematic_roles=[],
            definition="writer B same-source override",
            domain="t4",
            frequency=0,
        )
        onto.upsert_many([rec_b], source="hcir_language_gateway", preserve_existing=False)
        reverted, o_conflicts = onto.compensate_records(
            snaps, expected_source="hcir_language_gateway"
        )
        assert reverted == 0
        assert any(c["item_kind"] == "ontology_entry" for c in o_conflicts)
        assert (
            onto.lookup("xenon_cas", language="en")[0].definition == "writer B same-source override"
        )
    finally:
        onto.close()
        tw.persistent.event_store.close()  # type: ignore[union-attr]
