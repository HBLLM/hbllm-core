"""Targeted regression tests for NCIO Batch A (runtime, Rust parity, safety, and optimizer)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.capabilities.web_capabilities import WebCapabilityExecutor
from hbllm.hcir.grounding.contracts.references import EntityCandidateRef, TrackletRef
from hbllm.hcir.grounding.tracking.tracker import CandidateEntityState, ThreeTierEntityTracker
from hbllm.hcir.language.reading_curriculum import ExtractedProposition
from hbllm.hcir.native_adapter import NativeGraphAdapter
from hbllm.hcir.optimizer import (
    CostPruningPass,
    DeadInstructionEliminationPass,
    QueryMergingPass,
)
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.world.prediction_promotion import PromotedSkillReceipt


def test_tracker_prune_inactive_handles_set_tracklets_and_keeps_newest() -> None:
    tracker = ThreeTierEntityTracker(spatial_distance_threshold=5.0)
    cand_ref = EntityCandidateRef(id="ecand_1")
    for idx in range(6):
        t_ref = TrackletRef(id=f"trk_{idx}", channel_id="cam_0")
        tracker.update_tracklet(
            t_ref,
            channel_id="cam_0",
            timestamp=float(100 + idx),
            spatial_coords=(0.0, 0.0),
        )
    # Attach all 6 tracklets to one active candidate.
    cand_state = CandidateEntityState(
        candidate_ref=cand_ref,
        associated_tracklet_ids={f"trk_{idx}" for idx in range(6)},
        is_active=True,
    )
    tracker._candidates[cand_ref.id] = cand_state
    for idx in range(6):
        tracker._tracklet_to_candidate[f"trk_{idx}"] = cand_ref.id

    removed = tracker.prune_inactive(max_tracklets=2, max_tracklets_per_candidate=2)
    assert removed >= 4
    kept = tracker._candidates[cand_ref.id].associated_tracklet_ids
    assert isinstance(kept, set)
    assert kept == {"trk_4", "trk_5"}
    assert "trk_0" not in tracker._tracklets


def test_web_capability_rejected_commit_skips_ontology_store() -> None:
    ontology_store = MagicMock()
    ws = MagicMock()
    ws.graph.edges = {}
    ws.commit_operations.return_value = SimpleNamespace(is_committed=False, status="rejected")
    executor = WebCapabilityExecutor(
        default_capability="web.fetch", tiered_workspace=ws, ontology_store=ontology_store
    )
    prop = ExtractedProposition(
        subject="prism",
        relation="is_a",
        obj="device",
        sentence="A prism is a device.",
        source_file="test.md",
    )
    ingested = executor._ingest_propositions([prop])
    assert ingested == 0
    ontology_store.upsert_many.assert_not_called()


def test_canonical_hash_v3_directed_endpoints_and_edge_properties_parity() -> None:
    def _build(
        adapter_cls: type[NativeGraphAdapter],
        sources: list[str],
        props: dict[str, str],
        *,
        force_py: bool,
    ) -> NativeGraphAdapter:
        ad = adapter_cls()
        if force_py:
            ad._native = None
        for nid in ("a", "b", "c"):
            ad.add_node(nid, "entity", "active", {"k": "v"})
        ad.add_edge("e1", "causes", sources, ["c"], weight=1.0, properties=props)
        return ad

    n1 = _build(NativeGraphAdapter, ["a", "b"], {"mode": "and"}, force_py=False)
    p1 = _build(NativeGraphAdapter, ["a", "b"], {"mode": "and"}, force_py=True)
    assert n1.canonical_hash() == p1.canonical_hash()

    n_rev = _build(NativeGraphAdapter, ["b", "a"], {"mode": "and"}, force_py=False)
    p_rev = _build(NativeGraphAdapter, ["b", "a"], {"mode": "and"}, force_py=True)
    assert n_rev.canonical_hash() == p_rev.canonical_hash()
    assert n1.canonical_hash() != n_rev.canonical_hash()

    n_prop = _build(NativeGraphAdapter, ["a", "b"], {"mode": "or"}, force_py=False)
    p_prop = _build(NativeGraphAdapter, ["a", "b"], {"mode": "or"}, force_py=True)
    assert n_prop.canonical_hash() == p_prop.canonical_hash()
    assert n1.canonical_hash() != n_prop.canonical_hash()


def test_optimizer_relocates_branch_pc_and_preserves_branch_target_labels() -> None:
    stream = InstructionStream(
        author="test",
        description="branch relocation",
        instructions=[
            Instruction(opcode=Opcode.ASSERT, params={}),  # idx 0 -> dropped
            Instruction(opcode=Opcode.QUERY, params={"pattern": {"a": 1}}),  # idx 1 -> 0
            Instruction(opcode=Opcode.QUERY, params={"pattern": {"a": 1}}),  # idx 2 -> dropped
            Instruction(
                opcode=Opcode.BRANCH,
                params={"condition": "always", "target_pc": 4},
            ),  # idx 3 -> 1
            Instruction(opcode=Opcode.RETURN, params={"yield": []}),  # idx 4 -> 2
        ],
    )
    after_dead = DeadInstructionEliminationPass().run(stream)
    assert after_dead.instructions[2].params["target_pc"] == 3
    after_merge = QueryMergingPass().run(after_dead)
    assert after_merge.instructions[1].params["target_pc"] == 2

    labeled_stream = InstructionStream(
        author="test",
        description="keep label",
        instructions=[
            Instruction(
                opcode=Opcode.BRANCH,
                params={"condition": "always", "target_label": "done"},
                cost_estimate=5,
            ),
            Instruction(opcode=Opcode.QUERY, params={"pattern": {}}, cost_estimate=10),
            Instruction(
                opcode=Opcode.RETURN,
                label="done",
                params={"yield": []},
                cost_estimate=10,
            ),
        ],
    )
    pruned = CostPruningPass(max_cost_budget=6).run(labeled_stream)
    assert any(ins.label == "done" for ins in pruned.instructions)


def test_promoted_skill_receipt_includes_executable_bytecode_stream() -> None:
    receipt = PromotedSkillReceipt(
        promotion_id="prom_1",
        prediction_id="pred_1",
        action_intent="open_door",
        confirmed_outcome="door_open",
        confidence=0.82,
        evidence_ids=("ev_1",),
        scope_key="tenant_a:world_1",
    )
    ops = receipt.to_transaction_operations()
    assert len(ops) == 1
    node_data = ops[0].node_data
    assert isinstance(node_data, dict)
    raw_stream = node_data.get("bytecode_stream")
    assert isinstance(raw_stream, dict)
    stream = InstructionStream.model_validate(raw_stream)
    assert [ins.opcode for ins in stream.instructions] == [
        Opcode.UNIFY,
        Opcode.BRANCH,
        Opcode.EXECUTE,
        Opcode.RETURN,
        Opcode.RETURN,
    ]


def test_hybrid_span_index_disk_dense_scan_topk(tmp_path: Path) -> None:
    db_path = tmp_path / "hybrid.sqlite"
    idx = HybridSpanIndex(use_native=False, disk_index_path=db_path)
    try:
        idx._backend.upsert_span(
            "t1", "d1:0", "d1", 0, "alpha", symbols=(), dense_vec=(1.0, 0.0, 0.0)
        )
        idx._backend.upsert_span(
            "t1", "d1:1", "d1", 1, "beta", symbols=(), dense_vec=(0.0, 1.0, 0.0)
        )
        idx._backend.upsert_span(
            "t1", "d1:2", "d1", 2, "gamma", symbols=(), dense_vec=(0.95, 0.05, 0.0)
        )
        hits = idx._backend._query_disk("t1", "", 2, (1.0, 0.0, 0.0), None)
        assert [h[0] for h in hits] == ["d1:0", "d1:2"]
        assert hits[0][1] == "d1"
        assert hits[0][2] == 0
    finally:
        idx._backend.close()
