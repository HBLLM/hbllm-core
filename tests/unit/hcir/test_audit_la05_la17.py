"""Regression tests for Stage 4a local audit items LA-05 through LA-13."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner


def test_la05_la12_hybrid_span_index_native_section_cleanup_and_compaction(
    tmp_path: Path,
) -> None:
    """LA-05/LA-12: NativeHybridSpanIndex clears stale section_paths on delete/replace and bounds slots."""
    from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex

    try:
        import hbllm_semantic_search  # type: ignore[import-not-found]
    except ImportError:
        hbllm_semantic_search = None

    if hbllm_semantic_search is None or not hasattr(hbllm_semantic_search, "NativeHybridSpanIndex"):
        pytest.skip("hbllm_semantic_search native extension unavailable")

    idx = HybridSpanIndex(use_native=True)
    idx.upsert_span(
        tenant_id="t1",
        span_id="s1",
        doc_id="d1",
        ordinal=0,
        text="alpha beta",
        section_path=("chapter1", "intro"),
    )
    assert idx._backend.get_section_path("t1", "s1") == ["chapter1", "intro"]

    # Replacing with empty section_path clears old section_path
    idx.upsert_span(
        tenant_id="t1",
        span_id="s1",
        doc_id="d1",
        ordinal=0,
        text="alpha gamma",
        section_path=(),
    )
    assert idx._backend.get_section_path("t1", "s1") == []

    # Removing document purges section_path
    idx.upsert_span(
        tenant_id="t1",
        span_id="s2",
        doc_id="d2",
        ordinal=0,
        text="omega",
        section_path=("chapter2",),
    )
    assert idx.remove_document("t1", "d2") == 1
    assert idx._backend.get_section_path("t1", "s2") == []

    # Snapshot round-trip preserves remaining section_path cleanly without phantom removed spans
    snap = tmp_path / "idx.hbhs"
    assert idx.save_native_snapshot(snap) == 1
    reloaded = HybridSpanIndex(use_native=True)
    assert reloaded.load_native_snapshot(snap) == 1
    assert reloaded.span_count("t1") == 1
    assert reloaded._backend.get_section_path("t1", "s2") == []


def test_la06_la07_substrate_profiler_empirical_p95_parity_and_strict_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LA-06/LA-07: Skewed cycle samples fail empirical p95, missing native fails parity & --strict."""
    from hbllm.benchmarks import substrate_profiler as sp
    from hbllm.cli.main import app

    # LA-06: Skewed samples where mean * 1.25 <= 10.0ms while empirical p95 > 10.0ms
    skewed = [1.0] * 18 + [50.0, 50.0]
    assert (sum(skewed) / len(skewed)) * 1.25 < 10.0
    p50_ms, p95_ms, met = sp.summarize_cycle_samples(skewed, budget_ms=10.0)
    assert p50_ms == 1.0
    assert p95_ms > 10.0
    assert met is False

    # LA-07: Canonical partition rejects distinct partitions with equal count & size
    assert (
        sp._verify_connected_components_parity(
            [[(0, 0), (0, 1)], [(1, 0), (1, 1)]],
            [{(0, 0), (1, 0)}, {(0, 1), (1, 1)}],
        )
        is False
    )

    # LA-07: A* parity rejects diagonal teleport & barrier crossing, accepts equivalent optimal path
    barriers = {(0, 1)}
    assert (
        sp._verify_astar_path_parity(
            [(0, 0), (1, 1), (1, 2)],
            [(0, 0), (1, 0), (1, 1), (1, 2)],
            height=3,
            width=3,
            start=(0, 0),
            goal=(1, 2),
            barriers=barriers,
        )
        is False
    )
    assert (
        sp._verify_astar_path_parity(
            [(0, 0), (0, 1), (0, 2), (1, 2)],
            [(0, 0), (1, 0), (1, 1), (1, 2)],
            height=3,
            width=3,
            start=(0, 0),
            goal=(1, 2),
            barriers=barriers,
        )
        is False
    )
    assert (
        sp._verify_astar_path_parity(
            [(0, 0), (0, 1), (1, 1)],
            [(0, 0), (1, 0), (1, 1)],
            height=2,
            width=2,
            start=(0, 0),
            goal=(1, 1),
            barriers=set(),
        )
        is True
    )

    # Absent native backend MUST NOT certify parity or pass --strict CLI
    monkeypatch.setattr(sp, "_rust_graph", None)
    rep = sp.run_substrate_profile(cycles=5, warmup_cycles=1)
    assert rep.all_native_available is False
    assert rep.all_parity_verified is False
    assert rep.budget_met is False
    assert all(r.parity_status == "skipped_no_native" for r in rep.results)
    assert all(r.parity_verified is False for r in rep.results)

    monkeypatch.setattr(
        sp,
        "benchmark_e2e_cognitive_step_32x32",
        lambda **_kw: sp.CognitiveStepProfileReport(
            grid_shape=(32, 32),
            steps=1,
            e2e_p50_ms=1.0,
            e2e_p95_ms=1.0,
            e2e_max_ms=1.0,
            target_p95_budget_ms=45.0,
            budget_met=True,
            stage_summaries=[],
        ),
    )
    runner = CliRunner()
    res = runner.invoke(app, ["bench", "profile", "--steps", "1", "--warmup", "0", "--strict"])
    assert res.exit_code == 1


@pytest.mark.asyncio
async def test_la08_la09_sse_stream_no_duplicate_and_scoped_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LA-08/LA-09: Fast & slow consumers emit once; interruption stays scoped to correlation/broadcast."""
    from hbllm.network.bus import InProcessBus
    from hbllm.network.messages import Message, MessageType
    from hbllm.serving import api as api_mod

    bus = InProcessBus()
    await bus.start()
    orig_brain = api_mod._state.get("brain")
    api_mod._state["brain"] = SimpleNamespace(bus=bus)

    async def _no_hcir(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(api_mod, "_try_pure_hcir_chat", _no_hcir)
    monkeypatch.setattr(api_mod, "_try_pure_hcir_chat_result", _no_hcir)
    monkeypatch.setattr(api_mod, "require_authenticated_tenant", lambda _req: "tenant_a")

    def _make_req(session_id: str) -> Any:
        return SimpleNamespace(
            state=SimpleNamespace(tenant_id="tenant_a", user_id="u1", device_id="d1")
        )

    async def _drain_events(gen: Any) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        async for raw in gen:
            line = raw.decode() if isinstance(raw, bytes) else raw
            if line.startswith("data: "):
                events.append(json.loads(line[6:].strip()))
        return events

    try:
        # Case 1 (LA-08): Slow consumer where fragments are drained only when sensory.output arrives
        corr_ids: list[str] = []

        async def _capture_query(msg: Message) -> None:
            if msg.correlation_id:
                corr_ids.append(msg.correlation_id)

        q_sub = await bus.subscribe("router.query", _capture_query)
        resp_fast = await api_mod.chat_stream(
            _make_req("s1"),
            api_mod.ChatRequest(tenant_id="tenant_a", session_id="s1", text="hi"),
        )
        await asyncio.sleep(0.02)
        cid1 = corr_ids[-1]

        async def _fast_consume() -> list[dict[str, Any]]:
            return await _drain_events(resp_fast.body_iterator)

        consumer_task = asyncio.create_task(_fast_consume())
        await bus.publish(
            "sensory.output.fragment",
            Message(
                type=MessageType.EVENT,
                source_node_id="exp",
                topic="sensory.output.fragment",
                correlation_id=cid1,
                payload={"text": "Hello "},
            ),
        )
        await asyncio.sleep(0.02)
        await bus.publish(
            "sensory.output",
            Message(
                type=MessageType.EVENT,
                source_node_id="exp",
                topic="sensory.output",
                correlation_id=cid1,
                payload={"text": "Hello world"},
            ),
        )
        fast_events = await consumer_task
        tokens_fast = "".join(e["token"] for e in fast_events if not e["done"])
        assert tokens_fast == "Hello "  # Not duplicated with full "Hello world"!

        # Case 2 (LA-08): Final-only output when zero fragments emitted
        resp_final = await api_mod.chat_stream(
            _make_req("s2"),
            api_mod.ChatRequest(tenant_id="tenant_a", session_id="s2", text="hi2"),
        )
        await asyncio.sleep(0.02)
        cid2 = corr_ids[-1]
        await bus.publish(
            "sensory.output",
            Message(
                type=MessageType.EVENT,
                source_node_id="exp",
                topic="sensory.output",
                correlation_id=cid2,
                payload={"text": "Single full answer"},
            ),
        )
        final_events = await _drain_events(resp_final.body_iterator)
        assert "".join(e["token"] for e in final_events if not e["done"]) == "Single full answer"

        # Case 3 (LA-09): Interrupting unrelated correlation_id OR wrong-tenant broadcast does NOT kill stream B
        resp_a = await api_mod.chat_stream(
            _make_req("s_a"),
            api_mod.ChatRequest(tenant_id="tenant_a", session_id="s_a", text="a"),
        )
        resp_b = await api_mod.chat_stream(
            _make_req("s_b"),
            api_mod.ChatRequest(tenant_id="tenant_a", session_id="s_b", text="b"),
        )
        await asyncio.sleep(0.02)
        cid_a, cid_b = corr_ids[-2], corr_ids[-1]

        # Interrupt stream A specifically + cross-tenant broadcast
        await bus.publish(
            "sensory.output.interrupted",
            Message(
                type=MessageType.EVENT,
                source_node_id="barge",
                topic="sensory.output.interrupted",
                correlation_id=cid_a,
            ),
        )
        await bus.publish(
            "sensory.output.interrupted",
            Message(
                type=MessageType.EVENT,
                source_node_id="barge",
                tenant_id="tenant_other",
                topic="sensory.output.interrupted",
                correlation_id=None,
                payload={"broadcast": True},
            ),
        )
        # Complete stream B normally
        await bus.publish(
            "sensory.output",
            Message(
                type=MessageType.EVENT,
                source_node_id="exp",
                topic="sensory.output",
                correlation_id=cid_b,
                payload={"text": "Stream B survived"},
            ),
        )
        ev_a = await _drain_events(resp_a.body_iterator)
        ev_b = await _drain_events(resp_b.body_iterator)
        assert ev_a[-1].get("interrupted") is True
        assert ev_b[-1].get("interrupted") is None
        assert "".join(e["token"] for e in ev_b if not e["done"]) == "Stream B survived"
        await bus.unsubscribe(q_sub)
    finally:
        api_mod._state["brain"] = orig_brain
        await bus.stop()


def test_la10_working_workspace_capacity_policy_preserves_active_work() -> None:
    """LA-10: Full active frame pool rejects by default and supports recoverable archive eviction."""
    from hbllm.hcir.graph import GoalNode
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.workspace_tiers import WorkingFrameCapacityError, WorkingWorkspace

    ww_reject = WorkingWorkspace(max_frames=2, capacity_policy="reject")
    ww_reject.create_frame("g1")
    ww_reject.create_frame("g2")
    with pytest.raises(WorkingFrameCapacityError):
        ww_reject.create_frame("g3")
    assert len(ww_reject.active_frames) == 2

    evicted_log: list[str] = []
    ww_arch = WorkingWorkspace(
        max_frames=2,
        capacity_policy="archive_evict",
        on_evict=lambda f: evicted_log.append(f.frame_id),
    )
    a1 = ww_arch.create_frame("g_a1")
    a1.workspace.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node=GoalNode(id="g_keep", description="keep")
            )
        ],
        author="test",
    )
    a2 = ww_arch.create_frame("g_a2")
    _ = a2
    a3 = ww_arch.create_frame("g_a3")
    assert a1.frame_id in evicted_log
    assert a1.frame_id in ww_arch.archived_frames
    ww_arch.close_frame(a3.frame_id, "done")
    restored = ww_arch.recover_frame(a1.frame_id)
    assert restored is not None
    assert restored.workspace.get_node("g_keep") is not None


def test_la11_blackbox_persistence_reports_rejected_rules_and_propagates_unexpected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """LA-11: Valid/malformed affordance rule restore exposes rejected count and raises on bug."""
    from hbllm.drivers.cognitive_blackbox import CognitiveBlackbox
    from hbllm.drivers.knowledge_graph import KnowledgeGraph
    from hbllm.drivers.spatial_planner import ObjectAffordanceRule

    kg = KnowledgeGraph()
    kg.add_entity_by_id(
        "rule_valid",
        label="valid",
        entity_type="affordance_rule",
        attributes={
            "signature_key": "5_4_0",
            "role": "blocking_obstacle",
            "preferred_action": 2,
            "action_intent": "push",
            "outcomes": ["moved"],
            "confidence": 0.9,
            "times_confirmed": 3,
        },
    )
    kg.add_entity_by_id(
        "rule_bad_unknown_field",
        label="bad1",
        entity_type="affordance_rule",
        attributes={"signature_key": "bad_1", "bogus_field": 123},
    )
    kg.add_entity_by_id(
        "rule_bad_conf",
        label="bad2",
        entity_type="affordance_rule",
        attributes={"signature_key": "bad_2", "confidence": float("nan")},
    )
    kg_path = tmp_path / "src1_knowledge_graph.json"
    kg.save_to_disk(kg_path)

    bb = CognitiveBlackbox()
    assert bb.load_knowledge(tmp_path, source_id="src1") is True
    assert "5_4_0" in bb.get_state("src1").learned_affordance_rules
    report = bb.last_load_report
    assert report["loaded_rules"] == 1
    assert report["rejected_rules"] == 2
    assert report["partial"] is True

    # Unexpected runtime failure must NOT be swallowed
    def _boom(_data: dict[str, Any]) -> Any:
        raise RuntimeError("unexpected serializer failure")

    monkeypatch.setattr(ObjectAffordanceRule, "from_dict", staticmethod(_boom))
    with pytest.raises(RuntimeError, match="unexpected serializer failure"):
        bb.load_knowledge(tmp_path, source_id="src1")


@pytest.mark.asyncio
async def test_la13_profile_pipeline_tracks_completeness_and_excludes_partial_gates() -> None:
    """LA-13: Dropped/timed-out pipeline deliveries are reported and excluded from gate metrics."""
    from hbllm.benchmarks.profiler import profile_pipeline
    from hbllm.network.bus import InProcessBus

    class _DroppingBus(InProcessBus):
        def __init__(self, drop_after: int) -> None:
            super().__init__()
            self._drop_after = drop_after
            self._seen = 0

        async def publish(self, topic: str, message: Any) -> None:
            self._seen += 1
            if self._seen <= self._drop_after:
                await super().publish(topic, message)

    bus = _DroppingBus(drop_after=3)
    await bus.start()
    try:
        rep_partial = await profile_pipeline(message_count=5, timeout_seconds=0.05, bus=bus)
        by_metric = {r.metric: r for r in rep_partial.results}
        comp = by_metric["pipeline_completeness"]
        assert comp.value == 60.0
        assert comp.metadata["sent"] == 5
        assert comp.metadata["received"] == 3
        assert comp.metadata["dropped"] == 2
        assert comp.metadata["timed_out"] is True
        assert comp.metadata["complete"] is False
        assert comp.metadata["eligible_for_gate"] is False
        assert "pipeline_p50" not in by_metric
        assert "pipeline_p99" not in by_metric

        bus_ok = InProcessBus()
        await bus_ok.start()
        try:
            rep_ok = await profile_pipeline(message_count=5, timeout_seconds=1.0, bus=bus_ok)
            by_metric_ok = {r.metric: r for r in rep_ok.results}
            assert by_metric_ok["pipeline_completeness"].value == 100.0
            assert by_metric_ok["pipeline_completeness"].metadata["eligible_for_gate"] is True
            assert by_metric_ok["pipeline_p50"].metadata["eligible_for_gate"] is True
        finally:
            await bus_ok.stop()
    finally:
        await bus.stop()
