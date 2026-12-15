"""Tests for Phase 2: Tiered Workspace, Task Frames, and Bus Bridge."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import pytest

from hbllm.hcir.adapters.hcir_bus_bridge import HCIRBusBridge
from hbllm.hcir.cognitive_event_log import CognitiveEventLog
from hbllm.hcir.cognitive_journal import CognitiveJournal
from hbllm.hcir.graph import GoalNode, HCIREdge, HCIRNodeType, ObservationNode
from hbllm.hcir.nodes import HCIREdgeType
from hbllm.hcir.query import GraphQuery
from hbllm.hcir.semantic_normalizer import SemanticNormalizer
from hbllm.hcir.stores import InMemoryEventStore
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionOp,
    TransactionOperation,
    TransactionStatus,
)
from hbllm.hcir.workspace_tiers import (
    TaskFrame,
    TieredWorkspace,
    WorkingWorkspace,
    WorkspaceTier,
)


def _seed_node(ws: Any, node: Any) -> None:
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node=node)], author="test"
    )


# ═══════════════════════════════════════════════════════════════════════════
# Task Frame Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestTaskFrame:
    """Verify TaskFrame lifecycle."""

    def test_create_frame(self) -> None:
        frame = TaskFrame(goal_id="goal_abc")
        assert frame.is_active
        assert frame.goal_id == "goal_abc"
        assert frame.status == "active"
        assert frame.workspace is not None

    def test_close_frame(self) -> None:
        frame = TaskFrame(goal_id="goal_abc")
        frame.close("completed")
        assert not frame.is_active
        assert frame.status == "completed"
        assert frame.closed_at is not None

    def test_close_with_abandonment(self) -> None:
        frame = TaskFrame(goal_id="goal_abc")
        frame.close("abandoned")
        assert frame.status == "abandoned"

    def test_close_with_eviction(self) -> None:
        frame = TaskFrame(goal_id="goal_abc")
        frame.close("evicted")
        assert frame.status == "evicted"

    def test_frame_workspace_is_usable(self) -> None:
        frame = TaskFrame(goal_id="goal_abc")
        node = GoalNode(id="g1", description="Test goal")
        _seed_node(frame.workspace, node)
        assert frame.workspace.get_node("g1") is not None


# ═══════════════════════════════════════════════════════════════════════════
# Working Workspace Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestWorkingWorkspace:
    """Verify WorkingWorkspace manages task frames correctly."""

    def test_create_frame(self) -> None:
        ww = WorkingWorkspace()
        frame = ww.create_frame("goal_1")
        assert frame.is_active
        assert len(ww.active_frames) == 1

    def test_multiple_frames(self) -> None:
        ww = WorkingWorkspace()
        ww.create_frame("goal_1")
        ww.create_frame("goal_2")
        assert len(ww.active_frames) == 2

    def test_close_frame(self) -> None:
        ww = WorkingWorkspace()
        frame = ww.create_frame("goal_1")
        ww.close_frame(frame.frame_id, "completed")
        assert len(ww.active_frames) == 0
        assert len(ww.all_frames) == 1

    def test_get_frame_by_goal(self) -> None:
        ww = WorkingWorkspace()
        ww.create_frame("goal_1")
        ww.create_frame("goal_2")
        found = ww.get_frame_by_goal("goal_2")
        assert found is not None
        assert found.goal_id == "goal_2"

    def test_eviction_on_max_frames(self) -> None:
        ww = WorkingWorkspace(max_frames=3)
        f1 = ww.create_frame("goal_1")
        f1.close("completed")
        ww.create_frame("goal_2")
        ww.create_frame("goal_3")
        # This should evict f1 (inactive)
        ww.create_frame("goal_4")
        assert len(ww.all_frames) == 3

    def test_get_node_across_frames(self) -> None:
        ww = WorkingWorkspace()
        _f1 = ww.create_frame("goal_1")
        f2 = ww.create_frame("goal_2")
        node = GoalNode(id="g_target", description="Find me")
        _seed_node(f2.workspace, node)
        found = ww.get_node_across_frames("g_target")
        assert found is not None
        assert found.id == "g_target"


# ═══════════════════════════════════════════════════════════════════════════
# Tiered Workspace Tests
# ═══════════════════════════════════════════════════════════════════════════


class TestTieredWorkspace:
    """Verify TieredWorkspace promotion, demotion, and cross-tier queries."""

    def setup_method(self) -> None:
        self.tiered = TieredWorkspace()

    def test_create_task_frame(self) -> None:
        frame = self.tiered.create_task_frame("goal_1")
        assert frame.is_active
        assert frame.goal_id == "goal_1"

    def test_close_task_frame(self) -> None:
        frame = self.tiered.create_task_frame("goal_1")
        self.tiered.close_task_frame(frame.frame_id, "completed")
        assert not frame.is_active

    def test_get_tier(self) -> None:
        assert self.tiered.get_tier(WorkspaceTier.BRAIN) is self.tiered.brain
        assert self.tiered.get_tier(WorkspaceTier.PERSISTENT) is self.tiered.persistent
        assert self.tiered.get_tier(WorkspaceTier.META) is self.tiered.meta
        assert self.tiered.get_tier(WorkspaceTier.WORKING) is None

    def test_promote_brain_to_persistent(self) -> None:
        node = GoalNode(id="g_promote", description="Promotable goal")
        _seed_node(self.tiered.brain, node)

        result = self.tiered.promote("g_promote", WorkspaceTier.BRAIN, WorkspaceTier.PERSISTENT)
        assert result is True

        # Node should exist in persistent
        persistent_node = self.tiered.persistent.get_node("g_promote")
        assert persistent_node is not None
        assert persistent_node.id == "g_promote"

        # Original should still exist in brain (copy, not move)
        assert self.tiered.brain.get_node("g_promote") is not None

    def test_promote_nonexistent_node(self) -> None:
        result = self.tiered.promote("nonexistent", WorkspaceTier.BRAIN, WorkspaceTier.PERSISTENT)
        assert result is False

    def test_promote_batch_commits_once_and_skips_unchanged(self) -> None:
        for gid in ("gb_1", "gb_2", "gb_3"):
            _seed_node(self.tiered.brain, GoalNode(id=gid, description=f"Goal {gid}"))

        promoted = self.tiered.promote_batch(
            ["gb_1", "gb_2", "gb_3", "missing"],
            WorkspaceTier.BRAIN,
            WorkspaceTier.PERSISTENT,
        )
        assert promoted == 3
        for gid in ("gb_1", "gb_2", "gb_3"):
            assert self.tiered.persistent.get_node(gid) is not None

        events_after_first = self.tiered.persistent.event_store.event_count
        promoted_again = self.tiered.promote_batch(
            ["gb_1", "gb_2", "gb_3"],
            WorkspaceTier.BRAIN,
            WorkspaceTier.PERSISTENT,
        )
        assert promoted_again == 0
        assert self.tiered.persistent.event_store.event_count == events_after_first

    def test_demote_persistent_to_brain(self) -> None:
        node = ObservationNode(id="obs_1", sensor_source="test")
        _seed_node(self.tiered.persistent, node)

        result = self.tiered.demote("obs_1", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
        assert result is True

        # Should be in brain, removed from persistent
        assert self.tiered.brain.get_node("obs_1") is not None
        assert self.tiered.persistent.get_node("obs_1") is None

    def test_query_across_tiers(self) -> None:
        # Add goals to different tiers
        _seed_node(self.tiered.brain, GoalNode(id="g_brain", description="Brain goal"))
        _seed_node(self.tiered.persistent, GoalNode(id="g_persist", description="Persistent goal"))

        frame = self.tiered.create_task_frame("g_working")
        _seed_node(frame.workspace, GoalNode(id="g_working", description="Working goal"))

        query = GraphQuery(node_type=HCIRNodeType.GOAL)
        result = self.tiered.query_across_tiers(query)
        assert result.total_matches == 3

    def test_query_specific_tiers(self) -> None:
        _seed_node(self.tiered.brain, GoalNode(id="g_brain", description="Brain goal"))
        _seed_node(self.tiered.persistent, GoalNode(id="g_persist", description="Persistent"))

        query = GraphQuery(node_type=HCIRNodeType.GOAL)
        result = self.tiered.query_across_tiers(query, tiers=[WorkspaceTier.BRAIN])
        assert result.total_matches == 1
        assert result.nodes[0].id == "g_brain"

    def test_archive_brain(self) -> None:
        _seed_node(self.tiered.brain, GoalNode(id="g1", description="Goal 1"))
        _seed_node(self.tiered.brain, GoalNode(id="g2", description="Goal 2"))

        count = self.tiered.archive_brain()
        assert count == 2

        # Nodes should be in persistent
        assert self.tiered.persistent.get_node("g1") is not None
        assert self.tiered.persistent.get_node("g2") is not None

    def test_snapshot(self) -> None:
        _seed_node(self.tiered.brain, GoalNode(id="g1", description="Snap"))
        snap = self.tiered.snapshot(WorkspaceTier.BRAIN)
        assert snap is not None
        assert snap.branch == "brain"

    def test_auto_snapshot_on_commits(self) -> None:
        tiered = TieredWorkspace(snapshot_interval=3)
        initial_version = tiered.persistent.current_version

        tiered.notify_commit()
        tiered.notify_commit()
        # Third commit should trigger auto-snapshot
        tiered.notify_commit()

        assert tiered.persistent.current_version > initial_version


# ═══════════════════════════════════════════════════════════════════════════
# Bus Bridge Tests
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class MockMessage:
    """Minimal mock of hbllm.network.messages.Message for testing."""

    id: str = "msg_test_001"
    type: str = "event"
    source_node_id: str = "test_node"
    tenant_id: str = "default"
    topic: str = ""
    data: dict[str, Any] = field(default_factory=dict)


class MockBus:
    """Minimal async bus mock for testing the bridge."""

    def __init__(self) -> None:
        self._handlers: dict[str, Any] = {}
        self._subscriptions: list[Any] = []

    async def subscribe(self, topic: str, handler: Any, tenant_id: str | None = None) -> Any:
        self._handlers[topic] = handler

        class Sub:
            pass

        sub = Sub()
        self._subscriptions.append(sub)
        return sub

    async def unsubscribe(self, sub: Any) -> None:
        pass

    async def simulate_event(self, topic: str, message: Any) -> None:
        """Simulate a bus event by calling the handler directly."""
        handler = self._handlers.get(topic)
        if handler:
            await handler(message)


class TestHCIRBusBridge:
    """Verify the bus bridge projects events correctly."""

    def setup_method(self) -> None:
        self.bus = MockBus()
        self.normalizer = SemanticNormalizer()
        self.journal = CognitiveJournal(InMemoryEventStore())
        self.event_log = CognitiveEventLog(InMemoryEventStore())
        self.workspace = TieredWorkspace()
        self.bridge = HCIRBusBridge(
            bus=cast(Any, self.bus),
            normalizer=self.normalizer,
            journal=self.journal,
            event_log=self.event_log,
            tiered_workspace=self.workspace,
            tx_manager=None,  # Direct mode for testing
        )

    @pytest.mark.asyncio
    async def test_start_subscribes_to_topics(self) -> None:
        await self.bridge.start()
        assert self.bridge.is_running
        assert len(self.bus._handlers) > 0

    @pytest.mark.asyncio
    async def test_stop_clears_subscriptions(self) -> None:
        await self.bridge.start()
        await self.bridge.stop()
        assert not self.bridge.is_running

    @pytest.mark.asyncio
    async def test_memory_store_event_projects_to_persistent(self) -> None:
        await self.bridge.start()

        msg = MockMessage(
            topic="memory.store",
            source_node_id="memory_node",
            data={"summary": "User likes coffee"},
        )
        await self.bus.simulate_event("memory.store", msg)

        assert self.bridge.events_processed == 1
        assert self.bridge.events_projected == 1
        assert self.journal.count() == 1

    @pytest.mark.asyncio
    async def test_goal_created_event_projects_to_working(self) -> None:
        await self.bridge.start()

        msg = MockMessage(
            topic="planning.goal_created",
            source_node_id="planner_node",
            data={"description": "Plan dinner", "goal_id": "goal_dinner"},
        )
        await self.bus.simulate_event("planning.goal_created", msg)

        assert self.bridge.events_processed == 1
        assert self.bridge.events_projected == 1
        # Should have created a task frame
        assert len(self.workspace.working.active_frames) > 0

    @pytest.mark.asyncio
    async def test_cognitive_state_event_projects_to_brain(self) -> None:
        await self.bridge.start()

        msg = MockMessage(
            topic="cognitive_state.updated",
            source_node_id="state_reducer",
            data={"curiosity": 0.8, "focus": 0.9},
        )
        await self.bus.simulate_event("cognitive_state.updated", msg)

        assert self.bridge.events_processed == 1
        # Should be in brain workspace
        nodes = self.workspace.brain.graph.nodes_by_type(HCIRNodeType.OBSERVATION)
        assert len(nodes) == 1

    @pytest.mark.asyncio
    async def test_unrecognized_event_still_journaled(self) -> None:
        await self.bridge.start()

        msg = MockMessage(
            topic="unknown.custom.event",
            source_node_id="plugin",
        )
        # Call handler directly since the bus wouldn't dispatch
        # an unsubscribed topic
        await self.bridge._on_event(cast(Any, msg))

        # Unrecognized → still journaled as observation
        assert self.journal.count() == 1
        assert self.bridge.events_processed == 1

    @pytest.mark.asyncio
    async def test_multiple_events_sequence(self) -> None:
        await self.bridge.start()

        events = [
            ("planning.goal_created", {"description": "Find weather", "goal_id": "g1"}),
            ("decision.made", {"choice": "use_api"}),
            ("action.executed", {"intent": "call_weather_api"}),
            ("memory.store", {"summary": "Weather is sunny"}),
        ]

        for topic, data in events:
            msg = MockMessage(topic=topic, source_node_id="test", data=data)
            await self.bus.simulate_event(topic, msg)

        assert self.bridge.events_processed == 4
        assert self.bridge.events_projected == 4
        assert self.journal.count() == 4

    @pytest.mark.asyncio
    async def test_event_provenance_is_set(self) -> None:
        await self.bridge.start()

        msg = MockMessage(
            topic="memory.store",
            source_node_id="memory_node",
            tenant_id="tenant_42",
            data={"session_id": "sess_1", "goal_id": "g1"},
        )
        await self.bus.simulate_event("memory.store", msg)

        # Check the journal event has provenance
        events = list(self.journal.replay())
        assert len(events) == 1
        assert events[0].tenant_id == "tenant_42"
        assert events[0].author == "memory_node"


class TestTieredTransferSafetyLA01LA02:
    """LA-01 / LA-02 regression tests for same-tier moves and before-image compensation."""

    def test_la01_same_tier_and_invalid_direction_rejected_without_mutation(self) -> None:
        tiered = TieredWorkspace()
        _seed_node(tiered.brain, GoalNode(id="g_same", description="Same tier goal"))
        _seed_node(tiered.brain, GoalNode(id="g_neighbor", description="Neighbor"))
        tiered.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id="e_same",
                        sources=["g_same"],
                        targets=["g_neighbor"],
                        edge_type=HCIREdgeType.SUPPORTS,
                    ),
                )
            ],
            author="test",
        )
        _seed_node(tiered.persistent, GoalNode(id="g_persist", description="Persistent goal"))
        _seed_node(tiered.meta, GoalNode(id="g_meta", description="Meta goal"))

        pre_brain_ver = tiered.brain.current_version
        pre_brain_ev = tiered.brain.event_store.event_count
        pre_persist_ver = tiered.persistent.current_version
        pre_meta_ver = tiered.meta.current_version

        # Same-tier demotions (including LA-01 primary reproduction BRAIN -> BRAIN) must reject
        assert tiered.demote("g_same", WorkspaceTier.BRAIN, WorkspaceTier.BRAIN) is False
        assert (
            tiered.demote("g_persist", WorkspaceTier.PERSISTENT, WorkspaceTier.PERSISTENT) is False
        )
        assert tiered.demote("g_meta", WorkspaceTier.META, WorkspaceTier.META) is False

        # Upward demotions must reject
        assert tiered.demote("g_same", WorkspaceTier.BRAIN, WorkspaceTier.PERSISTENT) is False
        assert tiered.demote("g_same", WorkspaceTier.BRAIN, WorkspaceTier.META) is False
        assert tiered.demote("g_persist", WorkspaceTier.PERSISTENT, WorkspaceTier.META) is False

        # Same-tier / downward promotions must reject
        assert tiered.promote("g_same", WorkspaceTier.BRAIN, WorkspaceTier.BRAIN) is False
        assert tiered.promote("g_persist", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN) is False
        assert tiered.promote_batch(["g_same"], WorkspaceTier.BRAIN, WorkspaceTier.BRAIN) == 0
        assert (
            tiered.promote_batch(["g_persist"], WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN) == 0
        )

        # Complete pre/post state equivalence
        brain_node = tiered.brain.get_node("g_same")
        assert brain_node is not None
        assert getattr(brain_node, "description", None) == "Same tier goal"
        assert tiered.brain.get_edge("e_same") is not None
        assert tiered.brain.current_version == pre_brain_ver
        assert tiered.brain.event_store.event_count == pre_brain_ev
        assert tiered.persistent.get_node("g_persist") is not None
        assert tiered.persistent.current_version == pre_persist_ver
        assert tiered.meta.get_node("g_meta") is not None
        assert tiered.meta.current_version == pre_meta_ver

    def test_la02_failed_demotion_preserves_preexisting_destination_and_edges(self) -> None:
        tiered = TieredWorkspace()
        _seed_node(tiered.persistent, GoalNode(id="g1", description="Persistent newer"))
        _seed_node(tiered.brain, GoalNode(id="g1", description="Brain original"))
        _seed_node(tiered.brain, GoalNode(id="g_other", description="Other"))
        tiered.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id="e_out",
                        sources=["g1"],
                        targets=["g_other"],
                        edge_type=HCIREdgeType.SUPPORTS,
                    ),
                ),
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id="e_in",
                        sources=["g_other"],
                        targets=["g1"],
                        edge_type=HCIREdgeType.SUPPORTS,
                    ),
                ),
            ],
            author="test",
        )

        orig_commit = tiered.persistent.commit_operations

        def reject_remove(ops: list[TransactionOperation], **kwargs: Any) -> HCIRTransaction:
            if any(op.op == TransactionOp.REMOVE_NODE for op in ops):
                return HCIRTransaction(
                    operations=ops,
                    author=kwargs.get("author", "test"),
                    status=TransactionStatus.REJECTED,
                )
            return orig_commit(ops, **kwargs)

        tiered.persistent.commit_operations = reject_remove  # type: ignore[method-assign]
        assert tiered.demote("g1", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN) is False

        restored = tiered.brain.get_node("g1")
        assert restored is not None
        assert getattr(restored, "description", None) == "Brain original"
        assert tiered.brain.get_edge("e_out") is not None
        assert tiered.brain.get_edge("e_in") is not None
        assert tiered.persistent.get_node("g1") is not None
        assert not tiered.unresolved_transfers

    def test_la02_source_exception_restores_destination_before_image_and_reraises(self) -> None:
        tiered = TieredWorkspace()
        _seed_node(tiered.persistent, GoalNode(id="g_exc", description="From persistent"))
        _seed_node(tiered.brain, GoalNode(id="g_exc", description="Prior brain"))

        def boom(*args: Any, **kwargs: Any) -> HCIRTransaction:
            raise OSError("persistent store IO failure")

        tiered.persistent.commit_operations = boom  # type: ignore[method-assign]
        with pytest.raises(OSError, match="persistent store IO failure"):
            tiered.demote("g_exc", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)

        brain_node = tiered.brain.get_node("g_exc")
        assert brain_node is not None
        assert getattr(brain_node, "description", None) == "Prior brain"
        assert not tiered.unresolved_transfers

    def test_la02_intervening_dest_write_or_comp_failure_records_unresolved(self) -> None:
        tiered = TieredWorkspace()
        _seed_node(tiered.persistent, GoalNode(id="g_race", description="From persistent"))

        def concurrent_write_and_reject(
            ops: list[TransactionOperation], **kwargs: Any
        ) -> HCIRTransaction:
            _seed_node(tiered.brain, GoalNode(id="g_race", description="Intervening winner"))
            return HCIRTransaction(
                operations=ops,
                author=kwargs.get("author", "test"),
                status=TransactionStatus.REJECTED,
            )

        tiered.persistent.commit_operations = concurrent_write_and_reject  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="modified concurrently"):
            tiered.demote("g_race", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)

        winner = tiered.brain.get_node("g_race")
        assert winner is not None
        assert getattr(winner, "description", None) == "Intervening winner"
        assert len(tiered.unresolved_transfers) == 1
        assert tiered.unresolved_transfers[0].reason == "intervening_write_on_destination"

    def test_la02_durable_ledger_cas_source_durable_exc_and_restart_reconcile(self) -> None:
        from hbllm.hcir.stores import EventType, InMemoryEventStore

        store = InMemoryEventStore()
        tiered = TieredWorkspace(persistent_store=store)
        _seed_node(tiered.persistent, GoalNode(id="g_cas", description="Original persistent"))

        # 1. Source state mutates right before source CAS check -> aborts and preserves dest before-image
        _seed_node(tiered.brain, GoalNode(id="g_cas", description="Original brain"))
        orig_dest_commit = tiered.brain.commit_operations
        mutated_once = False

        def mutate_source_after_dest(
            ops: list[TransactionOperation], **kwargs: Any
        ) -> HCIRTransaction:
            nonlocal mutated_once
            res = orig_dest_commit(ops, **kwargs)
            if not mutated_once and any(
                op.op == TransactionOp.UPSERT_NODE and op.node_id == "g_cas" for op in ops
            ):
                mutated_once = True
                _seed_node(
                    tiered.persistent, GoalNode(id="g_cas", description="Mutated concurrent source")
                )
            return res

        tiered.brain.commit_operations = mutate_source_after_dest  # type: ignore[method-assign]
        assert tiered.demote("g_cas", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN) is False
        assert getattr(tiered.brain.get_node("g_cas"), "description", None) == "Original brain"
        assert (
            getattr(tiered.persistent.get_node("g_cas"), "description", None)
            == "Mutated concurrent source"
        )

        # 2. Exception raised AFTER durable source delete must NOT erase destination copy!
        tiered2 = TieredWorkspace(persistent_store=InMemoryEventStore())
        _seed_node(tiered2.persistent, GoalNode(id="g_dur_exc", description="Move safely"))
        orig_src_commit = tiered2.persistent.commit_operations

        def commit_then_raise(ops: list[TransactionOperation], **kwargs: Any) -> HCIRTransaction:
            res = orig_src_commit(ops, **kwargs)
            if any(op.op == TransactionOp.REMOVE_NODE for op in ops):
                raise RuntimeError("post-commit transport error")
            return res

        tiered2.persistent.commit_operations = commit_then_raise  # type: ignore[method-assign]
        assert tiered2.demote("g_dur_exc", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN) is True
        assert tiered2.persistent.get_node("g_dur_exc") is None
        kept = tiered2.brain.get_node("g_dur_exc")
        assert kept is not None and getattr(kept, "description", None) == "Move safely"

        # 3. Unresolved transfer & interrupted 'dest_committed' intent survive restart via shared durable stores
        from hbllm.hcir.workspace_tiers import _node_state_digest

        brain_store_3 = InMemoryEventStore()
        tiered_crash = TieredWorkspace(persistent_store=store, brain_store=brain_store_3)
        rec_node = GoalNode(id="g_rec", description="Interrupted demote")
        _seed_node(tiered_crash.persistent, rec_node)
        rec_tx = tiered_crash.brain.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=rec_node.id,
                    node_data=rec_node.model_dump(),
                )
            ],
            author="test",
            metadata={"tier_transfer": "demote", "transfer_id": "xfer_restart_1"},
        )
        assert rec_tx.is_committed
        rec_digest = _node_state_digest(rec_node)
        tiered_crash.persistent.snapshot_manager.record_kernel_event(
            EventType.TRANSACTION_COMMITTED,
            {
                "tier_transfer_ledger": True,
                "transfer_id": "xfer_restart_1",
                "phase": "dest_committed",
                "node_id": "g_rec",
                "from_tier": str(WorkspaceTier.PERSISTENT),
                "to_tier": str(WorkspaceTier.BRAIN),
                "src_digest": rec_digest,
                "dest_tx_id": str(rec_tx.id),
                "dest_after_version": 0,
            },
            author="test",
        )
        tiered_restarted = TieredWorkspace(persistent_store=store, brain_store=brain_store_3)
        assert any(p.transfer_id == "xfer_restart_1" for p in tiered_restarted.pending_transfers)
        # Re-hydrate persistent node and reconcile against exact dest_tx_id proof in brain_store_3
        _seed_node(tiered_restarted.persistent, rec_node)
        assert tiered_restarted.reconcile_pending_transfers() >= 1
        assert tiered_restarted.persistent.get_node("g_rec") is None
        assert not any(
            p.transfer_id == "xfer_restart_1" for p in tiered_restarted.pending_transfers
        )

        # 4. Destination missing/diverged during dest_committed recovery MUST NOT delete valid source!
        store_div = InMemoryEventStore()
        t_div = TieredWorkspace(persistent_store=store_div)
        div_node = GoalNode(id="g_div", description="Keep valid source")
        t_div.persistent.snapshot_manager.record_kernel_event(
            EventType.TRANSACTION_COMMITTED,
            {
                "tier_transfer_ledger": True,
                "transfer_id": "xfer_div_1",
                "phase": "dest_committed",
                "node_id": "g_div",
                "from_tier": str(WorkspaceTier.PERSISTENT),
                "to_tier": str(WorkspaceTier.BRAIN),
                "src_digest": _node_state_digest(div_node),
                "dest_tx_id": "tx_div",
                "dest_after_version": 1,
            },
            author="test",
        )
        t_div_restarted = TieredWorkspace(persistent_store=store_div)
        _seed_node(t_div_restarted.persistent, div_node)
        # Brain lacks g_div (deleted/replaced concurrently!) -> must preserve persistent g_div and record unresolved
        assert t_div_restarted.reconcile_pending_transfers() == 0
        assert t_div_restarted.persistent.get_node("g_div") is not None
        assert any(
            u.reason == "reconcile_dest_missing_or_diverged"
            for u in t_div_restarted.unresolved_transfers
        )

        # 5. intent_started without dest mutation closes cleanly via compensated rollback without source loss
        store_intent = InMemoryEventStore()
        t_int = TieredWorkspace(persistent_store=store_intent)
        int_node = GoalNode(id="g_int", description="Uncommitted start")
        t_int.persistent.snapshot_manager.record_kernel_event(
            EventType.TRANSACTION_COMMITTED,
            {
                "tier_transfer_ledger": True,
                "transfer_id": "xfer_int_1",
                "phase": "intent_started",
                "node_id": "g_int",
                "from_tier": str(WorkspaceTier.PERSISTENT),
                "to_tier": str(WorkspaceTier.BRAIN),
                "src_digest": _node_state_digest(int_node),
                "dest_before_version": 0,
                "had_previous_dest": False,
            },
            author="test",
        )
        t_int_restarted = TieredWorkspace(persistent_store=store_intent)
        _seed_node(t_int_restarted.persistent, int_node)
        assert any(p.transfer_id == "xfer_int_1" for p in t_int_restarted.pending_transfers)
        assert t_int_restarted.reconcile_pending_transfers() == 1
        assert t_int_restarted.persistent.get_node("g_int") is not None
        assert not t_int_restarted.pending_transfers

    def test_la02_sqlite_cross_instance_crash_and_exact_tx_qualification(
        self, tmp_path: Path
    ) -> None:
        """LA-02 qualification: independent TieredWorkspace instances over SQLiteEventStore preserve exact transfer tx identity."""
        from hbllm.hcir.stores import EventType
        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
        from hbllm.hcir.workspace_tiers import _node_state_digest

        db_path = tmp_path / "la02_shared.db"
        store_a = SQLiteEventStore(db_path)
        t_a = TieredWorkspace(persistent_store=store_a)
        node = GoalNode(id="g_sq", description="Durable SQLite node")
        _seed_node(t_a.persistent, node)
        digest = _node_state_digest(node)

        # Simulate destination commit occurring under tx_real, followed by unrelated node replacement with SAME content in dest
        t_a.persistent.snapshot_manager.record_kernel_event(
            EventType.TRANSACTION_COMMITTED,
            {
                "tier_transfer_ledger": True,
                "transfer_id": "xfer_sq_1",
                "phase": "dest_committed",
                "node_id": "g_sq",
                "from_tier": str(WorkspaceTier.PERSISTENT),
                "to_tier": str(WorkspaceTier.BRAIN),
                "src_digest": digest,
                "dest_tx_id": "tx_expected_dest",
                "dest_after_version": 1,
            },
            author="test",
        )
        store_a.close()

        store_b = SQLiteEventStore(db_path)
        brain_db_b = tmp_path / "la02_brain_b.db"
        b_store_b = SQLiteEventStore(brain_db_b)
        t_b = TieredWorkspace(persistent_store=store_b, brain_store=b_store_b)
        try:
            _seed_node(t_b.persistent, node)
            _seed_node(t_b.brain, node)
            # Superseding transfer touches brain at version 2 -> stale xfer_sq_1 MUST NOT delete source
            t_b.brain.snapshot_manager.record_kernel_event(
                EventType.TRANSACTION_COMMITTED,
                {
                    "tier_transfer_ledger": True,
                    "transfer_id": "xfer_sq_2",
                    "phase": "dest_committed",
                    "node_id": "g_sq",
                    "from_tier": str(WorkspaceTier.PERSISTENT),
                    "to_tier": str(WorkspaceTier.BRAIN),
                    "dest_after_version": 2,
                },
                author="test",
            )
            assert any(p.transfer_id == "xfer_sq_1" for p in t_b.pending_transfers)
            assert t_b.reconcile_pending_transfers() == 0
            assert t_b.persistent.get_node("g_sq") is not None
            assert any(
                u.transfer_id == "xfer_sq_1" and u.reason == "reconcile_dest_missing_or_diverged"
                for u in t_b.unresolved_transfers
            )

            # Failing durable write-ahead intent_started aborts BEFORE mutating destination!
            _seed_node(t_b.persistent, GoalNode(id="g_wal_fail", description="Must stay put"))
            orig_rec = t_b.persistent.snapshot_manager.record_kernel_event

            def _fail_append(*args: Any, **kwargs: Any) -> None:
                raise OSError("disk full on WAL intent")

            t_b.persistent.snapshot_manager.record_kernel_event = _fail_append  # type: ignore[method-assign]
            with pytest.raises(RuntimeError, match="Durable tier transfer ledger write failed"):
                t_b.demote("g_wal_fail", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
            t_b.persistent.snapshot_manager.record_kernel_event = orig_rec  # type: ignore[method-assign]
            assert t_b.brain.get_node("g_wal_fail") is None
            assert t_b.persistent.get_node("g_wal_fail") is not None
        finally:
            store_b.close()
            b_store_b.close()

    def test_la02_negative_ownership_absent_store_read_error_and_unrelated_remove(
        self, tmp_path: Path
    ) -> None:
        """LA-02: Fail closed when dest_tx_id missing, event store absent/failing, same-content overwrite, or remove lacks transfer_id."""
        from hbllm.hcir.stores import EventType
        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
        from hbllm.hcir.workspace_tiers import TierTransferIntent, _node_state_digest

        p_db = tmp_path / "p_neg.db"
        b_db = tmp_path / "b_neg.db"
        sp = SQLiteEventStore(p_db)
        sb = SQLiteEventStore(b_db)
        try:
            tw = TieredWorkspace(persistent_store=sp, brain_store=sb)
            node = GoalNode(id="g_neg", description="Exact tx proof needed")
            _seed_node(tw.persistent, node)
            digest = _node_state_digest(node)

            # 1. Same-content unrelated commit in brain WITHOUT intended dest_tx_id -> MUST fail closed
            unrelated_tx = tw.brain.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=node.id,
                        node_data=node.model_dump(),
                    )
                ],
                author="unrelated_writer",
            )
            assert unrelated_tx.is_committed
            tw.persistent.snapshot_manager.record_kernel_event(
                EventType.TRANSACTION_COMMITTED,
                {
                    "tier_transfer_ledger": True,
                    "transfer_id": "xfer_expected_missing",
                    "phase": "dest_committed",
                    "node_id": "g_neg",
                    "from_tier": str(WorkspaceTier.PERSISTENT),
                    "to_tier": str(WorkspaceTier.BRAIN),
                    "src_digest": digest,
                    "dest_tx_id": "tx_never_committed_here",
                    "dest_after_version": 0,
                },
                author="test",
            )
            sp.close()
            sb.close()
            sp = SQLiteEventStore(p_db)
            sb = SQLiteEventStore(b_db)
            tw_re = TieredWorkspace(persistent_store=sp, brain_store=sb)
            assert tw_re.reconcile_pending_transfers() == 0
            assert tw_re.persistent.get_node("g_neg") is not None
            assert any(
                u.transfer_id == "xfer_expected_missing"
                and u.reason == "reconcile_dest_missing_or_diverged"
                for u in tw_re.unresolved_transfers
            )

            # 2. Positive tx commit in dest followed by unrelated same-content overwrite -> MUST fail closed
            intent_ok = TierTransferIntent(
                transfer_id="xfer_overwritten",
                node_id="g_ow",
                from_tier=WorkspaceTier.PERSISTENT,
                to_tier=WorkspaceTier.BRAIN,
                phase="dest_committed",
                src_digest=_node_state_digest(GoalNode(id="g_ow", description="Overwrite check")),
                dest_tx_id="tx_ow_expected",
                dest_after_version=0,
            )
            ow_node = GoalNode(id="g_ow", description="Overwrite check")
            tx_match = tw_re.brain.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=ow_node.id,
                        node_data=ow_node.model_dump(),
                    )
                ],
                author="demotion:test",
                metadata={"tier_transfer": "demote", "transfer_id": "xfer_overwritten"},
            )
            intent_ok = TierTransferIntent(
                transfer_id="xfer_overwritten",
                node_id="g_ow",
                from_tier=WorkspaceTier.PERSISTENT,
                to_tier=WorkspaceTier.BRAIN,
                phase="dest_committed",
                src_digest=_node_state_digest(ow_node),
                dest_tx_id=str(tx_match.id),
                dest_after_version=tw_re.brain.current_version,
            )
            assert TieredWorkspace._confirm_dest_transfer_evidence(tw_re.brain, intent_ok) is True

            # Absent event_store -> False
            orig_store = tw_re.brain._event_store
            tw_re.brain._event_store = None  # type: ignore[assignment]
            assert TieredWorkspace._confirm_dest_transfer_evidence(tw_re.brain, intent_ok) is False
            tw_re.brain._event_store = orig_store

            # Event store get_events raising -> False
            orig_get = tw_re.brain.event_store.get_events  # type: ignore[union-attr]

            def _boom(*_a: Any, **_k: Any) -> Any:
                raise OSError("corrupt event log")

            tw_re.brain.event_store.get_events = _boom  # type: ignore[method-assign,union-attr]
            assert TieredWorkspace._confirm_dest_transfer_evidence(tw_re.brain, intent_ok) is False
            tw_re.brain.event_store.get_events = orig_get  # type: ignore[method-assign,union-attr]

            # Later same-content overwrite invalidates exact ownership
            tx_later = tw_re.brain.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=ow_node.id,
                        node_data=ow_node.model_dump(),
                    )
                ],
                author="unrelated_overwriter",
            )
            assert tx_later.is_committed and tx_later.id != tx_match.id
            assert TieredWorkspace._confirm_dest_transfer_evidence(tw_re.brain, intent_ok) is False

            # 3. _has_source_remove_evidence rejects bare remove & temporal earlier-remove pairing
            _seed_node(tw_re.persistent, GoalNode(id="g_src_rm", description="Remove guard"))
            seq_before = tw_re.persistent.event_store.latest_sequence()
            tw_re.persistent.commit_operations(
                [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id="g_src_rm")],
                author="unrelated_remover",
            )
            # Even if a later matching transfer commit touches a DIFFERENT op/node, unrelated earlier remove is REJECTED
            _seed_node(tw_re.persistent, GoalNode(id="g_other_op", description="Other"))
            tw_re.persistent.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id="g_other_op",
                        node_data=GoalNode(id="g_other_op", description="Other2").model_dump(),
                    )
                ],
                author="demotion:test",
                metadata={
                    "tier_transfer": "demote_source_remove",
                    "transfer_id": "xfer_specific_id",
                },
            )
            assert (
                TieredWorkspace._has_source_remove_evidence(
                    tw_re.persistent,
                    "g_src_rm",
                    after_seq=seq_before,
                    transfer_id="xfer_specific_id",
                )
                is False
            )

            # 4. R2 unconditional dest proof rejects matching tx_id when metadata, node_ids, or write op is missing/wrong
            seed_ow = ow_node.model_dump()
            for bad_case, bad_evt in (
                (
                    "missing_meta",
                    {
                        "tx_id": "tx_r2_no_meta",
                        "node_ids": ["g_ow"],
                        "operations": [{"op": "upsert_node", "node_id": "g_ow"}],
                    },
                ),
                (
                    "missing_node_ids",
                    {
                        "tx_id": "tx_r2_no_nids",
                        "metadata": {"transfer_id": "xfer_r2_no_nids"},
                        "operations": [{"op": "upsert_node", "node_id": "g_ow"}],
                    },
                ),
                (
                    "missing_ops",
                    {
                        "tx_id": "tx_r2_no_ops",
                        "metadata": {"transfer_id": "xfer_r2_no_ops"},
                        "node_ids": ["g_ow"],
                    },
                ),
                (
                    "wrong_op",
                    {
                        "tx_id": "tx_r2_wrong_op",
                        "metadata": {"transfer_id": "xfer_r2_wrong_op"},
                        "node_ids": ["g_ow"],
                        "operations": [{"op": "remove_node", "node_id": "g_ow"}],
                    },
                ),
            ):
                tw_re.brain.snapshot_manager.record_kernel_event(
                    EventType.TRANSACTION_COMMITTED, bad_evt, author="test"
                )
                assert seed_ow is not None
                bad_intent = TierTransferIntent(
                    transfer_id=str(
                        (bad_evt.get("metadata") or {}).get("transfer_id", "xfer_missing_meta")
                    ),  # type: ignore[union-attr]
                    node_id="g_ow",
                    from_tier=WorkspaceTier.PERSISTENT,
                    to_tier=WorkspaceTier.BRAIN,
                    phase="dest_committed",
                    src_digest=_node_state_digest(ow_node),
                    dest_tx_id=str(bad_evt["tx_id"]),
                    dest_after_version=0,
                )
                assert (
                    TieredWorkspace._confirm_dest_transfer_evidence(tw_re.brain, bad_intent)
                    is False
                ), f"{bad_case} unexpectedly confirmed"

            # 5. Legacy intent_started restart safely preserves source without deletion
            _seed_node(tw_re.persistent, GoalNode(id="g_legacy_int", description="Legacy preserve"))
            tw_re.persistent.snapshot_manager.record_kernel_event(
                EventType.TRANSACTION_COMMITTED,
                {
                    "tier_transfer_ledger": True,
                    "transfer_id": "xfer_legacy_int",
                    "phase": "intent_started",
                    "node_id": "g_legacy_int",
                    "from_tier": str(WorkspaceTier.PERSISTENT),
                    "to_tier": str(WorkspaceTier.BRAIN),
                    "src_digest": _node_state_digest(
                        GoalNode(id="g_legacy_int", description="Legacy preserve")
                    ),
                    "had_previous_dest": True,
                },
                author="legacy",
            )
            sp.close()
            sb.close()
            sp = SQLiteEventStore(p_db)
            sb = SQLiteEventStore(b_db)
            tw_leg = TieredWorkspace(persistent_store=sp, brain_store=sb)
            assert tw_leg.reconcile_pending_transfers() == 0
            assert tw_leg.persistent.get_node("g_legacy_int") is not None
        finally:
            sp.close()
            sb.close()

    def test_la02_bootstrap_persistent_to_volatile_refusal_and_simultaneous_competing_writer(
        self, tmp_path: Path
    ) -> None:
        """R2 (LA-02): canonical bootstrap durable->volatile demote refuses data loss & concurrent writer preserves newer state."""
        import subprocess
        import sys
        import textwrap
        import threading

        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
        from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

        # 1. Canonical bootstrap durable persistent -> volatile brain demote MUST refuse deletion
        boot_dir = tmp_path / "boot_durable_guard"
        script_boot = textwrap.dedent(
            f"""
            import os
            from hbllm.hcir.graph import GoalNode
            from hbllm.hcir.transactions import TransactionOp, TransactionOperation
            from hbllm.hcir.types import Scope
            from hbllm.hcir.workspace_tiers import WorkspaceTier
            from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

            sys1 = build_cognitive_system(
                CognitiveSystemConfig(
                    world_id="w_la02_guard",
                    tenant_id="t_guard",
                    memory_dir={str(boot_dir)!r},
                    enable_grounding=False,
                    load_core_priors=False,
                )
            )
            tw = sys1.tiered_workspace
            assert tw is not None
            node = GoalNode(
                id="g_keep_durable",
                description="Must survive crash",
                scope=Scope(tenant_id="t_guard"),
            )
            tx_seed = tw.persistent.commit_operations(
                [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=node.id, node_data=node.model_dump())],
                author="seed",
                grant=tw.system_grant,
            )
            assert tx_seed.is_committed, tx_seed.annotations
            # Volatile brain cannot take last durable copy!
            assert tw.demote("g_keep_durable", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN) is False
            assert tw.persistent.get_node("g_keep_durable") is not None
            os._exit(0)
            """
        )
        res_guard = subprocess.run(
            [sys.executable, "-c", script_boot], capture_output=True, text=True, timeout=30
        )
        assert res_guard.returncode == 0, res_guard.stderr
        sys_re = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="w_la02_guard",
                tenant_id="t_guard",
                memory_dir=boot_dir,
                enable_grounding=False,
                load_core_priors=False,
            )
        )
        try:
            assert sys_re.tiered_workspace is not None
            assert sys_re.tiered_workspace.persistent.get_node("g_keep_durable") is not None
        finally:
            sys_re.close()

        # 2. Simultaneous competing writer OS process racing between dest verification and source removal
        p_db = tmp_path / "sim_p.db"
        b_db = tmp_path / "sim_b.db"
        sp1 = SQLiteEventStore(p_db)
        sb1 = SQLiteEventStore(b_db)
        try:
            tw1 = TieredWorkspace(persistent_store=sp1, brain_store=sb1)
            node_orig = GoalNode(id="g_sim_race", description="Initial durable value")
            _seed_node(tw1.persistent, node_orig)

            entered_remove_window = threading.Event()
            competitor_done = threading.Event()
            competitor_errors: list[str] = []

            # Fire separate OS process right after tw1 commits dest & before tw1 checks CAS for source removal
            orig_dest_commit = tw1.brain.commit_operations

            def _concurrent_race_hook(
                ops: list[TransactionOperation], **kwargs: Any
            ) -> HCIRTransaction:
                res = orig_dest_commit(ops, **kwargs)
                entered_remove_window.set()
                competitor_done.wait(timeout=30.0)
                return res

            def _competing_writer() -> None:
                try:
                    assert entered_remove_window.wait(timeout=15.0)
                    comp_script = textwrap.dedent(
                        f"""
                        from hbllm.hcir.graph import GoalNode
                        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
                        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
                        from hbllm.hcir.workspace_tiers import TieredWorkspace

                        sp2 = SQLiteEventStore({str(p_db)!r})
                        sb2 = SQLiteEventStore({str(b_db)!r})
                        try:
                            tw2 = TieredWorkspace(persistent_store=sp2, brain_store=sb2)
                            newer = GoalNode(id="g_sim_race", description="Newer competing write")
                            tx_new = tw2.persistent.commit_operations(
                                [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=newer.id, node_data=newer.model_dump())],
                                author="competing_writer",
                            )
                            assert tx_new.is_committed, tx_new.annotations
                        finally:
                            sp2.close()
                            sb2.close()
                        """
                    )
                    res_c = subprocess.run(
                        [sys.executable, "-c", comp_script],
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )
                    if res_c.returncode != 0:
                        competitor_errors.append(res_c.stderr)
                finally:
                    competitor_done.set()

            tw1.brain.commit_operations = _concurrent_race_hook  # type: ignore[method-assign]
            t_comp = threading.Thread(target=_competing_writer, daemon=True)
            t_comp.start()
            ok = tw1.demote("g_sim_race", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
            t_comp.join(timeout=35.0)
            assert not competitor_errors, competitor_errors
            assert ok is False

            # Re-opened persistent store MUST still retain 'Newer competing write' intact!
            sp3 = SQLiteEventStore(p_db)
            sb3 = SQLiteEventStore(b_db)
            try:
                tw_check = TieredWorkspace(persistent_store=sp3, brain_store=sb3)
                latest_node = tw_check.persistent.get_node("g_sim_race")
                assert latest_node is not None
                assert getattr(latest_node, "description", None) == "Newer competing write"
            finally:
                sp3.close()
                sb3.close()
        finally:
            sp1.close()
            sb1.close()

    def test_la02_r2_atomic_storage_precondition_post_check_races_and_simultaneous_writers(
        self, tmp_path: Path
    ) -> None:
        """R2 (LA-02): barrier-injected races AFTER Python checks BEFORE SQLite REMOVE_NODE + simultaneous writers."""
        import contextlib
        import subprocess
        import sys
        import textwrap
        import threading

        from hbllm.hcir.stores import EventType
        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
        from hbllm.hcir.workspace import HCIRWorkspaceState

        # A. Barrier AFTER Python checks, BEFORE source REMOVE_NODE SQLite commit:
        #    1) Ordinary competing source write in persistent.db -> aborted cleanly, newer source kept!
        p_db_1 = tmp_path / "r2_src_p.db"
        b_db_1 = tmp_path / "r2_src_b.db"
        sp1 = SQLiteEventStore(p_db_1)
        sb1 = SQLiteEventStore(b_db_1)
        try:
            tw1 = TieredWorkspace(persistent_store=sp1, brain_store=sb1)
            n1 = GoalNode(id="g_r2_src", description="Original v1")
            _seed_node(tw1.persistent, n1)

            orig_src_commit = tw1.persistent.commit_operations
            hit_barrier = threading.Event()
            writer_done = threading.Event()
            comp_errs: list[str] = []

            def _after_checks_before_src_commit(
                ops: list[TransactionOperation], **kwargs: Any
            ) -> HCIRTransaction:
                if any(op.op == TransactionOp.REMOVE_NODE for op in ops):
                    hit_barrier.set()
                    writer_done.wait(timeout=15.0)
                return orig_src_commit(ops, **kwargs)

            def _ordinary_src_writer() -> None:
                try:
                    assert hit_barrier.wait(timeout=10.0)
                    sc = textwrap.dedent(
                        f"""
                        from hbllm.hcir.graph import GoalNode
                        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
                        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
                        from hbllm.hcir.workspace_tiers import TieredWorkspace

                        sp = SQLiteEventStore({str(p_db_1)!r})
                        try:
                            tw = TieredWorkspace(persistent_store=sp)
                            newer = GoalNode(id="g_r2_src", description="Ordinary writer v2")
                            tx = tw.persistent.commit_operations(
                                [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=newer.id, node_data=newer.model_dump())],
                                author="ordinary_src_writer",
                            )
                            assert tx.is_committed
                        finally:
                            sp.close()
                        """
                    )
                    r = subprocess.run(
                        [sys.executable, "-c", sc], capture_output=True, text=True, timeout=15
                    )
                    if r.returncode != 0:
                        comp_errs.append(r.stderr)
                finally:
                    writer_done.set()

            tw1.persistent.commit_operations = _after_checks_before_src_commit  # type: ignore[method-assign]
            th = threading.Thread(target=_ordinary_src_writer, daemon=True)
            th.start()
            ok1 = tw1.demote("g_r2_src", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
            th.join(timeout=15.0)
            assert not comp_errs, comp_errs
            assert ok1 is False
            sp1.close()
            sb1.close()
            sp1_re = SQLiteEventStore(p_db_1)
            try:
                assert sp1_re.verify_chain_integrity() is True
                tw_re = TieredWorkspace(persistent_store=sp1_re)
                kept = tw_re.persistent.get_node("g_r2_src")
                assert (
                    kept is not None and getattr(kept, "description", None) == "Ordinary writer v2"
                )
            finally:
                sp1_re.close()
        finally:
            with contextlib.suppress(Exception):
                sp1.close()
                sb1.close()

        # B. Barrier AFTER Python checks, BEFORE source REMOVE_NODE SQLite commit:
        #    2) Ordinary writer DELETES copied node in brain.db (both normal demote & recovery!) -> source preserved + Unresolved recorded!
        for mode in ("demote", "reconcile"):
            p_db_2 = tmp_path / f"r2_del_{mode}_p.db"
            b_db_2 = tmp_path / f"r2_del_{mode}_b.db"
            sp2 = SQLiteEventStore(p_db_2)
            sb2 = SQLiteEventStore(b_db_2)
            try:
                tw2 = TieredWorkspace(persistent_store=sp2, brain_store=sb2)
                nid = f"g_r2_del_{mode}"
                n2 = GoalNode(id=nid, description="Must survive dest deletion")
                _seed_node(tw2.persistent, n2)
                if mode == "reconcile":
                    from hbllm.hcir.workspace_tiers import _node_state_digest

                    tx_d = tw2.brain.commit_operations(
                        [
                            TransactionOperation(
                                op=TransactionOp.UPSERT_NODE,
                                node_id=n2.id,
                                node_data=n2.model_dump(),
                            )
                        ],
                        author="demotion:test",
                        metadata={"tier_transfer": "demote", "transfer_id": f"xfer_{mode}_del"},
                    )
                    assert tx_d.is_committed
                    tw2.persistent.snapshot_manager.record_kernel_event(
                        EventType.TRANSACTION_COMMITTED,
                        {
                            "tier_transfer_ledger": True,
                            "transfer_id": f"xfer_{mode}_del",
                            "phase": "dest_committed",
                            "node_id": nid,
                            "from_tier": str(WorkspaceTier.PERSISTENT),
                            "to_tier": str(WorkspaceTier.BRAIN),
                            "src_digest": _node_state_digest(n2),
                            "dest_tx_id": str(tx_d.id),
                            "dest_after_version": 1,
                        },
                        author="test",
                    )
                    sp2.close()
                    sb2.close()
                    sp2 = SQLiteEventStore(p_db_2)
                    sb2 = SQLiteEventStore(b_db_2)
                    tw2 = TieredWorkspace(persistent_store=sp2, brain_store=sb2)

                orig_p_commit = tw2.persistent.commit_operations
                b_hit = threading.Event()
                b_done = threading.Event()
                b_errs: list[str] = []

                def _hook_del(
                    ops: list[TransactionOperation],
                    _orig=orig_p_commit,
                    _hit=b_hit,
                    _done=b_done,
                    **kwargs: Any,
                ) -> HCIRTransaction:
                    if any(op.op == TransactionOp.REMOVE_NODE for op in ops):
                        _hit.set()
                        _done.wait(timeout=15.0)
                    return _orig(ops, **kwargs)

                def _ordinary_dest_deleter(
                    _b_path=b_db_2, _nid=nid, _hit=b_hit, _done=b_done, _errs=b_errs
                ) -> None:
                    try:
                        assert _hit.wait(timeout=10.0)
                        sc = textwrap.dedent(
                            f"""
                            from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
                            from hbllm.hcir.transactions import TransactionOp, TransactionOperation
                            from hbllm.hcir.workspace import HCIRWorkspaceState

                            sb = SQLiteEventStore({str(_b_path)!r})
                            try:
                                ws = HCIRWorkspaceState(event_store=sb)
                                tx = ws.commit_operations(
                                    [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id={_nid!r})],
                                    author="ordinary_dest_deleter",
                                )
                                assert tx.is_committed
                            finally:
                                sb.close()
                            """
                        )
                        r = subprocess.run(
                            [sys.executable, "-c", sc], capture_output=True, text=True, timeout=15
                        )
                        if r.returncode != 0:
                            _errs.append(r.stderr)
                    finally:
                        _done.set()

                tw2.persistent.commit_operations = _hook_del  # type: ignore[method-assign]
                th2 = threading.Thread(target=_ordinary_dest_deleter, daemon=True)
                th2.start()
                if mode == "demote":
                    with pytest.raises(RuntimeError, match="modified concurrently"):
                        tw2.demote(nid, WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
                else:
                    assert tw2.reconcile_pending_transfers() == 0
                th2.join(timeout=15.0)
                assert not b_errs, b_errs
                assert tw2.unresolved_transfers
                sp2.close()
                sb2.close()
                sp2_re = SQLiteEventStore(p_db_2)
                sb2_re = SQLiteEventStore(b_db_2)
                try:
                    assert sp2_re.verify_chain_integrity() is True
                    assert sb2_re.verify_chain_integrity() is True
                    tw2_re = TieredWorkspace(persistent_store=sp2_re, brain_store=sb2_re)
                    assert tw2_re.persistent.get_node(nid) is not None
                finally:
                    sp2_re.close()
                    sb2_re.close()
            finally:
                with contextlib.suppress(Exception):
                    sp2.close()
                    sb2.close()

        # C. Two simultaneous OS SQLite writer processes committing concurrently under WAL + BEGIN IMMEDIATE
        sim_db = tmp_path / "r2_simultaneous.db"
        barrier_file = tmp_path / "go.flag"
        SQLiteEventStore(sim_db).close()
        writer_procs = []
        for wid in (1, 2):
            w_script = textwrap.dedent(
                f"""
                import time
                from pathlib import Path
                from hbllm.hcir.graph import GoalNode
                from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
                from hbllm.hcir.transactions import TransactionOp, TransactionOperation
                from hbllm.hcir.workspace import HCIRWorkspaceState

                flag = Path({str(barrier_file)!r})
                ready = Path({str(tmp_path / f"ready_{wid}.flag")!r})
                ready.write_text("1")
                while not flag.exists():
                    time.sleep(0.005)
                st = SQLiteEventStore({str(sim_db)!r})
                try:
                    ws = HCIRWorkspaceState(event_store=st)
                    for idx in range(5):
                        nid = f"g_w{wid}_{{idx}}"
                        tx = ws.commit_operations(
                            [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=nid, node_data=GoalNode(id=nid, description="sim").model_dump())],
                            author=f"worker_{wid}",
                        )
                        assert tx.is_committed, tx.annotations
                finally:
                    st.close()
                """
            )
            writer_procs.append(
                subprocess.Popen(
                    [sys.executable, "-c", w_script],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
            )
        import time as _t

        deadline = _t.monotonic() + 10.0
        while _t.monotonic() < deadline and not (
            (tmp_path / "ready_1.flag").exists() and (tmp_path / "ready_2.flag").exists()
        ):
            _t.sleep(0.01)
        barrier_file.write_text("go")
        for wp in writer_procs:
            out_w, err_w = wp.communicate(timeout=20)
            assert wp.returncode == 0, err_w

        sim_check = SQLiteEventStore(sim_db)
        try:
            assert sim_check.verify_chain_integrity() is True
            evts = sim_check.get_events()
            seqs = [e.sequence for e in evts]
            assert len(seqs) == len(set(seqs)) and seqs == list(range(1, len(seqs) + 1))
            ws_fin = HCIRWorkspaceState(event_store=sim_check)
            assert ws_fin.graph.node_count == 10
        finally:
            sim_check.close()

    def test_la02_real_multiprocess_sqlite_crash_boundaries_and_concurrent_writer(
        self, tmp_path: Path
    ) -> None:
        """LA-02 real OS process crashes (os._exit) at each durable boundary across SQLite stores."""
        import subprocess
        import sys
        import textwrap

        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore

        # Scenario A: Process 1 writes intent_started to SQLite WAL and crashes via os._exit(1) before touching dest
        p_db_a = tmp_path / "mp_p_a.db"
        b_db_a = tmp_path / "mp_b_a.db"
        script_a = textwrap.dedent(
            f"""
            import os
            from hbllm.hcir.graph import GoalNode
            from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
            from hbllm.hcir.transactions import TransactionOp, TransactionOperation
            from hbllm.hcir.workspace_tiers import TieredWorkspace, WorkspaceTier

            sp = SQLiteEventStore({str(p_db_a)!r})
            sb = SQLiteEventStore({str(b_db_a)!r})
            tw = TieredWorkspace(persistent_store=sp, brain_store=sb)
            node = GoalNode(id="g_mp_a", description="Crash after intent_started")
            tw.persistent.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=node.id, node_data=node.model_dump())], author="seed")
            orig_commit = tw.brain.commit_operations
            def _crash_before_dest(*args, **kwargs):
                sp.close()
                sb.close()
                os._exit(42)
            tw.brain.commit_operations = _crash_before_dest
            tw.demote("g_mp_a", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
            """
        )
        proc_a = subprocess.run([sys.executable, "-c", script_a], capture_output=True, text=True)
        assert proc_a.returncode == 42
        sp_a = SQLiteEventStore(p_db_a)
        sb_a = SQLiteEventStore(b_db_a)
        try:
            tw_a = TieredWorkspace(persistent_store=sp_a, brain_store=sb_a)
            assert tw_a.persistent.get_node("g_mp_a") is not None
            assert tw_a.brain.get_node("g_mp_a") is None
            assert len(tw_a.pending_transfers) == 1
            assert tw_a.reconcile_pending_transfers() == 1
            assert tw_a.persistent.get_node("g_mp_a") is not None
            assert not tw_a.pending_transfers and not tw_a.unresolved_transfers
        finally:
            sp_a.close()
            sb_a.close()

        # Scenario B: Process 1 commits dest + dest_committed ledger and crashes via os._exit(43) before source removal
        p_db_b = tmp_path / "mp_p_b.db"
        b_db_b = tmp_path / "mp_b_b.db"
        script_b = textwrap.dedent(
            f"""
            import os
            from hbllm.hcir.graph import GoalNode
            from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
            from hbllm.hcir.transactions import TransactionOp, TransactionOperation
            from hbllm.hcir.workspace_tiers import TieredWorkspace, WorkspaceTier

            sp = SQLiteEventStore({str(p_db_b)!r})
            sb = SQLiteEventStore({str(b_db_b)!r})
            tw = TieredWorkspace(persistent_store=sp, brain_store=sb)
            node = GoalNode(id="g_mp_b", description="Crash after dest_committed")
            tw.persistent.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=node.id, node_data=node.model_dump())], author="seed")
            def _crash_before_src_remove(*args, **kwargs):
                sp.close()
                sb.close()
                os._exit(43)
            tw.persistent.commit_operations = _crash_before_src_remove
            tw.demote("g_mp_b", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
            """
        )
        proc_b = subprocess.run([sys.executable, "-c", script_b], capture_output=True, text=True)
        assert proc_b.returncode == 43
        sp_b = SQLiteEventStore(p_db_b)
        sb_b = SQLiteEventStore(b_db_b)
        try:
            tw_b = TieredWorkspace(persistent_store=sp_b, brain_store=sb_b)
            assert tw_b.persistent.get_node("g_mp_b") is not None
            assert tw_b.brain.get_node("g_mp_b") is not None
            assert len(tw_b.pending_transfers) == 1
            assert tw_b.reconcile_pending_transfers() == 1
            assert tw_b.persistent.get_node("g_mp_b") is None
            assert tw_b.brain.get_node("g_mp_b") is not None
            assert not tw_b.pending_transfers and not tw_b.unresolved_transfers
        finally:
            sp_b.close()
            sb_b.close()

        # Scenario C: Process 1 crashes after dest_committed, Process 2 performs concurrent same-content overwrite on dest,
        # then Recovery Process 3 MUST detect superseding write and preserve valid source
        p_db_c = tmp_path / "mp_p_c.db"
        b_db_c = tmp_path / "mp_b_c.db"
        script_c1 = (
            script_b.replace("mp_p_b.db", "mp_p_c.db")
            .replace("mp_b_b.db", "mp_b_c.db")
            .replace("g_mp_b", "g_mp_c")
        )
        proc_c1 = subprocess.run([sys.executable, "-c", script_c1], capture_output=True, text=True)
        assert proc_c1.returncode == 43
        script_c2 = textwrap.dedent(
            f"""
            from hbllm.hcir.graph import GoalNode
            from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
            from hbllm.hcir.transactions import TransactionOp, TransactionOperation
            from hbllm.hcir.workspace_tiers import TieredWorkspace

            sp = SQLiteEventStore({str(p_db_c)!r})
            sb = SQLiteEventStore({str(b_db_c)!r})
            tw2 = TieredWorkspace(persistent_store=sp, brain_store=sb)
            node = GoalNode(id="g_mp_c", description="Crash after dest_committed")
            tx2 = tw2.brain.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=node.id, node_data=node.model_dump())], author="concurrent_writer")
            assert tx2.is_committed
            sp.close()
            sb.close()
            """
        )
        proc_c2 = subprocess.run([sys.executable, "-c", script_c2], capture_output=True, text=True)
        assert proc_c2.returncode == 0, proc_c2.stderr
        sp_c = SQLiteEventStore(p_db_c)
        sb_c = SQLiteEventStore(b_db_c)
        try:
            tw_c = TieredWorkspace(persistent_store=sp_c, brain_store=sb_c)
            assert tw_c.reconcile_pending_transfers() == 0
            assert tw_c.persistent.get_node("g_mp_c") is not None
            assert any(
                u.node_id == "g_mp_c" and u.reason == "reconcile_dest_missing_or_diverged"
                for u in tw_c.unresolved_transfers
            )
        finally:
            sp_c.close()
            sb_c.close()


class TestCrossTierQueryBoundariesLA03:
    """LA-03 regression tests for tiers=[], global limits, dedup precedence, and truncation."""

    def test_la03_empty_tiers_vs_none_and_global_limit_dedup(self) -> None:
        tiered = TieredWorkspace()
        # Same ID in persistent and brain (persistent has precedence)
        _seed_node(tiered.persistent, GoalNode(id="g1", description="Persistent g1"))
        _seed_node(tiered.brain, GoalNode(id="g1", description="Brain g1"))
        _seed_node(tiered.brain, GoalNode(id="g2", description="Brain g2"))
        f1 = tiered.create_task_frame("frame1")
        _seed_node(f1.workspace, GoalNode(id="g2", description="Working1 g2"))
        _seed_node(f1.workspace, GoalNode(id="g3", description="Working1 g3"))
        f2 = tiered.create_task_frame("frame2")
        _seed_node(f2.workspace, GoalNode(id="g4", description="Working2 g4"))

        query_all = GraphQuery(node_type=HCIRNodeType.GOAL, limit=10)
        empty_res = tiered.query_across_tiers(query_all, tiers=[])
        assert empty_res.nodes == []
        assert empty_res.total_matches == 0
        assert empty_res.truncated is False

        # Negative limit raises
        q_bad = GraphQuery(node_type=HCIRNodeType.GOAL)
        q_bad.limit = -1
        with pytest.raises(ValueError, match="non-negative"):
            tiered.query_across_tiers(q_bad)

        # Global limit=0 returns 0 nodes with truncated=True when matches exist
        zero_res = tiered.query_across_tiers(GraphQuery(node_type=HCIRNodeType.GOAL, limit=0))
        assert zero_res.nodes == []
        assert zero_res.total_matches == 0
        assert zero_res.truncated is True

        # Global limit=1 across 2 populated tiers must return at most 1 node with truncated=True
        lim1 = tiered.query_across_tiers(
            GraphQuery(node_type=HCIRNodeType.GOAL, limit=1),
            tiers=[WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN],
        )
        assert len(lim1.nodes) == 1
        assert lim1.total_matches == 1
        assert lim1.truncated is True
        assert getattr(lim1.nodes[0], "description", None) == "Persistent g1"

        # Overlapping IDs across tiers & working frames must NOT cause underfill for limit=3
        lim3 = tiered.query_across_tiers(GraphQuery(node_type=HCIRNodeType.GOAL, limit=3))
        assert [n.id for n in lim3.nodes] == ["g1", "g2", "g3"]
        assert lim3.total_matches == 3
        assert lim3.truncated is True
        assert getattr(lim3.nodes[1], "description", None) == "Brain g2"

        # Exact capacity (4 unique nodes across tiers) is NOT marked truncated
        lim4 = tiered.query_across_tiers(GraphQuery(node_type=HCIRNodeType.GOAL, limit=4))
        assert [n.id for n in lim4.nodes] == ["g1", "g2", "g3", "g4"]
        assert lim4.total_matches == 4
        assert lim4.truncated is False


class TestLA02DestinationWriteFenceLifetime:
    """Acceptance tests proving destination write_fence stays held until source durable commit."""

    @pytest.mark.parametrize("mode", ["demote", "reconcile"])
    def test_la02_post_precondition_dest_writer_fenced_until_source_commit(
        self, tmp_path: Path, mode: str
    ) -> None:
        import contextlib
        import subprocess
        import sys
        import textwrap
        import threading
        import time

        from hbllm.hcir.stores import EventType
        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
        from hbllm.hcir.tier_transfer import _node_state_digest

        p_db = tmp_path / f"fence_{mode}_src.db"
        b_db = tmp_path / f"fence_{mode}_dest.db"
        sp = SQLiteEventStore(p_db)
        sb = SQLiteEventStore(b_db)
        try:
            tw = TieredWorkspace(persistent_store=sp, brain_store=sb)
            nid = f"g_fence_{mode}"
            node = GoalNode(id=nid, description="Protected across commit boundary")
            _seed_node(tw.persistent, node)
            if mode == "reconcile":
                tx_d = tw.brain.commit_operations(
                    [
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=node.id,
                            node_data=node.model_dump(),
                        )
                    ],
                    author="demotion:test",
                    metadata={"tier_transfer": "demote", "transfer_id": f"xfer_fence_{mode}"},
                )
                assert tx_d.is_committed
                tw.persistent.snapshot_manager.record_kernel_event(
                    EventType.TRANSACTION_COMMITTED,
                    {
                        "tier_transfer_ledger": True,
                        "transfer_id": f"xfer_fence_{mode}",
                        "phase": "dest_committed",
                        "node_id": nid,
                        "from_tier": str(WorkspaceTier.PERSISTENT),
                        "to_tier": str(WorkspaceTier.BRAIN),
                        "src_digest": _node_state_digest(node),
                        "dest_tx_id": str(tx_d.id),
                        "dest_after_version": 1,
                    },
                    author="test",
                )
                sp.close()
                sb.close()
                sp = SQLiteEventStore(p_db)
                sb = SQLiteEventStore(b_db)
                tw = TieredWorkspace(persistent_store=sp, brain_store=sb)

            # Hook AFTER storage_precondition returns and BEFORE source _apply_operations/commit
            tm = tw.persistent.transaction_manager
            orig_apply = tm._apply_operations
            orig_src_commit = tw.persistent.commit_operations
            post_precond_hit = threading.Event()
            probe_done = threading.Event()

            waiter_ready_flag = tmp_path / f"waiter_ready_{mode}.flag"
            go_b_flag = tmp_path / f"go_b_{mode}.flag"
            b_entering_flag = tmp_path / f"b_entering_{mode}.flag"
            waiter_script = textwrap.dedent(
                f"""
                import time
                from pathlib import Path
                from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
                from hbllm.hcir.transactions import TransactionOp, TransactionOperation
                from hbllm.hcir.workspace import HCIRWorkspaceState

                sb_w = SQLiteEventStore({str(b_db)!r})
                try:
                    ws_w = HCIRWorkspaceState(event_store=sb_w)
                    assert ws_w.get_node({nid!r}) is not None
                    Path({str(waiter_ready_flag)!r}).write_text("ready")
                    deadline = time.monotonic() + 15.0
                    while not Path({str(go_b_flag)!r}).exists():
                        if time.monotonic() > deadline:
                            raise TimeoutError("go_b_flag timeout")
                        time.sleep(0.01)
                    Path({str(b_entering_flag)!r}).write_text("entering")
                    tx_w = ws_w.commit_operations(
                        [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id={nid!r})],
                        author="ordinary_dest_waiter",
                    )
                    assert tx_w.is_committed
                finally:
                    sb_w.close()
                """
            )
            probe_script = textwrap.dedent(
                f"""
                import sqlite3
                conn = sqlite3.connect({str(b_db)!r}, timeout=0.05)
                conn.execute("PRAGMA busy_timeout=50")
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    raise SystemExit(10)  # Must NOT acquire write lock while fence is active
                except sqlite3.OperationalError:
                    raise SystemExit(0)
                finally:
                    conn.close()
                """
            )

            waiter_proc = subprocess.Popen(
                [sys.executable, "-c", waiter_script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            def _wait_b_ready_before_src_commit(
                ops: list[TransactionOperation], **kwargs: Any
            ) -> HCIRTransaction:
                if any(op.op == TransactionOp.REMOVE_NODE for op in ops):
                    dl = time.monotonic() + 15.0
                    while not waiter_ready_flag.exists():
                        if time.monotonic() > dl:
                            raise TimeoutError("waiter_ready_flag timeout before source commit")
                        if waiter_proc.poll() is not None:
                            out, err = waiter_proc.communicate(timeout=5)
                            raise RuntimeError(f"waiter exited early: {err or out}")
                        time.sleep(0.01)
                return orig_src_commit(ops, **kwargs)

            def _pause_after_precond_before_apply(*args: Any, **kwargs: Any) -> Any:
                res = orig_apply(*args, **kwargs)
                post_precond_hit.set()
                assert probe_done.wait(timeout=20.0)
                return res

            if mode == "demote":
                # For demote, B must launch AFTER dest_committed exists in D; start waiter before src REMOVE_NODE!
                waiter_proc.kill()
                waiter_proc.wait(timeout=5)

                def _launch_b_before_src_commit(
                    ops: list[TransactionOperation], **kwargs: Any
                ) -> HCIRTransaction:
                    nonlocal waiter_proc
                    if any(op.op == TransactionOp.REMOVE_NODE for op in ops):
                        waiter_proc = subprocess.Popen(
                            [sys.executable, "-c", waiter_script],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            text=True,
                        )
                        dl = time.monotonic() + 15.0
                        while not waiter_ready_flag.exists():
                            if time.monotonic() > dl:
                                raise TimeoutError("waiter_ready_flag timeout before source commit")
                            if waiter_proc.poll() is not None:
                                out, err = waiter_proc.communicate(timeout=5)
                                raise RuntimeError(f"waiter exited early: {err or out}")
                            time.sleep(0.01)
                    return orig_src_commit(ops, **kwargs)

                tw.persistent.commit_operations = _launch_b_before_src_commit  # type: ignore[method-assign]
            else:
                tw.persistent.commit_operations = _wait_b_ready_before_src_commit  # type: ignore[method-assign]
            tm._apply_operations = _pause_after_precond_before_apply  # type: ignore[method-assign]

            probe_errs: list[str] = []

            def _coordinator() -> None:
                try:
                    assert post_precond_hit.wait(timeout=15.0)
                    # 1. Non-blocking probe MUST fail immediately because A still holds D's write_fence
                    probe = subprocess.run(
                        [sys.executable, "-c", probe_script],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    if probe.returncode != 0:
                        probe_errs.append(
                            f"Expected D write_fence locked after precondition, rc={probe.returncode} err={probe.stderr}"
                        )
                    # 2. Unleash blocking ordinary writer B against D; confirm B starts commit and waits
                    go_b_flag.write_text("go")
                    deadline = time.monotonic() + 10.0
                    while not b_entering_flag.exists():
                        if time.monotonic() > deadline:
                            probe_errs.append("b_entering_flag timeout")
                            break
                        time.sleep(0.01)
                    # Re-probe while B is trying to commit: D write lock stays held by A
                    probe2 = subprocess.run(
                        [sys.executable, "-c", probe_script],
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    if probe2.returncode != 0:
                        probe_errs.append(
                            f"Expected D write_fence still locked while B waits, rc={probe2.returncode}"
                        )
                    if waiter_proc.poll() is not None:
                        probe_errs.append(
                            f"Ordinary dest writer B exited before source commit released fence: rc={waiter_proc.returncode}"
                        )
                except BaseException as exc:
                    probe_errs.append(f"coordinator exception: {exc!r}")
                finally:
                    probe_done.set()

            coord = threading.Thread(target=_coordinator, daemon=True)
            coord.start()
            if mode == "demote":
                assert tw.demote(nid, WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN) is True
            else:
                assert tw.reconcile_pending_transfers() == 1
            coord.join(timeout=20.0)
            assert not probe_errs, probe_errs
            assert waiter_proc is not None
            out, err = waiter_proc.communicate(timeout=20)
            assert waiter_proc.returncode == 0, err

            sp.close()
            sb.close()
            sp_re = SQLiteEventStore(p_db)
            sb_re = SQLiteEventStore(b_db)
            try:
                assert sp_re.verify_chain_integrity() is True
                assert sb_re.verify_chain_integrity() is True
                tw_re = TieredWorkspace(persistent_store=sp_re, brain_store=sb_re)
                assert tw_re.persistent.get_node(nid) is None
                # Terminal "committed" recorded in source ledger because transfer committed while D stayed fenced
                committed_ledger = [
                    ev
                    for ev in sp_re.get_events(event_types=[EventType.TRANSACTION_COMMITTED])
                    if isinstance(ev.data, dict)
                    and ev.data.get("tier_transfer_ledger")
                    and ev.data.get("phase") == "committed"
                    and ev.data.get("node_id") == nid
                ]
                assert committed_ledger
                # B's deletion ran strictly AFTER the destination copy commit in D
                dest_events = sb_re.get_events()
                add_seqs = [
                    e.sequence
                    for e in dest_events
                    if e.event_type in (EventType.NODE_ADDED, EventType.NODE_MODIFIED)
                    and e.data.get("node_id") == nid
                ]
                del_seqs = [
                    e.sequence
                    for e in dest_events
                    if e.event_type == EventType.NODE_REMOVED and e.data.get("node_id") == nid
                ]
                assert add_seqs and del_seqs and max(del_seqs) > max(add_seqs)
            finally:
                sp_re.close()
                sb_re.close()
        finally:
            with contextlib.suppress(Exception):
                sp.close()
                sb.close()

    def test_la02_reconcile_source_failure_dest_lock_timeout_and_interruption(
        self, tmp_path: Path
    ) -> None:
        import contextlib
        import sqlite3
        import subprocess
        import sys
        import textwrap
        import time

        from hbllm.hcir.stores import EventType
        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
        from hbllm.hcir.tier_transfer import _node_state_digest

        def _seed_pending_dest_committed(p_db: Path, b_db: Path, nid: str, tid: str) -> None:
            sp = SQLiteEventStore(p_db)
            sb = SQLiteEventStore(b_db)
            try:
                tw = TieredWorkspace(persistent_store=sp, brain_store=sb)
                node = GoalNode(id=nid, description=f"Pending {nid}")
                _seed_node(tw.persistent, node)
                tx_d = tw.brain.commit_operations(
                    [
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=node.id,
                            node_data=node.model_dump(),
                        )
                    ],
                    author="demotion:test",
                    metadata={"tier_transfer": "demote", "transfer_id": tid},
                )
                assert tx_d.is_committed
                tw.persistent.snapshot_manager.record_kernel_event(
                    EventType.TRANSACTION_COMMITTED,
                    {
                        "tier_transfer_ledger": True,
                        "transfer_id": tid,
                        "phase": "dest_committed",
                        "node_id": nid,
                        "from_tier": str(WorkspaceTier.PERSISTENT),
                        "to_tier": str(WorkspaceTier.BRAIN),
                        "src_digest": _node_state_digest(node),
                        "dest_tx_id": str(tx_d.id),
                        "dest_after_version": 1,
                    },
                    author="test",
                )
            finally:
                sp.close()
                sb.close()

        # 1. Source commit failure inside reconcile -> no terminal commit, source retained, locks released, retry succeeds
        p1, b1 = tmp_path / "rec_src_fail_p.db", tmp_path / "rec_src_fail_b.db"
        _seed_pending_dest_committed(p1, b1, "g_rec_src_fail", "xfer_rec_src_fail")
        sp1, sb1 = SQLiteEventStore(p1), SQLiteEventStore(b1)
        try:
            tw1 = TieredWorkspace(persistent_store=sp1, brain_store=sb1)
            tm1 = tw1.persistent.transaction_manager
            orig_apply1 = tm1._apply_operations

            def _fail_apply(*args: Any, **kwargs: Any) -> Any:
                raise sqlite3.OperationalError("injected source commit failure")

            tm1._apply_operations = _fail_apply  # type: ignore[method-assign]
            assert tw1.reconcile_pending_transfers() == 0
            assert tw1.persistent.get_node("g_rec_src_fail") is not None
            assert any(i.transfer_id == "xfer_rec_src_fail" for i in tw1.pending_transfers)
            assert not [
                ev
                for ev in sp1.get_events(event_types=[EventType.TRANSACTION_COMMITTED])
                if isinstance(ev.data, dict)
                and ev.data.get("tier_transfer_ledger")
                and ev.data.get("phase") == "committed"
            ]
            # Verify neither S nor D lock leaked (another writer/fence succeeds immediately)
            with sb1.write_fence():
                pass
            tm1._apply_operations = orig_apply1  # type: ignore[method-assign]
            assert tw1.reconcile_pending_transfers() == 1
            assert tw1.persistent.get_node("g_rec_src_fail") is None
            assert tw1.brain.get_node("g_rec_src_fail") is not None
        finally:
            sp1.close()
            sb1.close()

        # 2. Destination lock timeout during reconcile -> abort before source delete, no leaked locks, retry recovers
        p2, b2 = tmp_path / "rec_dest_to_p.db", tmp_path / "rec_dest_to_b.db"
        _seed_pending_dest_committed(p2, b2, "g_rec_dest_to", "xfer_rec_dest_to")
        lock_held = tmp_path / "dest_locked.flag"
        lock_release = tmp_path / "dest_release.flag"
        blocker_script = textwrap.dedent(
            f"""
            import sqlite3, time
            from pathlib import Path
            conn = sqlite3.connect({str(b2)!r}, timeout=5.0)
            conn.execute("BEGIN IMMEDIATE")
            Path({str(lock_held)!r}).write_text("locked")
            deadline = time.monotonic() + 20.0
            while not Path({str(lock_release)!r}).exists() and time.monotonic() < deadline:
                time.sleep(0.02)
            conn.rollback()
            conn.close()
            """
        )
        blocker = subprocess.Popen(
            [sys.executable, "-c", blocker_script],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        sp2 = SQLiteEventStore(p2)
        sb2 = SQLiteEventStore(b2)
        try:
            deadline = time.monotonic() + 10.0
            while not lock_held.exists():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            sb2._conn.execute("PRAGMA busy_timeout=50")
            tw2 = TieredWorkspace(persistent_store=sp2, brain_store=sb2)
            assert tw2.reconcile_pending_transfers() == 0
            assert tw2.persistent.get_node("g_rec_dest_to") is not None
            assert any(i.transfer_id == "xfer_rec_dest_to" for i in tw2.pending_transfers)
            assert sp2._batch_depth == 0 and not sp2._conn.in_transaction
        finally:
            lock_release.write_text("go")
            blocker.communicate(timeout=15)
            sp2.close()
            sb2.close()

        sp2_retry, sb2_retry = SQLiteEventStore(p2), SQLiteEventStore(b2)
        try:
            tw2_r = TieredWorkspace(persistent_store=sp2_retry, brain_store=sb2_retry)
            assert tw2_r.reconcile_pending_transfers() == 1
            assert tw2_r.persistent.get_node("g_rec_dest_to") is None
            assert tw2_r.brain.get_node("g_rec_dest_to") is not None
        finally:
            sp2_retry.close()
            sb2_retry.close()

        # 3. Real OS process interruption mid-reconcile after precondition -> safe recovery without duplicate/lost state
        p3, b3 = tmp_path / "rec_intr_p.db", tmp_path / "rec_intr_b.db"
        _seed_pending_dest_committed(p3, b3, "g_rec_intr", "xfer_rec_intr")
        intr_script = textwrap.dedent(
            f"""
            import os
            from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
            from hbllm.hcir.workspace_tiers import TieredWorkspace

            sp = SQLiteEventStore({str(p3)!r})
            sb = SQLiteEventStore({str(b3)!r})
            tw = TieredWorkspace(persistent_store=sp, brain_store=sb)
            tm = tw.persistent.transaction_manager
            orig_apply = tm._apply_operations
            def _interrupt_after_apply(*args, **kwargs):
                orig_apply(*args, **kwargs)
                os._exit(44)
            tm._apply_operations = _interrupt_after_apply
            tw.reconcile_pending_transfers()
            """
        )
        intr_proc = subprocess.run(
            [sys.executable, "-c", intr_script], capture_output=True, text=True
        )
        assert intr_proc.returncode == 44
        sp3, sb3 = SQLiteEventStore(p3), SQLiteEventStore(b3)
        try:
            assert sp3.verify_chain_integrity() is True
            assert sb3.verify_chain_integrity() is True
            tw3 = TieredWorkspace(persistent_store=sp3, brain_store=sb3)
            assert tw3.persistent.get_node("g_rec_intr") is not None
            assert tw3.brain.get_node("g_rec_intr") is not None
            assert any(i.transfer_id == "xfer_rec_intr" for i in tw3.pending_transfers)
            assert tw3.reconcile_pending_transfers() == 1
            assert tw3.persistent.get_node("g_rec_intr") is None
            assert tw3.brain.get_node("g_rec_intr") is not None
        finally:
            with contextlib.suppress(Exception):
                sp3.close()
                sb3.close()

    def test_la02_concurrent_opposite_store_transfers_no_deadlock_and_aliased_fail_closed(
        self, tmp_path: Path
    ) -> None:
        import contextlib
        import threading

        from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore

        # 1. Aliased distinct SQLiteEventStore instances pointing to same DB file fail closed pre-mutation
        shared_db = tmp_path / "aliased.db"
        s_alias_1 = SQLiteEventStore(shared_db)
        s_alias_2 = SQLiteEventStore(shared_db)
        try:
            tw_alias = TieredWorkspace(persistent_store=s_alias_1, brain_store=s_alias_2)
            node = GoalNode(id="g_alias", description="Must stay intact")
            _seed_node(tw_alias.persistent, node)
            seq_before = s_alias_1.latest_sequence()
            with pytest.raises(RuntimeError, match="alias"):
                tw_alias.demote("g_alias", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
            assert s_alias_1.latest_sequence() == seq_before
            assert tw_alias.persistent.get_node("g_alias") is not None
        finally:
            s_alias_1.close()
            s_alias_2.close()

        # 2. Opposite-direction concurrent transfers (A->B and B->A) must acquire locks in canonical DB-path order
        db_a = tmp_path / "alpha.db"
        db_b = tmp_path / "zeta.db"
        sa_seed, sb_seed = SQLiteEventStore(db_a), SQLiteEventStore(db_b)
        try:
            tw_seed_a = TieredWorkspace(persistent_store=sa_seed)
            tw_seed_b = TieredWorkspace(persistent_store=sb_seed)
            for idx in range(4):
                _seed_node(
                    tw_seed_a.persistent, GoalNode(id=f"ab_{idx}", description=f"A->B {idx}")
                )
                _seed_node(
                    tw_seed_b.persistent, GoalNode(id=f"ba_{idx}", description=f"B->A {idx}")
                )
        finally:
            sa_seed.close()
            sb_seed.close()

        barrier = threading.Barrier(2)
        errs: list[BaseException] = []

        def _run_ab() -> None:
            sa_t, sb_t = SQLiteEventStore(db_a), SQLiteEventStore(db_b)
            try:
                tw_ab = TieredWorkspace(persistent_store=sa_t, brain_store=sb_t)
                barrier.wait(timeout=5.0)
                for idx in range(4):
                    assert tw_ab.demote(f"ab_{idx}", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
            except BaseException as exc:
                errs.append(exc)
            finally:
                with contextlib.suppress(Exception):
                    sa_t.close()
                    sb_t.close()

        def _run_ba() -> None:
            sb_t, sa_t = SQLiteEventStore(db_b), SQLiteEventStore(db_a)
            try:
                tw_ba = TieredWorkspace(persistent_store=sb_t, brain_store=sa_t)
                barrier.wait(timeout=5.0)
                for idx in range(4):
                    assert tw_ba.demote(f"ba_{idx}", WorkspaceTier.PERSISTENT, WorkspaceTier.BRAIN)
            except BaseException as exc:
                errs.append(exc)
            finally:
                with contextlib.suppress(Exception):
                    sb_t.close()
                    sa_t.close()

        t1 = threading.Thread(target=_run_ab, daemon=True)
        t2 = threading.Thread(target=_run_ba, daemon=True)
        t1.start()
        t2.start()
        t1.join(timeout=20.0)
        t2.join(timeout=20.0)
        assert not t1.is_alive() and not t2.is_alive()
        assert not errs, errs
        sa_chk, sb_chk = SQLiteEventStore(db_a), SQLiteEventStore(db_b)
        try:
            assert sa_chk.verify_chain_integrity() is True
            assert sb_chk.verify_chain_integrity() is True
            tw_chk = TieredWorkspace(persistent_store=sa_chk, brain_store=sb_chk)
            for idx in range(4):
                assert tw_chk.persistent.get_node(f"ab_{idx}") is None
                assert tw_chk.brain.get_node(f"ab_{idx}") is not None
                assert tw_chk.brain.get_node(f"ba_{idx}") is None
                assert tw_chk.persistent.get_node(f"ba_{idx}") is not None
        finally:
            sa_chk.close()
            sb_chk.close()
