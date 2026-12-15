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

        # 3. Unresolved transfer & interrupted 'dest_committed' intent survive restart via persistent store
        from hbllm.hcir.workspace_tiers import _node_state_digest

        tiered_crash = TieredWorkspace(persistent_store=store)
        rec_node = GoalNode(id="g_rec", description="Interrupted demote")
        _seed_node(tiered_crash.persistent, rec_node)
        _seed_node(tiered_crash.brain, rec_node)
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
                "dest_tx_id": "tx_crash_dest",
                "dest_after_version": 0,
            },
            author="test",
        )
        tiered_restarted = TieredWorkspace(persistent_store=store)
        assert any(p.transfer_id == "xfer_restart_1" for p in tiered_restarted.pending_transfers)
        # Re-hydrate persistent & brain nodes as in durable snapshot restore and reconcile
        _seed_node(tiered_restarted.persistent, rec_node)
        _seed_node(tiered_restarted.brain, rec_node)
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
        t_b = TieredWorkspace(persistent_store=store_b)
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
