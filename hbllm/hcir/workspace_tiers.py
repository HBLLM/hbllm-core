"""
Tiered Workspace — 4-tier cognitive state hierarchy with task frames.

Separates transient reasoning from persistent knowledge:

    Working Workspace   →  Task frames — ephemeral scratch per goal
    Brain Workspace     →  Session-level cognitive state
    Persistent Workspace →  Long-term memory graph (forever)
    Meta Workspace      →  Cognitive performance & self-model

Each tier has different lifetime, eviction, and promotion semantics.
Task frames within the working tier preserve scratch reasoning across
conversational turns without flushing per-query.

Usage::

    tiered = TieredWorkspace()
    frame = tiered.create_task_frame("goal_123")
    frame.workspace.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=GoalNode(...))])
    tiered.close_task_frame(frame.frame_id, reason="completed")
    tiered.promote("node_xyz", WorkspaceTier.WORKING, WorkspaceTier.PERSISTENT)
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal

from pydantic import BaseModel, Field

from hbllm.hcir.graph import (
    GoalNode,
    HCIREdge,
    HCIRNode,
    HCIRNodeType,
    NodeLifecycle,
    SkillNode,
)
from hbllm.hcir.query import GraphQuery, QueryResult
from hbllm.hcir.snapshot import Snapshot
from hbllm.hcir.stores import EventType, IEventStore, InMemoryEventStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import BranchMode, SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Workspace Tier
# ═══════════════════════════════════════════════════════════════════════════


from hbllm.hcir.tier_types import WorkspaceTier

__all_tier__ = WorkspaceTier  # re-export (canonical home: hbllm.hcir.tier_types)

_TIER_RANK: dict[WorkspaceTier, int] = {
    WorkspaceTier.WORKING: 0,
    WorkspaceTier.BRAIN: 1,
    WorkspaceTier.PERSISTENT: 2,
    WorkspaceTier.META: 3,
}


def _node_state_digest(node: Any) -> str:
    """Compute canonical SHA-256 digest of an HCIR node snapshot for CAS verification."""
    payload = node.model_dump(mode="json") if hasattr(node, "model_dump") else dict(node)
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _is_durable_event_store(store: IEventStore | None) -> bool:
    """Return True only when ``store`` is backed by a non-volatile event log."""
    return store is not None and not isinstance(store, InMemoryEventStore)


def _store_touched_node_after(
    store: IEventStore | None,
    node_id: str,
    *,
    after_seq: int,
    exclude_transfer_id: str = "",
) -> bool:
    """Detect whether an external commit mutated ``node_id`` in ``store`` after ``after_seq``."""
    if store is None:
        return False
    try:
        events = store.get_events(
            from_sequence=max(0, after_seq + 1),
            event_types=[
                EventType.NODE_ADDED,
                EventType.NODE_MODIFIED,
                EventType.NODE_REMOVED,
                EventType.TRANSACTION_COMMITTED,
            ],
        )
    except Exception:
        return True  # Fail closed if concurrent writes cannot be ruled out
    for ev in events:
        data = ev.data if isinstance(ev.data, dict) else {}
        if ev.event_type in (
            EventType.NODE_ADDED,
            EventType.NODE_MODIFIED,
            EventType.NODE_REMOVED,
        ):
            if str(data.get("node_id", "")) == node_id:
                return True
        elif ev.event_type == EventType.TRANSACTION_COMMITTED:
            meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
            ev_xfer = str(meta.get("transfer_id", "") or data.get("transfer_id", "") or "")
            if data.get("tier_transfer_ledger"):
                if exclude_transfer_id and ev_xfer == exclude_transfer_id:
                    continue
                if (
                    str(data.get("node_id", "")) == node_id
                    and str(data.get("phase", "")) == "dest_committed"
                ):
                    return True
                continue
            if exclude_transfer_id and ev_xfer == exclude_transfer_id:
                continue
            node_ids = data.get("node_ids")
            if isinstance(node_ids, (list, tuple, set)) and node_id in node_ids:
                return True
            ops = data.get("operations") or ()
            if any(isinstance(op, dict) and str(op.get("node_id", "")) == node_id for op in ops):
                return True
    return False


@contextmanager
def _acquire_tier_locks(*workspaces: HCIRWorkspaceState) -> Iterator[None]:
    """Acquire transaction manager locks (and cross-process store locks when file-backed) in canonical order."""
    seen: set[int] = set()
    ordered_locks: list[Any] = []
    candidates: list[Any] = []
    db_paths: set[str] = set()
    for ws in workspaces:
        tm = ws.transaction_manager
        lock = getattr(tm, "_lock", None)
        if lock is not None and id(lock) not in seen:
            seen.add(id(lock))
            candidates.append(lock)
        store = ws.event_store
        raw_db = getattr(store, "_db_path", None) or getattr(store, "db_path", None)
        if raw_db is not None:
            db_paths.add(str(raw_db))
    candidates.sort(key=id)
    for lock in candidates:
        lock.acquire()
        ordered_locks.append(lock)

    flock_fds: list[int] = []
    try:
        if db_paths:
            import os as _os

            try:
                import fcntl as _fcntl
            except ImportError:
                _fcntl = None  # type: ignore[assignment]
            if _fcntl is not None:
                for dbp in sorted(db_paths):
                    lck_path = f"{dbp}.tier_xfer.lock"
                    fd = _os.open(lck_path, _os.O_CREAT | _os.O_RDWR, 0o600)
                    try:
                        _fcntl.flock(fd, _fcntl.LOCK_EX)
                    except Exception:
                        _os.close(fd)
                        raise
                    flock_fds.append(fd)
        yield
    finally:
        if flock_fds:
            import os as _os

            try:
                import fcntl as _fcntl
            except ImportError:
                _fcntl = None  # type: ignore[assignment]
            for fd in reversed(flock_fds):
                try:
                    if _fcntl is not None:
                        _fcntl.flock(fd, _fcntl.LOCK_UN)
                finally:
                    _os.close(fd)
        for lock in reversed(ordered_locks):
            lock.release()


@dataclass(frozen=True)
class UnresolvedTierTransfer:
    """Record of a cross-tier move whose partial failure or conflict requires recovery."""

    node_id: str
    from_tier: WorkspaceTier
    to_tier: WorkspaceTier
    dest_tx_id: str
    dest_before_version: int
    dest_after_version: int
    had_previous_dest: bool
    reason: str
    timestamp: float
    transfer_id: str = ""
    src_digest: str = ""


@dataclass(frozen=True)
class TierTransferIntent:
    """Recoverable in-flight cross-tier move reconstructed from the durable event ledger."""

    transfer_id: str
    node_id: str
    from_tier: WorkspaceTier
    to_tier: WorkspaceTier
    phase: str
    src_digest: str
    dest_tx_id: str = ""
    dest_before_version: int = 0
    dest_after_version: int = 0
    dest_before_dump: dict[str, Any] | None = None
    dest_before_edges: tuple[dict[str, Any], ...] = ()
    had_previous_dest: bool = False
    timestamp: float = 0.0
    src_seq: int = 0


def _is_protected_system_prior(node: Any) -> bool:
    """Return True if *node* is an immutable system/innate prior exempt from user eviction."""
    if getattr(getattr(node, "scope", None), "security_level", None) == SecurityLevel.SYSTEM:
        return True
    tags = getattr(node, "tags", None) or ()
    return "core_prior" in tags


@dataclass(frozen=True)
class TierRetentionPolicy:
    """Declarative retention, decay, node-budget, and compaction policy for a tier."""

    tier: WorkspaceTier
    max_nodes: int
    max_nodes_per_world: int
    half_life_seconds: float
    max_events: int
    retention_scope: Literal["episode_local", "context_local", "lifelong"] = "context_local"


DEFAULT_TIER_POLICIES: dict[WorkspaceTier, TierRetentionPolicy] = {
    WorkspaceTier.WORKING: TierRetentionPolicy(
        tier=WorkspaceTier.WORKING,
        max_nodes=512,
        max_nodes_per_world=256,
        half_life_seconds=900.0,
        max_events=1000,
        retention_scope="episode_local",
    ),
    WorkspaceTier.BRAIN: TierRetentionPolicy(
        tier=WorkspaceTier.BRAIN,
        max_nodes=2000,
        max_nodes_per_world=512,
        half_life_seconds=3600.0,
        max_events=2000,
        retention_scope="context_local",
    ),
    WorkspaceTier.PERSISTENT: TierRetentionPolicy(
        tier=WorkspaceTier.PERSISTENT,
        max_nodes=5000,
        max_nodes_per_world=1000,
        half_life_seconds=36000.0,
        max_events=2000,
        retention_scope="lifelong",
    ),
    WorkspaceTier.META: TierRetentionPolicy(
        tier=WorkspaceTier.META,
        max_nodes=1000,
        max_nodes_per_world=500,
        half_life_seconds=36000.0,
        max_events=1000,
        retention_scope="lifelong",
    ),
}


# ═══════════════════════════════════════════════════════════════════════════
# Task Frame
# ═══════════════════════════════════════════════════════════════════════════

TaskFrameStatus = Literal["active", "completed", "abandoned", "evicted"]


class TaskFrame:
    """Scoped reasoning context within a conversation.

    A frame ends when:
        - The goal completes
        - The user changes topics
        - The planner abandons it
        - Memory pressure requires eviction

    Each frame has its own workspace for scratch reasoning that
    persists across multiple conversational turns.
    """

    def __init__(
        self,
        goal_id: str,
        frame_id: str | None = None,
        tenant_id: str | None = None,
    ) -> None:
        self.frame_id: str = frame_id or f"frame_{uuid.uuid4().hex[:8]}"
        self.goal_id: str = goal_id
        self.tenant_id: str | None = tenant_id
        self.workspace: HCIRWorkspaceState = HCIRWorkspaceState(
            branch_mode=BranchMode.LIVE,
            branch_name=f"frame_{self.frame_id}",
            tier=WorkspaceTier.WORKING,
            tenant_id=tenant_id,
        )
        self.created_at: float = time.time()
        self.closed_at: float | None = None
        self.status: TaskFrameStatus = "active"

    @property
    def is_active(self) -> bool:
        return self.status == "active"

    @property
    def age_seconds(self) -> float:
        return time.time() - self.created_at

    def close(self, reason: str = "completed") -> None:
        """Close this task frame."""
        if reason in ("completed", "abandoned", "evicted"):
            self.status = reason  # type: ignore[assignment]
        else:
            self.status = "completed"
        self.closed_at = time.time()
        logger.info(
            "TaskFrame %s closed: reason=%s goal=%s age=%.1fs",
            self.frame_id,
            reason,
            self.goal_id,
            self.age_seconds,
        )


# ═══════════════════════════════════════════════════════════════════════════
# Interruption Checkpoint & Goal Stack
# ═══════════════════════════════════════════════════════════════════════════


class InterruptionCheckpoint(BaseModel):
    """Snapshot of a suspended task frame when preempted by an urgent interrupt or higher-priority goal."""

    checkpoint_id: str = Field(default_factory=lambda: f"ckpt_{uuid.uuid4().hex[:8]}")
    parent_goal_id: str
    parent_frame_id: str
    interrupt_goal_id: str
    interrupt_frame_id: str
    target_conditions: list[str] = Field(default_factory=list)
    unsatisfied_conditions: list[str] = Field(default_factory=list)
    in_flight_action: str | None = None
    step_index: int = 0
    timestamp: float = Field(default_factory=time.time)
    context_data: dict[str, Any] = Field(default_factory=dict)


# ═══════════════════════════════════════════════════════════════════════════
# Working Workspace — manages multiple task frames
# ═══════════════════════════════════════════════════════════════════════════


class WorkingFrameCapacityError(RuntimeError):
    """Raised when WorkingWorkspace is at capacity with active frames under reject policy."""

    def __init__(self, max_frames: int, active_frame_ids: Sequence[str]) -> None:
        self.max_frames = max_frames
        self.active_frame_ids = tuple(active_frame_ids)
        super().__init__(
            f"WorkingWorkspace at full capacity ({max_frames}) with {len(self.active_frame_ids)} active frames"
        )


class WorkingWorkspace:
    """Working tier: manages a collection of active task frames and hierarchical goal interruptions.

    Each frame scopes scratch reasoning to a specific goal.
    Frames persist across conversational turns and are closed when
    the goal completes, topics change, or explicit eviction policy permits.
    """

    def __init__(
        self,
        max_frames: int = 10,
        tenant_id: str | None = None,
        *,
        capacity_policy: Literal["reject", "archive_evict", "evict_oldest_active"] = "reject",
        on_evict: Callable[[TaskFrame], None] | None = None,
    ) -> None:
        if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
            raise ValueError(f"max_frames must be int >= 1, got {max_frames!r}")
        if capacity_policy not in ("reject", "archive_evict", "evict_oldest_active"):
            raise ValueError(f"Invalid capacity_policy: {capacity_policy!r}")
        self._frames: dict[str, TaskFrame] = {}
        self._archived_frames: dict[str, TaskFrame] = {}
        self._max_frames = max_frames
        self._tenant_id = tenant_id
        self._capacity_policy = capacity_policy
        self._on_evict = on_evict
        self._interruption_stack: list[InterruptionCheckpoint] = []
        # Set by TieredWorkspace.attach_authorities (WP6.4) — when present, new
        # frames spawn a TransactionManager from this template sharing the
        # kernel verification pipeline and event bus.
        self._tm_template: Any | None = None

    @property
    def archived_frames(self) -> dict[str, TaskFrame]:
        """Return recoverable archived active frames displaced under ``archive_evict`` policy."""
        return dict(self._archived_frames)

    def recover_frame(self, frame_id: str) -> TaskFrame | None:
        """Restore a previously archived frame when capacity is available."""
        archived = self._archived_frames.get(frame_id)
        if archived is None:
            return None
        while len(self._frames) >= self._max_frames:
            if not self._evict_oldest_inactive():
                raise WorkingFrameCapacityError(
                    self._max_frames, [f.frame_id for f in self.active_frames]
                )
        self._archived_frames.pop(frame_id)
        archived.status = "active"
        archived.closed_at = None
        self._frames[archived.frame_id] = archived
        return archived

    @property
    def interruption_stack(self) -> list[InterruptionCheckpoint]:
        """Return the current stack of active interruption checkpoints."""
        return list(self._interruption_stack)

    @property
    def has_active_interruptions(self) -> bool:
        """Check whether there are active interrupted goal checkpoints pending resumption."""
        return len(self._interruption_stack) > 0

    def push_interruption(
        self,
        parent_frame_id: str,
        interrupt_goal_id: str,
        target_conditions: list[str] | None = None,
        unsatisfied_conditions: list[str] | None = None,
        in_flight_action: str | None = None,
        step_index: int = 0,
        context_data: dict[str, Any] | None = None,
    ) -> tuple[TaskFrame, InterruptionCheckpoint]:
        """Suspend an active parent frame, spawn an interrupt frame, and push checkpoint to stack."""
        parent_frame = self._frames.get(parent_frame_id)
        parent_goal = parent_frame.goal_id if parent_frame else "unknown_goal"

        interrupt_frame = self.create_frame(interrupt_goal_id, protected_frame_id=parent_frame_id)

        checkpoint = InterruptionCheckpoint(
            parent_goal_id=parent_goal,
            parent_frame_id=parent_frame_id,
            interrupt_goal_id=interrupt_goal_id,
            interrupt_frame_id=interrupt_frame.frame_id,
            target_conditions=target_conditions or [],
            unsatisfied_conditions=unsatisfied_conditions or [],
            in_flight_action=in_flight_action,
            step_index=step_index,
            context_data=context_data or {},
        )
        self._interruption_stack.append(checkpoint)
        logger.info(
            "Pushed interruption checkpoint %s: parent_goal=%s -> interrupt_goal=%s (stack depth=%d)",
            checkpoint.checkpoint_id,
            parent_goal,
            interrupt_goal_id,
            len(self._interruption_stack),
        )
        return interrupt_frame, checkpoint

    def pop_interruption(
        self,
        interrupt_frame_id: str | None = None,
        reason: str = "completed",
    ) -> InterruptionCheckpoint | None:
        """Close current interrupt frame and restore parent checkpoint from stack."""
        if not self._interruption_stack:
            return None

        if interrupt_frame_id is not None:
            idx = next(
                (
                    i
                    for i, ckpt in enumerate(reversed(self._interruption_stack))
                    if ckpt.interrupt_frame_id == interrupt_frame_id
                ),
                None,
            )
            if idx is not None:
                actual_idx = len(self._interruption_stack) - 1 - idx
                checkpoint = self._interruption_stack.pop(actual_idx)
            else:
                checkpoint = self._interruption_stack.pop()
        else:
            checkpoint = self._interruption_stack.pop()

        self.close_frame(checkpoint.interrupt_frame_id, reason=reason)
        logger.info(
            "Popped interruption checkpoint %s: resumed parent_goal=%s (remaining depth=%d)",
            checkpoint.checkpoint_id,
            checkpoint.parent_goal_id,
            len(self._interruption_stack),
        )
        return checkpoint

    def get_active_checkpoint(self, goal_id: str | None = None) -> InterruptionCheckpoint | None:
        """Get the topmost active checkpoint, optionally matching goal_id."""
        if not self._interruption_stack:
            return None
        if goal_id is None:
            return self._interruption_stack[-1]
        for ckpt in reversed(self._interruption_stack):
            if ckpt.parent_goal_id == goal_id or ckpt.interrupt_goal_id == goal_id:
                return ckpt
        return None

    @property
    def active_frames(self) -> list[TaskFrame]:
        """Return all active task frames."""
        return [f for f in self._frames.values() if f.is_active]

    @property
    def all_frames(self) -> list[TaskFrame]:
        """Return all frames (active and closed)."""
        return list(self._frames.values())

    def create_frame(
        self,
        goal_id: str,
        *,
        protected_frame_id: str | None = None,
    ) -> TaskFrame:
        """Create a new task frame for a goal.

        Evicts oldest inactive frames first. If only active frames remain,
        follows ``self._capacity_policy`` (default ``"reject"`` raises
        ``WorkingFrameCapacityError``; ``"archive_evict"`` archives the oldest
        unprotected active frame for recovery and notifies ``on_evict``;
        ``"evict_oldest_active"`` closes/removes the oldest unprotected active
        frame and notifies ``on_evict``).
        """
        while len(self._frames) >= self._max_frames:
            if self._evict_oldest_inactive():
                continue
            if self._capacity_policy == "reject":
                raise WorkingFrameCapacityError(
                    self._max_frames, [f.frame_id for f in self.active_frames]
                )
            if self._capacity_policy == "archive_evict":
                if not self._archive_oldest_active(protected_frame_id=protected_frame_id):
                    raise WorkingFrameCapacityError(
                        self._max_frames, [f.frame_id for f in self.active_frames]
                    )
                continue
            if not self._evict_oldest_active(protected_frame_id=protected_frame_id):
                raise WorkingFrameCapacityError(
                    self._max_frames, [f.frame_id for f in self.active_frames]
                )

        frame = TaskFrame(goal_id=goal_id, tenant_id=self._tenant_id)
        self._frames[frame.frame_id] = frame
        # Attach a dedicated TM when kernel authorities have been provisioned
        # (WP6.4) so future frames are governed like the tier workspaces.
        if self._tm_template is not None:
            frame.workspace.attach_transaction_manager(
                self._tm_template.spawn_for(frame.workspace),
                replace=True,
            )
        logger.info(
            "Created task frame %s for goal %s (total=%d)",
            frame.frame_id,
            goal_id,
            len(self._frames),
        )
        return frame

    def get_frame(self, frame_id: str) -> TaskFrame | None:
        """Get a task frame by ID."""
        return self._frames.get(frame_id)

    def get_frame_by_goal(self, goal_id: str) -> TaskFrame | None:
        """Get the active task frame for a goal."""
        for frame in self._frames.values():
            if frame.goal_id == goal_id and frame.is_active:
                return frame
        return None

    def close_frame(self, frame_id: str, reason: str = "completed") -> bool:
        """Close a task frame."""
        frame = self._frames.get(frame_id)
        if frame is None:
            return False
        frame.close(reason)
        return True

    def get_node_across_frames(self, node_id: str) -> HCIRNode | None:
        """Search for a node across all active task frames."""
        for frame in self.active_frames:
            node = frame.workspace.get_node(node_id)
            if node is not None:
                return node
        return None

    def cleanup_closed(self, max_age_seconds: float = 3600) -> int:
        """Remove closed frames older than max_age_seconds."""
        now = time.time()
        to_remove = [
            fid
            for fid, frame in self._frames.items()
            if not frame.is_active and frame.closed_at and (now - frame.closed_at) > max_age_seconds
        ]
        for fid in to_remove:
            del self._frames[fid]
        return len(to_remove)

    def _evict_oldest_inactive(self) -> bool:
        """Evict the oldest inactive frame. Returns True if evicted."""
        inactive = [f for f in self._frames.values() if not f.is_active]
        if not inactive:
            return False
        oldest = min(inactive, key=lambda f: f.created_at)
        oldest.close("evicted")
        del self._frames[oldest.frame_id]
        return True

    def _archive_oldest_active(self, *, protected_frame_id: str | None = None) -> bool:
        """Archive an unprotected active frame for later recovery and notify callback."""
        candidates = [
            f
            for f in self.active_frames
            if protected_frame_id is None or f.frame_id != protected_frame_id
        ]
        if not candidates:
            return False
        oldest = min(candidates, key=lambda f: f.created_at)
        oldest.status = "suspended"
        del self._frames[oldest.frame_id]
        self._archived_frames[oldest.frame_id] = oldest
        logger.warning(
            "WorkingWorkspace archived active frame %s (goal=%s) at capacity=%d",
            oldest.frame_id,
            oldest.goal_id,
            self._max_frames,
        )
        if self._on_evict is not None:
            self._on_evict(oldest)
        return True

    def _evict_oldest_active(self, *, protected_frame_id: str | None = None) -> bool:
        """Evict the oldest unprotected active frame and notify callback."""
        candidates = [
            f
            for f in self.active_frames
            if protected_frame_id is None or f.frame_id != protected_frame_id
        ]
        if not candidates:
            return False
        oldest = min(candidates, key=lambda f: f.created_at)
        oldest.close("evicted")
        del self._frames[oldest.frame_id]
        if self._on_evict is not None:
            self._on_evict(oldest)
        return True


# ═══════════════════════════════════════════════════════════════════════════
# Tiered Workspace
# ═══════════════════════════════════════════════════════════════════════════


class TieredWorkspace:
    """4-tier cognitive workspace hierarchy.

    Manages the lifecycle and promotion of cognitive state across
    four tiers:

        Working (task frames) → Brain (session) → Persistent (forever) → Meta (self-model)

    Promotion rules:
        - Skill succeeds 3x in working → promote to persistent
        - Belief confirmed by 2+ sources → promote to persistent
        - Episode with reward > 0.7 → promote to persistent
        - Performance metric → always goes to meta workspace

    Usage::

        tiered = TieredWorkspace()
        frame = tiered.create_task_frame("goal_abc")
        frame.workspace.commit_operations([TransactionOperation(op=TransactionOp.ADD_NODE, node=GoalNode(description="Plan dinner"))
        tiered.promote("node_xyz", WorkspaceTier.WORKING, WorkspaceTier.PERSISTENT)
    """

    def __init__(
        self,
        persistent_store: IEventStore | None = None,
        snapshot_interval: int = 1000,
        tier_policies: dict[WorkspaceTier, TierRetentionPolicy] | None = None,
        tenant_id: str | None = None,
        brain_store: IEventStore | None = None,
        meta_store: IEventStore | None = None,
    ) -> None:
        self.tenant_id: str | None = tenant_id
        self._tier_policies: dict[WorkspaceTier, TierRetentionPolicy] = {
            **DEFAULT_TIER_POLICIES,
            **(tier_policies or {}),
        }
        self.working = WorkingWorkspace(tenant_id=tenant_id)
        self.brain = HCIRWorkspaceState(
            event_store=brain_store or InMemoryEventStore(),
            branch_mode=BranchMode.LIVE,
            branch_name="brain",
            tier=WorkspaceTier.BRAIN,
            max_nodes=self._tier_policies[WorkspaceTier.BRAIN].max_nodes,
            tenant_id=tenant_id,
        )
        self.persistent = HCIRWorkspaceState(
            event_store=persistent_store or InMemoryEventStore(),
            branch_mode=BranchMode.LIVE,
            branch_name="persistent",
            tier=WorkspaceTier.PERSISTENT,
            max_nodes=self._tier_policies[WorkspaceTier.PERSISTENT].max_nodes,
            tenant_id=tenant_id,
        )
        self.meta = HCIRWorkspaceState(
            event_store=meta_store or InMemoryEventStore(),
            branch_mode=BranchMode.LIVE,
            branch_name="meta",
            tier=WorkspaceTier.META,
            max_nodes=self._tier_policies[WorkspaceTier.META].max_nodes,
            tenant_id=tenant_id,
        )

        self._snapshot_interval = snapshot_interval
        self._commits_since_snapshot: int = 0
        self._default_working_frame: TaskFrame | None = None
        self._system_grant: Any | None = None
        self._authority_registry: Any | None = None
        self._transfer_lock = threading.RLock()
        self._unresolved_transfers: list[UnresolvedTierTransfer] = []
        self._pending_transfers: dict[str, TierTransferIntent] = {}
        self._hydrate_transfer_ledger()

    @property
    def system_grant(self) -> Any | None:
        """Kernel-issued system-scope commit grant (None until attach_authorities)."""
        return self._system_grant

    @property
    def unresolved_transfers(self) -> tuple[UnresolvedTierTransfer, ...]:
        """Read-only log of unresolved cross-tier transfer conflicts/failures."""
        with self._transfer_lock:
            return tuple(self._unresolved_transfers)

    @property
    def pending_transfers(self) -> tuple[TierTransferIntent, ...]:
        """Read-only view of interrupted cross-tier transfers recovered from ledger."""
        with self._transfer_lock:
            return tuple(self._pending_transfers.values())

    def clear_unresolved_transfers(self) -> None:
        """Clear recorded unresolved tier transfer entries after reconciliation."""
        with self._transfer_lock:
            entries = list(self._unresolved_transfers)
            self._unresolved_transfers.clear()
        for entry in entries:
            if entry.transfer_id:
                self._emit_transfer_ledger_event(
                    EventType.TRANSACTION_COMPENSATED,
                    {
                        "tier_transfer_ledger": True,
                        "transfer_id": entry.transfer_id,
                        "phase": "cleared",
                        "node_id": entry.node_id,
                        "from_tier": str(entry.from_tier),
                        "to_tier": str(entry.to_tier),
                    },
                    author="tiered_workspace:reconcile",
                )

    def _has_durable_store(self) -> bool:
        store = self.persistent.event_store
        return store is not None and not isinstance(store, InMemoryEventStore)

    def _emit_transfer_ledger_event(
        self,
        event_type: EventType,
        payload: dict[str, Any],
        *,
        author: str,
        extra_ws: HCIRWorkspaceState | None = None,
        required: bool = False,
    ) -> None:
        """Append transfer-intent state transition to persistent ledger (fail-closed on durable/required failure)."""
        targets: list[HCIRWorkspaceState] = [self.persistent]
        if extra_ws is not None and extra_ws is not self.persistent:
            targets.append(extra_ws)
        must_succeed = bool(required or self._has_durable_store())
        for idx, ws in enumerate(targets):
            try:
                ws.snapshot_manager.record_kernel_event(event_type, dict(payload), author=author)
            except Exception as exc:
                logger.warning("Failed to record tier transfer ledger event: %s", exc)
                if idx == 0 and must_succeed:
                    raise RuntimeError(
                        f"Durable tier transfer ledger write failed for {payload.get('transfer_id')}: {exc}"
                    ) from exc

    @staticmethod
    def _has_source_remove_evidence(
        source_ws: HCIRWorkspaceState,
        node_id: str,
        *,
        after_seq: int,
        transfer_id: str | None = None,
    ) -> bool:
        """Confirm durable NODE_REMOVED + matching transfer transaction commit after `after_seq`."""
        store = source_ws.event_store
        if store is None:
            return False
        try:
            events = store.get_events(
                from_sequence=max(0, after_seq + 1),
                event_types=[EventType.NODE_REMOVED, EventType.TRANSACTION_COMMITTED],
            )
        except Exception:
            return False
        for ev in events:
            data = ev.data if isinstance(ev.data, dict) else {}
            if ev.event_type == EventType.NODE_REMOVED and str(data.get("node_id", "")) == node_id:
                if not transfer_id:
                    return True
                continue
            if ev.event_type == EventType.TRANSACTION_COMMITTED and not data.get(
                "tier_transfer_ledger"
            ):
                meta = data.get("metadata")
                ops = data.get("operations")
                if not isinstance(ops, (list, tuple)) or not ops:
                    continue
                op_matched = any(
                    isinstance(op, dict)
                    and str(op.get("op", "")) in ("remove_node", str(TransactionOp.REMOVE_NODE))
                    and str(op.get("node_id", "")) == node_id
                    for op in ops
                )
                if not op_matched:
                    continue
                if transfer_id:
                    if not isinstance(meta, dict):
                        continue
                    ev_xfer = str(meta.get("transfer_id", "") or "")
                    if ev_xfer != transfer_id:
                        continue
                    node_ids = data.get("node_ids")
                    if isinstance(node_ids, (list, tuple, set)) and node_id not in node_ids:
                        continue
                return True
        return False

    @staticmethod
    def _confirm_dest_transfer_evidence(
        dest_ws: HCIRWorkspaceState, intent: TierTransferIntent
    ) -> bool:
        """Prove destination node exists, matches digest, and has unconditional transfer tx ownership.

        Requires matching non-ledger ``TRANSACTION_COMMITTED`` with exact ``dest_tx_id``,
        explicit ``metadata['transfer_id'] == intent.transfer_id``, ``intent.node_id`` in
        ``node_ids``, an explicit node write operation targeting ``intent.node_id``,
        readable ``dest_ws.event_store``, and zero subsequent mutations to ``intent.node_id``.
        """
        dest_node = dest_ws.get_node(intent.node_id)
        if dest_node is None or not intent.src_digest:
            return False
        if not intent.dest_tx_id or not intent.transfer_id:
            return False
        if _node_state_digest(dest_node) != intent.src_digest:
            return False
        store = dest_ws.event_store
        if store is None:
            return False
        try:
            events = store.get_events(
                event_types=[
                    EventType.TRANSACTION_COMMITTED,
                    EventType.NODE_ADDED,
                    EventType.NODE_MODIFIED,
                    EventType.NODE_REMOVED,
                ]
            )
        except Exception as exc:
            logger.warning(
                "Could not read destination event store for transfer %s: %s",
                intent.transfer_id,
                exc,
            )
            return False

        allowed_write_ops = {
            "upsert_node",
            "add_node",
            "modify_node",
            str(TransactionOp.UPSERT_NODE),
            str(TransactionOp.ADD_NODE),
            str(TransactionOp.MODIFY_NODE),
        }
        matched_tx_seq: int | None = None
        for ev in events:
            data = ev.data if isinstance(ev.data, dict) else {}
            if ev.event_type != EventType.TRANSACTION_COMMITTED:
                continue
            if data.get("tier_transfer_ledger"):
                if (
                    str(data.get("node_id", "")) == intent.node_id
                    and str(data.get("transfer_id", "")) not in ("", intent.transfer_id)
                    and str(data.get("phase", "")) == "dest_committed"
                    and int(data.get("dest_after_version", 0)) > intent.dest_after_version
                ):
                    return False
                continue
            if str(data.get("tx_id", "")) == intent.dest_tx_id:
                meta = data.get("metadata")
                if not isinstance(meta, dict):
                    continue
                ev_xfer = str(meta.get("transfer_id", "") or "")
                if ev_xfer != intent.transfer_id:
                    continue
                node_ids = data.get("node_ids")
                if not isinstance(node_ids, (list, tuple, set)) or intent.node_id not in node_ids:
                    continue
                ops = data.get("operations")
                if not isinstance(ops, (list, tuple)) or not any(
                    isinstance(op, dict)
                    and str(op.get("op", "")) in allowed_write_ops
                    and str(op.get("node_id", "")) == intent.node_id
                    for op in ops
                ):
                    continue
                matched_tx_seq = ev.sequence

        if matched_tx_seq is None:
            return False

        for ev in events:
            if ev.sequence <= matched_tx_seq:
                continue
            data = ev.data if isinstance(ev.data, dict) else {}
            if ev.event_type in (
                EventType.NODE_ADDED,
                EventType.NODE_MODIFIED,
                EventType.NODE_REMOVED,
            ):
                if str(data.get("node_id", "")) == intent.node_id:
                    return False
            elif ev.event_type == EventType.TRANSACTION_COMMITTED:
                if data.get("tier_transfer_ledger"):
                    if (
                        str(data.get("node_id", "")) == intent.node_id
                        and str(data.get("transfer_id", "")) not in ("", intent.transfer_id)
                        and str(data.get("phase", "")) == "dest_committed"
                    ):
                        return False
                elif str(data.get("tx_id", "")) != intent.dest_tx_id:
                    node_ids = data.get("node_ids")
                    if isinstance(node_ids, (list, tuple, set)) and intent.node_id in node_ids:
                        return False
        return True

    def _hydrate_transfer_ledger(self) -> None:
        """Reconstruct unresolved and interrupted cross-tier transfers from durable event store."""
        store = self.persistent.event_store
        if store is None:
            return
        try:
            events = store.get_events(
                event_types=[
                    EventType.TRANSACTION_COMMITTED,
                    EventType.TRANSACTION_REJECTED,
                    EventType.TRANSACTION_COMPENSATED,
                ]
            )
        except Exception as exc:
            logger.warning("Could not hydrate tier transfer ledger: %s", exc)
            return

        by_id: dict[str, dict[str, Any]] = {}
        for ev in events:
            data = ev.data if isinstance(ev.data, dict) else {}
            if not data.get("tier_transfer_ledger"):
                continue
            tid = str(data.get("transfer_id", "") or "")
            if not tid:
                continue
            cur = by_id.setdefault(tid, {})
            cur.update(data)
            cur["last_timestamp"] = float(ev.timestamp)

        terminal_phases = {"committed", "compensated", "cleared", "resolved"}
        unresolved: list[UnresolvedTierTransfer] = []
        pending: dict[str, TierTransferIntent] = {}
        for tid, state in by_id.items():
            phase = str(state.get("phase", ""))
            if phase in terminal_phases:
                continue
            try:
                from_tier = WorkspaceTier(str(state["from_tier"]))
                to_tier = WorkspaceTier(str(state["to_tier"]))
            except (KeyError, ValueError):
                continue
            node_id = str(state.get("node_id", ""))
            if not node_id:
                continue
            ts = float(state.get("last_timestamp", time.time()))
            if phase == "unresolved":
                unresolved.append(
                    UnresolvedTierTransfer(
                        node_id=node_id,
                        from_tier=from_tier,
                        to_tier=to_tier,
                        dest_tx_id=str(state.get("dest_tx_id", "")),
                        dest_before_version=int(state.get("dest_before_version", 0)),
                        dest_after_version=int(state.get("dest_after_version", 0)),
                        had_previous_dest=bool(state.get("had_previous_dest", False)),
                        reason=str(state.get("reason", "unresolved")),
                        timestamp=ts,
                        transfer_id=tid,
                        src_digest=str(state.get("src_digest", "")),
                    )
                )
            elif phase in ("dest_committed", "intent_started"):
                edges_raw = state.get("dest_before_edges") or []
                pending[tid] = TierTransferIntent(
                    transfer_id=tid,
                    node_id=node_id,
                    from_tier=from_tier,
                    to_tier=to_tier,
                    phase=phase,
                    src_digest=str(state.get("src_digest", "")),
                    dest_tx_id=str(state.get("dest_tx_id", "")),
                    dest_before_version=int(state.get("dest_before_version", 0)),
                    dest_after_version=int(state.get("dest_after_version", 0)),
                    dest_before_dump=state.get("dest_before_dump"),
                    dest_before_edges=tuple(edges_raw),
                    had_previous_dest=bool(state.get("had_previous_dest", False)),
                    timestamp=ts,
                    src_seq=int(state.get("src_seq", 0)),
                )
        with self._transfer_lock:
            self._unresolved_transfers = unresolved
            self._pending_transfers = pending

    def reconcile_pending_transfers(self) -> int:
        """Complete or safely compensate durable interrupted transfers after restart.

        Never removes a valid source copy unless destination content, digest, and
        revision ownership are verified. Records an UnresolvedTierTransfer when state
        is diverged or unverified.
        """
        with self._transfer_lock:
            pending_items = list(self._pending_transfers.values())
        reconciled = 0
        for intent in pending_items:
            source_ws = self.get_tier(intent.from_tier)
            dest_ws = self.get_tier(intent.to_tier)
            if source_ws is None or dest_ws is None:
                continue
            author = f"demotion:{intent.from_tier}→{intent.to_tier}:reconcile"
            with _acquire_tier_locks(source_ws, dest_ws):
                src_node = source_ws.get_node(intent.node_id)
                dest_node = dest_ws.get_node(intent.node_id)
                dest_verified = self._confirm_dest_transfer_evidence(dest_ws, intent)

                if src_node is None:
                    if dest_verified:
                        self._emit_transfer_ledger_event(
                            EventType.TRANSACTION_COMMITTED,
                            {
                                "tier_transfer_ledger": True,
                                "transfer_id": intent.transfer_id,
                                "phase": "committed",
                                "node_id": intent.node_id,
                                "from_tier": str(intent.from_tier),
                                "to_tier": str(intent.to_tier),
                            },
                            author=author,
                            extra_ws=dest_ws,
                        )
                        with self._transfer_lock:
                            self._pending_transfers.pop(intent.transfer_id, None)
                        reconciled += 1
                    else:
                        self._record_unresolved_transfer(
                            dest_ws=dest_ws,
                            entry=UnresolvedTierTransfer(
                                node_id=intent.node_id,
                                from_tier=intent.from_tier,
                                to_tier=intent.to_tier,
                                dest_tx_id=intent.dest_tx_id,
                                dest_before_version=intent.dest_before_version,
                                dest_after_version=intent.dest_after_version,
                                had_previous_dest=intent.had_previous_dest,
                                reason="reconcile_source_absent_dest_unverified",
                                timestamp=time.time(),
                                transfer_id=intent.transfer_id,
                                src_digest=intent.src_digest,
                            ),
                            author=author,
                        )
                    continue

                # Source STILL exists: if interrupted at intent_started before destination mutated, close cleanly
                if intent.phase == "intent_started" and not dest_verified:
                    dest_matches_before = (dest_node is None and not intent.had_previous_dest) or (
                        dest_node is not None
                        and intent.dest_before_dump is not None
                        and _node_state_digest(dest_node)
                        == _node_state_digest(intent.dest_before_dump)
                    )
                    if dest_matches_before:
                        self._emit_transfer_ledger_event(
                            EventType.TRANSACTION_COMPENSATED,
                            {
                                "tier_transfer_ledger": True,
                                "transfer_id": intent.transfer_id,
                                "phase": "compensated",
                                "node_id": intent.node_id,
                                "from_tier": str(intent.from_tier),
                                "to_tier": str(intent.to_tier),
                                "note": "crashed_before_dest_commit",
                            },
                            author=author,
                            extra_ws=dest_ws,
                        )
                        with self._transfer_lock:
                            self._pending_transfers.pop(intent.transfer_id, None)
                        reconciled += 1
                        continue

                if not dest_verified:
                    # Destination missing or diverged: NEVER delete valid source copy!
                    self._record_unresolved_transfer(
                        dest_ws=dest_ws,
                        entry=UnresolvedTierTransfer(
                            node_id=intent.node_id,
                            from_tier=intent.from_tier,
                            to_tier=intent.to_tier,
                            dest_tx_id=intent.dest_tx_id,
                            dest_before_version=intent.dest_before_version,
                            dest_after_version=intent.dest_after_version,
                            had_previous_dest=intent.had_previous_dest,
                            reason="reconcile_dest_missing_or_diverged",
                            timestamp=time.time(),
                            transfer_id=intent.transfer_id,
                            src_digest=intent.src_digest,
                        ),
                        author=author,
                    )
                    continue

                source_raced_in_store = intent.src_seq > 0 and _store_touched_node_after(
                    source_ws.event_store,
                    intent.node_id,
                    after_seq=intent.src_seq,
                    exclude_transfer_id=intent.transfer_id,
                )
                if _node_state_digest(src_node) != intent.src_digest or source_raced_in_store:
                    # Source changed concurrently after transfer started: preserve newer source!
                    self._record_unresolved_transfer(
                        dest_ws=dest_ws,
                        entry=UnresolvedTierTransfer(
                            node_id=intent.node_id,
                            from_tier=intent.from_tier,
                            to_tier=intent.to_tier,
                            dest_tx_id=intent.dest_tx_id,
                            dest_before_version=intent.dest_before_version,
                            dest_after_version=intent.dest_after_version,
                            had_previous_dest=intent.had_previous_dest,
                            reason="reconcile_source_modified_after_staging",
                            timestamp=time.time(),
                            transfer_id=intent.transfer_id,
                            src_digest=intent.src_digest,
                        ),
                        author=author,
                    )
                    continue

                removed = source_ws.commit_operations(
                    [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=intent.node_id)],
                    author=author,
                    grant=self.system_grant,
                    metadata={
                        "tier_transfer": "demote_source_remove",
                        "transfer_id": intent.transfer_id,
                        "expected_digest": intent.src_digest,
                    },
                )
                if removed.is_committed:
                    self._emit_transfer_ledger_event(
                        EventType.TRANSACTION_COMMITTED,
                        {
                            "tier_transfer_ledger": True,
                            "transfer_id": intent.transfer_id,
                            "phase": "committed",
                            "node_id": intent.node_id,
                            "from_tier": str(intent.from_tier),
                            "to_tier": str(intent.to_tier),
                        },
                        author=author,
                        extra_ws=dest_ws,
                    )
                    with self._transfer_lock:
                        self._pending_transfers.pop(intent.transfer_id, None)
                    reconciled += 1
        return reconciled

    def get_retention_policy(self, tier: WorkspaceTier) -> TierRetentionPolicy:
        """Return the active retention and capacity policy for ``tier``."""
        return self._tier_policies[tier]

    def set_retention_policy(self, policy: TierRetentionPolicy) -> None:
        """Update retention and budget limits for a tier dynamically."""
        self._tier_policies[policy.tier] = policy
        ws = self.get_tier(policy.tier)
        if ws is not None:
            ws.max_nodes = policy.max_nodes

    # ── Task Frame & Interruption Management ─────────────────────────

    @property
    def working_state(self) -> HCIRWorkspaceState:
        """Canonical working workspace state. Returns active task frame workspace or default working frame workspace."""
        active = self.active_task_frames
        if active:
            return active[-1].workspace
        if self._default_working_frame is None or not self._default_working_frame.is_active:
            self._default_working_frame = self.create_task_frame("default_working_frame")
        return self._default_working_frame.workspace

    def create_task_frame(self, goal_id: str) -> TaskFrame:
        """Create a new task frame in the working tier."""
        frame = self.working.create_frame(goal_id)
        if (
            self._default_working_frame is not None
            and self._default_working_frame.is_active
            and self._default_working_frame.frame_id != frame.frame_id
            and self._default_working_frame.goal_id == "default_working_frame"
        ):
            self._default_working_frame.close(reason="superseded")
        return frame

    def close_task_frame(self, frame_id: str, reason: str = "completed") -> bool:
        """Close a task frame in the working tier."""
        return self.working.close_frame(frame_id, reason)

    @property
    def active_task_frames(self) -> list[TaskFrame]:
        """Return all active task frames in the working tier."""
        return self.working.active_frames

    def get_task_frame_by_goal(self, goal_id: str) -> TaskFrame | None:
        """Get the active task frame for a goal."""
        return self.working.get_frame_by_goal(goal_id)

    def push_interruption(
        self,
        parent_frame_id: str,
        interrupt_goal_id: str,
        target_conditions: list[str] | None = None,
        unsatisfied_conditions: list[str] | None = None,
        in_flight_action: str | None = None,
        step_index: int = 0,
        context_data: dict[str, Any] | None = None,
    ) -> tuple[TaskFrame, InterruptionCheckpoint]:
        """Suspend an active parent frame and push an interrupt checkpoint."""
        return self.working.push_interruption(
            parent_frame_id=parent_frame_id,
            interrupt_goal_id=interrupt_goal_id,
            target_conditions=target_conditions,
            unsatisfied_conditions=unsatisfied_conditions,
            in_flight_action=in_flight_action,
            step_index=step_index,
            context_data=context_data,
        )

    def pop_interruption(
        self,
        interrupt_frame_id: str | None = None,
        reason: str = "completed",
    ) -> InterruptionCheckpoint | None:
        """Close interrupt frame and restore parent checkpoint from stack."""
        return self.working.pop_interruption(interrupt_frame_id=interrupt_frame_id, reason=reason)

    def get_active_checkpoint(self, goal_id: str | None = None) -> InterruptionCheckpoint | None:
        """Get the topmost active checkpoint, optionally matching goal_id."""
        return self.working.get_active_checkpoint(goal_id=goal_id)

    @property
    def interruption_stack(self) -> list[InterruptionCheckpoint]:
        """Return the current stack of active interruption checkpoints."""
        return self.working.interruption_stack

    @property
    def has_active_interruptions(self) -> bool:
        """Check whether there are active interrupted goal checkpoints pending resumption."""
        return self.working.has_active_interruptions

    # ── Tier Access ──────────────────────────────────────────────────

    def get_tier(self, tier: WorkspaceTier) -> HCIRWorkspaceState | None:
        """Get the workspace for a specific tier.

        For the working tier, returns None (use task frames instead).
        """
        if tier == WorkspaceTier.BRAIN:
            return self.brain
        elif tier == WorkspaceTier.PERSISTENT:
            return self.persistent
        elif tier == WorkspaceTier.META:
            return self.meta
        return None

    # ── Node Promotion / Demotion ────────────────────────────────────

    def attach_authorities(
        self,
        verification_stages: list[Any],
        event_bus: Any,
        registry: Any,
        base_manager: Any | None = None,
    ) -> None:
        """Attach a per-tier TransactionManager and issue the system grant (WP6.4).

        Each tier workspace (brain/persistent/meta) and every task frame —
        present and future — gets a TM spawned from ``base_manager`` (the
        workspace commit authority) sharing its verification pipeline and
        event bus. The kernel-issued system grant authorizes tier-internal
        moves (promote/demote/archive) and SYSTEM-scope writes.
        """
        self._authority_registry = registry
        self._system_grant = registry.issue(
            "tiered_workspace",
            {WorkspaceTier.BRAIN, WorkspaceTier.PERSISTENT, WorkspaceTier.META},
            system_scope=True,
        )
        base = base_manager or self.brain.provision_transaction_manager(
            verification_stages, event_bus
        )
        self.working._tm_template = base
        for ws in (self.brain, self.persistent, self.meta):
            ws.attach_transaction_manager(base.spawn_for(ws), replace=True)
        for frame in self.working._frames.values():
            frame.workspace.attach_transaction_manager(
                base.spawn_for(frame.workspace),
                replace=True,
            )

    def promote(
        self,
        node_id: str,
        from_tier: WorkspaceTier,
        to_tier: WorkspaceTier,
    ) -> bool:
        """Promote a node from one tier to a higher tier.

        The node is copied (not moved) — it remains in the source tier.

        Args:
            node_id: The HCIR node ID to promote.
            from_tier: Source tier.
            to_tier: Destination tier.

        Returns:
            True if the node was promoted successfully.
        """
        if from_tier == to_tier or _TIER_RANK[from_tier] >= _TIER_RANK[to_tier]:
            logger.warning("promote: invalid tier direction %s -> %s", from_tier, to_tier)
            return False

        dest_ws = self.get_tier(to_tier)
        if dest_ws is None:
            logger.warning("promote: invalid destination tier %s", to_tier)
            return False

        source_ws = self.get_tier(from_tier)
        if source_ws is not None and (source_ws is dest_ws or source_ws.graph is dest_ws.graph):
            logger.warning("promote: source and destination share workspace/graph")
            return False

        lock_targets = [dest_ws] + ([source_ws] if source_ws is not None else [])
        with _acquire_tier_locks(*lock_targets):
            source_node = self._find_node_in_tier(node_id, from_tier)
            if source_node is None:
                logger.warning("promote: node %s not found in %s", node_id, from_tier)
                return False

            promoted = source_node.model_copy(deep=True)
            result = dest_ws.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=promoted.id,
                        node_data=promoted.model_dump(),
                    )
                ],
                author=f"promotion:{from_tier}→{to_tier}",
                grant=self.system_grant,
                metadata={"tier_transfer": "promote", "from": str(from_tier), "to": str(to_tier)},
            )
            if not result.is_committed:
                logger.warning("promote: transaction rejected for node %s → %s", node_id, to_tier)
                return False

        logger.info(
            "Promoted node %s from %s to %s",
            node_id,
            from_tier,
            to_tier,
        )
        return True

    def promote_batch(
        self,
        node_ids: Sequence[str],
        from_tier: WorkspaceTier,
        to_tier: WorkspaceTier,
        *,
        batch_size: int = 400,
    ) -> int:
        """Promote multiple nodes in chunked atomic transactions, skipping unchanged entries."""
        if not node_ids:
            return 0
        if from_tier == to_tier or _TIER_RANK[from_tier] >= _TIER_RANK[to_tier]:
            logger.warning("promote_batch: invalid tier direction %s -> %s", from_tier, to_tier)
            return 0
        dest_ws = self.get_tier(to_tier)
        if dest_ws is None:
            logger.warning("promote_batch: invalid destination tier %s", to_tier)
            return 0
        source_ws = self.get_tier(from_tier)
        if source_ws is not None and (source_ws is dest_ws or source_ws.graph is dest_ws.graph):
            logger.warning("promote_batch: source and destination share workspace/graph")
            return 0

        lock_targets = [dest_ws] + ([source_ws] if source_ws is not None else [])
        with _acquire_tier_locks(*lock_targets):
            seen: set[str] = set()
            ops: list[TransactionOperation] = []
            for node_id in node_ids:
                if node_id in seen:
                    continue
                seen.add(node_id)
                source_node = self._find_node_in_tier(node_id, from_tier)
                if source_node is None:
                    continue
                promoted_dump = source_node.model_copy(deep=True).model_dump()
                existing = dest_ws.get_node(source_node.id)
                if existing is not None and existing.model_dump() == promoted_dump:
                    continue
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=source_node.id,
                        node_data=promoted_dump,
                    )
                )
            if not ops:
                return 0

            promoted_count = 0
            chunk_lim = max(1, int(batch_size))
            grant = self.system_grant
            author = f"promotion:{from_tier}→{to_tier}"
            meta = {"tier_transfer": "promote", "from": str(from_tier), "to": str(to_tier)}
            for i in range(0, len(ops), chunk_lim):
                chunk = ops[i : i + chunk_lim]
                result = dest_ws.commit_operations(chunk, author=author, grant=grant, metadata=meta)
                if result.is_committed:
                    promoted_count += len(chunk)
                else:
                    logger.warning(
                        "promote_batch: chunk rejected (%d ops) %s → %s",
                        len(chunk),
                        from_tier,
                        to_tier,
                    )
            return promoted_count

    def _record_unresolved_transfer(
        self,
        *,
        dest_ws: HCIRWorkspaceState,
        entry: UnresolvedTierTransfer,
        author: str,
        extra_data: dict[str, Any] | None = None,
    ) -> None:
        with self._transfer_lock:
            self._unresolved_transfers.append(entry)
            self._pending_transfers.pop(entry.transfer_id, None)
        payload: dict[str, Any] = {
            "tier_transfer_ledger": True,
            "unresolved_tier_transfer": True,
            "transfer_id": entry.transfer_id,
            "phase": "unresolved",
            "node_id": entry.node_id,
            "from_tier": str(entry.from_tier),
            "to_tier": str(entry.to_tier),
            "dest_tx_id": entry.dest_tx_id,
            "dest_before_version": entry.dest_before_version,
            "dest_after_version": entry.dest_after_version,
            "had_previous_dest": entry.had_previous_dest,
            "src_digest": entry.src_digest,
            "reason": entry.reason,
        }
        if extra_data:
            payload.update(extra_data)
        self._emit_transfer_ledger_event(
            EventType.TRANSACTION_REJECTED,
            payload,
            author=f"{author}:compensate",
            extra_ws=dest_ws,
        )

    def demote(
        self,
        node_id: str,
        from_tier: WorkspaceTier,
        to_tier: WorkspaceTier,
        *,
        allow_volatile_demotion: bool = False,
    ) -> bool:
        """Demote a node from one tier to a strictly lower tier.

        Acquires source and destination transaction locks around before-image
        capture, destination commit, post-commit version capture, source CAS
        verification/removal, durable transfer intent logging, and fenced
        compensation on partial failure. Refuses durable-to-volatile destructive
        transfers by default so canonical transient tiers cannot drop the last durable copy.
        """
        if from_tier == to_tier or _TIER_RANK[from_tier] <= _TIER_RANK[to_tier]:
            logger.warning("demote: invalid tier direction %s -> %s", from_tier, to_tier)
            return False

        source_ws = self.get_tier(from_tier)
        if source_ws is None:
            return False

        dest_ws = self.get_tier(to_tier)
        if dest_ws is None:
            return False

        if source_ws is dest_ws or source_ws.graph is dest_ws.graph:
            logger.warning("demote: source and destination resolve to the same workspace")
            return False

        if (
            not allow_volatile_demotion
            and _is_durable_event_store(source_ws.event_store)
            and not _is_durable_event_store(dest_ws.event_store)
        ):
            logger.warning(
                "demote: refusing durable->volatile transfer of node %s (%s -> %s) "
                "without durable destination store",
                node_id,
                from_tier,
                to_tier,
            )
            return False

        author = f"demotion:{from_tier}→{to_tier}"
        transfer_id = f"xfer_{uuid.uuid4().hex[:12]}"

        with _acquire_tier_locks(source_ws, dest_ws):
            node = source_ws.get_node(node_id)
            if node is None:
                return False

            src_seq_initial = (
                source_ws.event_store.latest_sequence() if source_ws.event_store is not None else 0
            )
            src_snapshot = node.model_copy(deep=True)
            src_digest = _node_state_digest(src_snapshot)
            src_dump = src_snapshot.model_dump()

            dest_before_node = dest_ws.get_node(node_id)
            dest_before_dump = (
                dest_before_node.model_copy(deep=True).model_dump()
                if dest_before_node is not None
                else None
            )
            seen_edges: dict[str, HCIREdge] = {}
            for edge in dest_ws.graph.edges_from(node_id):
                seen_edges[edge.id] = edge
            for edge in dest_ws.graph.edges_to(node_id):
                seen_edges[edge.id] = edge
            dest_before_edges = [
                edge.model_copy(deep=True).model_dump() for edge in seen_edges.values()
            ]
            dest_before_version = dest_ws.current_version

            self._emit_transfer_ledger_event(
                EventType.TRANSACTION_COMMITTED,
                {
                    "tier_transfer_ledger": True,
                    "transfer_id": transfer_id,
                    "phase": "intent_started",
                    "node_id": node_id,
                    "from_tier": str(from_tier),
                    "to_tier": str(to_tier),
                    "src_digest": src_digest,
                    "src_seq": src_seq_initial,
                    "dest_before_version": dest_before_version,
                    "dest_before_dump": dest_before_dump,
                    "dest_before_edges": dest_before_edges,
                    "had_previous_dest": dest_before_dump is not None,
                },
                author=author,
                extra_ws=dest_ws,
                required=True,
            )

            moved = dest_ws.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=node_id,
                        node_data=src_dump,
                    )
                ],
                author=author,
                grant=self.system_grant,
                metadata={
                    "tier_transfer": "demote",
                    "transfer_id": transfer_id,
                    "from": str(from_tier),
                    "to": str(to_tier),
                },
            )
            if not moved.is_committed:
                self._emit_transfer_ledger_event(
                    EventType.TRANSACTION_REJECTED,
                    {
                        "tier_transfer_ledger": True,
                        "transfer_id": transfer_id,
                        "phase": "compensated",
                        "node_id": node_id,
                        "from_tier": str(from_tier),
                        "to_tier": str(to_tier),
                        "reason": "destination_commit_rejected",
                    },
                    author=author,
                    extra_ws=dest_ws,
                )
                return False

            dest_after_version = int(
                getattr(moved, "result_version", None) or dest_ws.current_version
            )
            dest_seq_after = (
                dest_ws.event_store.latest_sequence() if dest_ws.event_store is not None else 0
            )
            self._emit_transfer_ledger_event(
                EventType.TRANSACTION_COMMITTED,
                {
                    "tier_transfer_ledger": True,
                    "transfer_id": transfer_id,
                    "phase": "dest_committed",
                    "node_id": node_id,
                    "from_tier": str(from_tier),
                    "to_tier": str(to_tier),
                    "src_digest": src_digest,
                    "dest_tx_id": str(moved.tx_id),
                    "dest_before_version": dest_before_version,
                    "dest_after_version": dest_after_version,
                    "had_previous_dest": dest_before_dump is not None,
                },
                author=author,
                extra_ws=dest_ws,
            )

            # Condition source removal on exact copied source snapshot AND zero external store races
            current_source = source_ws.get_node(node_id)
            source_store_raced = _store_touched_node_after(
                source_ws.event_store,
                node_id,
                after_seq=src_seq_initial,
                exclude_transfer_id=transfer_id,
            )
            dest_store_raced = _store_touched_node_after(
                dest_ws.event_store,
                node_id,
                after_seq=dest_seq_after,
                exclude_transfer_id=transfer_id,
            )
            source_cas_ok = (
                current_source is not None
                and _node_state_digest(current_source) == src_digest
                and not source_store_raced
            )
            source_exc: Exception | None = None
            removed = None
            cas_conflict = False
            src_seq_before = (
                source_ws.event_store.latest_sequence() if source_ws.event_store is not None else 0
            )
            if not source_cas_ok or dest_store_raced:
                cas_conflict = True
                if dest_store_raced:
                    entry = UnresolvedTierTransfer(
                        node_id=node_id,
                        from_tier=from_tier,
                        to_tier=to_tier,
                        dest_tx_id=str(moved.tx_id),
                        dest_before_version=dest_before_version,
                        dest_after_version=dest_after_version,
                        had_previous_dest=dest_before_dump is not None,
                        reason="intervening_write_on_destination",
                        timestamp=time.time(),
                        transfer_id=transfer_id,
                        src_digest=src_digest,
                    )
                    self._record_unresolved_transfer(dest_ws=dest_ws, entry=entry, author=author)
                    raise RuntimeError(
                        f"TieredWorkspace.demote destination modified concurrently after dest_committed for {node_id}"
                    )
            else:
                try:
                    removed = source_ws.commit_operations(
                        [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=node_id)],
                        author=author,
                        grant=self.system_grant,
                        metadata={
                            "tier_transfer": "demote_source_remove",
                            "transfer_id": transfer_id,
                            "expected_digest": src_digest,
                        },
                    )
                except Exception as exc:
                    source_exc = exc

            if source_exc is None and removed is not None and removed.is_committed:
                self._emit_transfer_ledger_event(
                    EventType.TRANSACTION_COMMITTED,
                    {
                        "tier_transfer_ledger": True,
                        "transfer_id": transfer_id,
                        "phase": "committed",
                        "node_id": node_id,
                        "from_tier": str(from_tier),
                        "to_tier": str(to_tier),
                        "dest_tx_id": str(moved.tx_id),
                    },
                    author=author,
                    extra_ws=dest_ws,
                )
                logger.info("Demoted node %s from %s to %s", node_id, from_tier, to_tier)
                return True

            # Require BOTH absence AND durable NODE_REMOVED event evidence before accepting source delete!
            if source_exc is not None and source_ws.get_node(node_id) is None:
                dest_current = dest_ws.get_node(node_id)
                durable_removed = self._has_source_remove_evidence(
                    source_ws, node_id, after_seq=src_seq_before, transfer_id=transfer_id
                )
                if (
                    durable_removed
                    and dest_current is not None
                    and _node_state_digest(dest_current) == src_digest
                ):
                    self._emit_transfer_ledger_event(
                        EventType.TRANSACTION_COMMITTED,
                        {
                            "tier_transfer_ledger": True,
                            "transfer_id": transfer_id,
                            "phase": "committed",
                            "node_id": node_id,
                            "from_tier": str(from_tier),
                            "to_tier": str(to_tier),
                            "dest_tx_id": str(moved.tx_id),
                            "note": f"source_durable_before_exc:{type(source_exc).__name__}",
                        },
                        author=author,
                        extra_ws=dest_ws,
                    )
                    logger.warning(
                        "Demote source removal durably succeeded before post-commit exception %s "
                        "for node %s (%s -> %s); keeping destination copy",
                        type(source_exc).__name__,
                        node_id,
                        from_tier,
                        to_tier,
                    )
                    return True
                entry = UnresolvedTierTransfer(
                    node_id=node_id,
                    from_tier=from_tier,
                    to_tier=to_tier,
                    dest_tx_id=str(moved.tx_id),
                    dest_before_version=dest_before_version,
                    dest_after_version=dest_after_version,
                    had_previous_dest=dest_before_dump is not None,
                    reason=f"ambiguous_source_post_commit:{type(source_exc).__name__}",
                    timestamp=time.time(),
                    transfer_id=transfer_id,
                    src_digest=src_digest,
                )
                self._record_unresolved_transfer(dest_ws=dest_ws, entry=entry, author=author)
                raise RuntimeError(
                    f"TieredWorkspace.demote source removal outcome ambiguous for node {node_id} "
                    f"({from_tier} -> {to_tier})"
                ) from source_exc

            logger.warning(
                "Demote source removal failed for node %s (%s -> %s); compensating destination",
                node_id,
                from_tier,
                to_tier,
            )
            if dest_ws.current_version != dest_after_version:
                entry = UnresolvedTierTransfer(
                    node_id=node_id,
                    from_tier=from_tier,
                    to_tier=to_tier,
                    dest_tx_id=str(moved.tx_id),
                    dest_before_version=dest_before_version,
                    dest_after_version=dest_after_version,
                    had_previous_dest=dest_before_dump is not None,
                    reason=(
                        "source_cas_conflict_and_dest_modified"
                        if cas_conflict
                        else "intervening_write_on_destination"
                    ),
                    timestamp=time.time(),
                    transfer_id=transfer_id,
                    src_digest=src_digest,
                )
                self._record_unresolved_transfer(
                    dest_ws=dest_ws,
                    entry=entry,
                    author=author,
                    extra_data={
                        "expected_version": dest_after_version,
                        "actual_version": dest_ws.current_version,
                    },
                )
                msg = (
                    f"TieredWorkspace.demote compensation conflict for node {node_id} "
                    f"({from_tier} -> {to_tier}): destination modified concurrently"
                )
                if source_exc is not None:
                    raise RuntimeError(msg) from source_exc
                raise RuntimeError(msg)

            if dest_before_dump is not None:
                comp_ops: list[TransactionOperation] = [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=node_id,
                        node_data=dest_before_dump,
                    )
                ]
                for edge_dump in dest_before_edges:
                    edge_id = str(edge_dump.get("id", ""))
                    if edge_id and dest_ws.get_edge(edge_id) is None:
                        comp_ops.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge_id=edge_id,
                                edge_data=edge_dump,
                            )
                        )
            else:
                comp_ops = [TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=node_id)]

            comp_meta = {
                "tier_transfer": "demote_compensate",
                "transfer_id": transfer_id,
                "from": str(from_tier),
                "to": str(to_tier),
                "restored_previous_dest": dest_before_dump is not None,
            }
            try:
                comp = dest_ws.commit_operations(
                    comp_ops,
                    author=f"{author}:compensate",
                    grant=self.system_grant,
                    metadata=comp_meta,
                )
            except Exception as comp_exc:
                entry = UnresolvedTierTransfer(
                    node_id=node_id,
                    from_tier=from_tier,
                    to_tier=to_tier,
                    dest_tx_id=str(moved.tx_id),
                    dest_before_version=dest_before_version,
                    dest_after_version=dest_after_version,
                    had_previous_dest=dest_before_dump is not None,
                    reason=f"compensation_exception:{type(comp_exc).__name__}",
                    timestamp=time.time(),
                    transfer_id=transfer_id,
                    src_digest=src_digest,
                )
                self._record_unresolved_transfer(dest_ws=dest_ws, entry=entry, author=author)
                raise RuntimeError(
                    f"TieredWorkspace.demote compensation failed for node {node_id} "
                    f"({from_tier} -> {to_tier}): {comp_exc}"
                ) from comp_exc

            if not comp.is_committed:
                entry = UnresolvedTierTransfer(
                    node_id=node_id,
                    from_tier=from_tier,
                    to_tier=to_tier,
                    dest_tx_id=str(moved.tx_id),
                    dest_before_version=dest_before_version,
                    dest_after_version=dest_after_version,
                    had_previous_dest=dest_before_dump is not None,
                    reason=f"compensation_status:{comp.status}",
                    timestamp=time.time(),
                    transfer_id=transfer_id,
                    src_digest=src_digest,
                )
                self._record_unresolved_transfer(dest_ws=dest_ws, entry=entry, author=author)
                raise RuntimeError(
                    f"TieredWorkspace.demote compensation failed for node {node_id} "
                    f"({from_tier} -> {to_tier}): {comp.status}"
                )

            self._emit_transfer_ledger_event(
                EventType.TRANSACTION_COMPENSATED,
                {
                    "tier_transfer_ledger": True,
                    "transfer_id": transfer_id,
                    "phase": "compensated",
                    "node_id": node_id,
                    "from_tier": str(from_tier),
                    "to_tier": str(to_tier),
                    "dest_tx_id": str(moved.tx_id),
                    "restored_previous_dest": dest_before_dump is not None,
                    "cas_conflict": cas_conflict,
                },
                author=f"{author}:compensate",
                extra_ws=dest_ws,
            )

            if source_exc is not None:
                raise source_exc
            return False

    # ── Cross-Tier Queries ───────────────────────────────────────────

    def query_across_tiers(
        self,
        query: GraphQuery,
        tiers: list[WorkspaceTier] | None = None,
    ) -> QueryResult:
        """Execute a deterministic bounded query across multiple workspace tiers.

        Results are merged in tier precedence order (``PERSISTENT``, then ``BRAIN``,
        then active ``WORKING`` frames, then ``META``), deduplicating by ``node.id``,
        enforcing a single global ``query.limit``, and reporting exact truncation.
        """
        if isinstance(query.limit, bool) or not isinstance(query.limit, int) or query.limit < 0:
            raise ValueError(f"GraphQuery limit must be a non-negative int, got {query.limit!r}")

        if tiers is None:
            search_tiers = [
                WorkspaceTier.PERSISTENT,
                WorkspaceTier.BRAIN,
                WorkspaceTier.WORKING,
                WorkspaceTier.META,
            ]
        else:
            search_tiers = list(dict.fromkeys(tiers))

        if not search_tiers:
            return QueryResult(nodes=[], total_matches=0, truncated=False)

        sub_query = replace(query, limit=query.limit + 1)
        all_nodes: list[HCIRNode] = []
        seen_ids: set[str] = set()
        truncated = False

        for tier in search_tiers:
            workspaces = (
                [frame.workspace for frame in self.working.active_frames]
                if tier == WorkspaceTier.WORKING
                else [ws]
                if (ws := self.get_tier(tier)) is not None
                else []
            )
            for workspace in workspaces:
                result = workspace.query(sub_query)
                for node in result.nodes:
                    if node.id in seen_ids:
                        continue
                    if len(all_nodes) >= query.limit:
                        truncated = True
                        break
                    all_nodes.append(node)
                    seen_ids.add(node.id)
                if truncated:
                    break
            if truncated:
                break

        return QueryResult(
            nodes=all_nodes,
            total_matches=len(all_nodes),
            truncated=truncated,
        )

    # ── Lifecycle ────────────────────────────────────────────────────

    def archive_brain(self) -> int:
        """Archive brain workspace contents to persistent tier.

        Called at end of session.  Promotes all brain nodes to
        persistent, then clears the brain workspace.

        Returns:
            Number of nodes archived.
        """
        ops: list[TransactionOperation] = [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=node.id, node_data=node.model_dump()
            )
            for node in self.brain.graph.all_nodes()
        ]
        count = len(ops)
        for edge in self.brain.graph.all_edges():
            if self.persistent.get_edge(edge.id) is None:
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE, edge_id=edge.id, edge_data=edge.model_dump()
                    )
                )
        if ops:
            batch_size = 400
            for i in range(0, len(ops), batch_size):
                result = self.persistent.commit_operations(
                    ops[i : i + batch_size],
                    author="archive:brain→persistent",
                    grant=self.system_grant,
                    metadata={"tier_transfer": "archive"},
                )
                if not result.is_committed:
                    logger.warning("archive_brain rejected: %s", result.annotations)
                    return 0

        logger.info("Archived %d brain nodes to persistent workspace", count)
        return count

    # ── Principled Forgetting & Memory Hygiene (CLS / Gap 3) ─────────

    def apply_exponential_decay(
        self,
        tier: WorkspaceTier = WorkspaceTier.BRAIN,
        half_life_seconds: float = 3600.0,
        min_energy: float = 0.10,
        author: str = "decay_engine",
    ) -> list[str]:
        """Apply exponential decay to node activation energies and prune sub-threshold memories.

        Biologically grounded in Ebbinghaus retention curves and synaptic depression:
            E(t) = E_0 * (2.0 ** (-elapsed / half_life))
        When energy falls below min_energy, nodes that are not locked or permanent are pruned.

        Returns:
            List of node IDs that were pruned due to sub-threshold decay.
        """
        target_ws = self.get_tier(tier)
        if target_ws is None:
            return []

        now = time.time()
        pruned_ids: list[str] = []
        decay_ops: list[TransactionOperation] = []
        remove_ops: list[TransactionOperation] = []

        for node in target_ws.graph.all_nodes():
            if _is_protected_system_prior(node):
                continue
            props = getattr(node, "properties", {})
            # Protected nodes (core axioms, permanent skills, protected concepts)
            if props.get("permanent") or props.get("is_axiom") or props.get("locked"):
                continue

            raw_ts = (
                props.get("last_accessed")
                or props.get("timestamp")
                or getattr(node, "created_at", None)
            )
            last_ts = float(raw_ts) if raw_ts is not None else now
            initial_energy = float(props.get("activation_energy", 1.0))
            elapsed = max(0.0, now - last_ts)
            decay_factor = 2.0 ** (-elapsed / max(1.0, half_life_seconds))
            current_energy = initial_energy * decay_factor

            if current_energy < min_energy:
                remove_ops.append(
                    TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=node.id)
                )
                pruned_ids.append(node.id)
            else:
                updated_props = dict(props)
                updated_props["activation_energy"] = current_energy
                copied = node.model_copy(deep=True, update={"properties": updated_props})
                decay_ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=node.id,
                        node_data=copied.model_dump(),
                    )
                )

        grant = self.system_grant
        if decay_ops:
            for i in range(0, len(decay_ops), 400):
                target_ws.commit_operations(
                    decay_ops[i : i + 400],
                    author=f"{author}:energy_update",
                    grant=grant,
                )
        if remove_ops:
            for i in range(0, len(remove_ops), 400):
                target_ws.commit_operations(
                    remove_ops[i : i + 400],
                    author=f"{author}:eviction",
                    grant=grant,
                )
            logger.info(
                "Exponential decay pruned %d sub-threshold nodes from %s", len(remove_ops), tier
            )

        return pruned_ids

    def prune_interfering_memories(
        self,
        tier: WorkspaceTier = WorkspaceTier.BRAIN,
        similarity_threshold: float = 0.85,
        author: str = "interference_pruner",
    ) -> list[str]:
        """Detect and prune interfering redundant memories in a tier.

        When two memories (e.g. concept hypotheses or episodic traces) have overlapping
        signatures / labels exceeding similarity_threshold, retains the higher-confidence
        exemplar and prunes the duplicate to avoid catastrophic interference.

        Returns:
            List of pruned redundant node IDs.
        """
        target_ws = self.get_tier(tier)
        if target_ws is None:
            return []

        nodes = list(target_ws.graph.all_nodes())
        pruned_ids: list[str] = []
        remove_ops: list[TransactionOperation] = []

        by_type: dict[str, list[HCIRNode]] = {}
        for n in nodes:
            t_str = str(getattr(n, "node_type", "node"))
            by_type.setdefault(t_str, []).append(n)

        for t_str, group in by_type.items():
            if len(group) < 2:
                continue
            to_remove_in_group: set[str] = set()
            for i in range(len(group)):
                node_a = group[i]
                if node_a.id in to_remove_in_group:
                    continue
                label_a = (
                    getattr(node_a, "name", "")
                    or getattr(node_a, "skill_name", "")
                    or getattr(node_a, "label", "")
                    or node_a.id
                ).lower()
                conf_a = float(getattr(node_a, "confidence", 0.5) or 0.5)

                for j in range(i + 1, len(group)):
                    node_b = group[j]
                    if node_b.id in to_remove_in_group:
                        continue
                    prot_a = _is_protected_system_prior(node_a)
                    prot_b = _is_protected_system_prior(node_b)
                    if prot_a and prot_b:
                        continue
                    label_b = (
                        getattr(node_b, "name", "")
                        or getattr(node_b, "skill_name", "")
                        or getattr(node_b, "label", "")
                        or node_b.id
                    ).lower()
                    conf_b = float(getattr(node_b, "confidence", 0.5) or 0.5)

                    tokens_a = set(label_a.split("_"))
                    tokens_b = set(label_b.split("_"))
                    inter = len(tokens_a & tokens_b)
                    union = len(tokens_a | tokens_b)
                    sim = inter / max(1, union) if union > 0 else 0.0

                    if sim >= similarity_threshold:
                        if prot_a:
                            loser = node_b
                        elif prot_b:
                            loser = node_a
                        else:
                            loser = node_b if conf_a >= conf_b else node_a
                        to_remove_in_group.add(loser.id)
                        remove_ops.append(
                            TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=loser.id)
                        )
                        pruned_ids.append(loser.id)

        if remove_ops:
            grant = self.system_grant
            for i in range(0, len(remove_ops), 400):
                target_ws.commit_operations(
                    remove_ops[i : i + 400],
                    author=f"{author}:redundancy_resolved",
                    grant=grant,
                )
            logger.info(
                "Interference resolution pruned %d redundant nodes from %s", len(remove_ops), tier
            )

        return pruned_ids

    def enforce_node_budgets(
        self,
        *,
        max_nodes_per_world: int | None = None,
    ) -> dict[str, int]:
        """Enforce per-world and per-tier node caps via low-salience consolidation."""
        grant = self.system_grant
        evicted: dict[str, int] = {}
        for tier in (WorkspaceTier.BRAIN, WorkspaceTier.PERSISTENT, WorkspaceTier.META):
            ws = self.get_tier(tier)
            if ws is None:
                continue
            policy = self._tier_policies[tier]
            world_cap = (
                max_nodes_per_world
                if max_nodes_per_world is not None
                else policy.max_nodes_per_world
            )
            count = 0
            if world_cap > 0 and ws.graph.node_count > world_cap:
                world_ids = {
                    wid
                    for n in ws.graph.all_nodes()
                    if (wid := ws._node_world_scope(n)) is not None
                }
                for wid in sorted(world_ids):
                    count += len(
                        ws.consolidate_node_budget(
                            max_nodes=world_cap,
                            world_id=wid,
                            grant=grant,
                        )
                    )
            tier_cap = policy.max_nodes
            if tier_cap > 0 and ws.graph.node_count > tier_cap:
                count += len(ws.consolidate_node_budget(max_nodes=tier_cap, grant=grant))
            evicted[tier.value] = count

        working_cap = self._tier_policies[WorkspaceTier.WORKING].max_nodes
        working_evicted = 0
        if working_cap > 0:
            for frame in self.working.active_frames:
                if frame.workspace.graph.node_count > working_cap:
                    working_evicted += len(
                        frame.workspace.consolidate_node_budget(max_nodes=working_cap, grant=grant)
                    )
        evicted[WorkspaceTier.WORKING.value] = working_evicted
        return evicted

    def compact_event_stores(self, *, max_events: int | None = None) -> dict[str, int]:
        """Compact historical events across tier stores exceeding retention limits."""
        compacted: dict[str, int] = {}
        for tier in (WorkspaceTier.BRAIN, WorkspaceTier.PERSISTENT, WorkspaceTier.META):
            ws = self.get_tier(tier)
            if ws is None:
                continue
            limit = max_events if max_events is not None else self._tier_policies[tier].max_events
            compacted[tier.value] = (
                ws.event_store.compact(max_events=limit)
                if ws.event_store.event_count > limit
                else 0
            )
        w_limit = (
            max_events
            if max_events is not None
            else self._tier_policies[WorkspaceTier.WORKING].max_events
        )
        w_compacted = 0
        for frame in self.working.active_frames:
            if frame.workspace.event_store.event_count > w_limit:
                w_compacted += frame.workspace.event_store.compact(max_events=w_limit)
        compacted[WorkspaceTier.WORKING.value] = w_compacted
        return compacted

    def run_memory_hygiene_cycle(
        self,
        half_life_seconds: float | None = None,
        similarity_threshold: float = 0.85,
    ) -> dict[str, Any]:
        """Execute complete memory hygiene across working, brain, and persistent tiers."""
        brain_hl = (
            half_life_seconds
            if half_life_seconds is not None
            else self._tier_policies[WorkspaceTier.BRAIN].half_life_seconds
        )
        persist_hl = (
            half_life_seconds * 10.0
            if half_life_seconds is not None
            else self._tier_policies[WorkspaceTier.PERSISTENT].half_life_seconds
        )
        decayed_brain = self.apply_exponential_decay(
            tier=WorkspaceTier.BRAIN,
            half_life_seconds=brain_hl,
        )
        pruned_brain = self.prune_interfering_memories(
            tier=WorkspaceTier.BRAIN,
            similarity_threshold=similarity_threshold,
        )
        decayed_persistent = self.apply_exponential_decay(
            tier=WorkspaceTier.PERSISTENT,
            half_life_seconds=persist_hl,
        )
        budget_evictions = self.enforce_node_budgets()
        compacted_events = self.compact_event_stores()
        budget_total = sum(budget_evictions.values())

        return {
            "decayed_brain_nodes": len(decayed_brain),
            "pruned_brain_nodes": len(pruned_brain),
            "decayed_persistent_nodes": len(decayed_persistent),
            "budget_evicted_nodes": budget_total,
            "compacted_events": sum(compacted_events.values()),
            "total_pruned": (
                len(decayed_brain) + len(pruned_brain) + len(decayed_persistent) + budget_total
            ),
        }

    def snapshot(self, tier: WorkspaceTier) -> Snapshot | None:
        """Create a graph snapshot for a specific tier.

        Useful for periodic snapshotting to avoid replaying
        millions of events on startup.
        """
        ws = self.get_tier(tier)
        if ws is None:
            return None
        return ws.create_snapshot(branch=tier.value)

    def notify_commit(self) -> None:
        """Notify the workspace that a transaction was committed.

        Triggers periodic snapshotting, event compaction, and node-budget enforcement.
        """
        self._commits_since_snapshot += 1
        p_policy = self._tier_policies[WorkspaceTier.PERSISTENT]
        if self._commits_since_snapshot >= self._snapshot_interval:
            self.snapshot(WorkspaceTier.PERSISTENT)
            self._commits_since_snapshot = 0
            if self.persistent.event_store.event_count > p_policy.max_events:
                self.compact_event_stores(max_events=p_policy.max_events)
            logger.info(
                "Auto-snapshot persistent workspace (every %d commits)",
                self._snapshot_interval,
            )
        if self.persistent.graph.node_count > p_policy.max_nodes:
            self.enforce_node_budgets()
        if self.persistent.event_store.event_count > p_policy.max_events * 2:
            self.compact_event_stores(max_events=p_policy.max_events)

    def populate_meta_stats(self) -> dict[str, int | float | dict[str, int]]:
        """Populate the Meta workspace with cognitive performance statistics.

        Reads node counts, skill success rates, goal completion rates,
        and tier utilization.  Stores the results as an ObservationNode
        in the meta workspace for the MetaReasoningNode to consume.

        Returns:
            Dict of computed statistics.
        """
        from hbllm.hcir.graph import ObservationNode

        # Count nodes per tier
        persistent_query = GraphQuery(limit=9999)
        persistent_result = self.persistent.query(persistent_query)
        brain_result = self.brain.query(persistent_query)

        # Count by type in persistent
        type_counts: dict[str, int] = {}
        for node in persistent_result.nodes:
            t = node.node_type.value
            type_counts[t] = type_counts.get(t, 0) + 1

        # Compute skill success rates
        skill_query = GraphQuery(node_type=HCIRNodeType.SKILL, limit=9999)
        skills = self.persistent.query(skill_query)
        avg_success = 0.0
        if skills.total_matches > 0:
            total = sum(n.success_rate for n in skills.nodes if isinstance(n, SkillNode))
            avg_success = total / skills.total_matches

        # Compute goal completion
        goal_query = GraphQuery(node_type=HCIRNodeType.GOAL, limit=9999)
        goals = self.persistent.query(goal_query)
        completed_goals = sum(
            1
            for g in goals.nodes
            if isinstance(g, GoalNode) and g.lifecycle == NodeLifecycle.ARCHIVED
        )
        goal_completion_rate = (
            completed_goals / goals.total_matches if goals.total_matches > 0 else 0.0
        )

        stats: dict[str, int | float | dict[str, int]] = {
            "persistent_node_count": persistent_result.total_matches,
            "brain_node_count": brain_result.total_matches,
            "active_task_frames": len(self.working.all_frames),
            "type_counts": type_counts,
            "avg_skill_success_rate": round(avg_success, 3),
            "goal_completion_rate": round(goal_completion_rate, 3),
            "commits_since_snapshot": self._commits_since_snapshot,
        }

        # Store as an observation node in the meta tier
        meta_node = ObservationNode(
            id="meta_stats_latest",
            sensor_source="tiered_workspace",
            tags=["meta", "self_model", "performance_stats"],
        )
        self.meta.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=meta_node.id,
                    node_data=meta_node.model_dump(),
                )
            ],
            author="tiered_workspace",
            grant=self.system_grant,
        )

        logger.debug("Meta workspace stats updated: %s", stats)
        return stats

    # ── Internal ─────────────────────────────────────────────────────

    def _find_node_in_tier(
        self,
        node_id: str,
        tier: WorkspaceTier,
    ) -> HCIRNode | None:
        """Find a node in a specific tier."""
        if tier == WorkspaceTier.WORKING:
            return self.working.get_node_across_frames(node_id)
        ws = self.get_tier(tier)
        if ws is None:
            return None
        return ws.get_node(node_id)
