"""
Snapshot Manager — event-sourced graph versioning.

State is derived from the event log, not stored as monolithic blobs.
Rollback = replay events up to target index.
Fork = diverge the event stream from a snapshot point.

    State_N = State_Base + Σ Event_i  (for i in Base..N)

Snapshots are lightweight bookmarks into the event stream that
record the sequence number and a content hash for fast equality
checks and branch identification.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from hbllm.hcir.graph import CognitiveGraph, HCIREdge, HCIRNode
from hbllm.hcir.stores import EventType, GraphEvent, IEventStore


def _coerce_node(payload: Any) -> HCIRNode:
    from hbllm.hcir.kernel.transaction_manager import TransactionManager

    if isinstance(payload, HCIRNode):
        return payload
    return TransactionManager._deserialize_node(payload)


def apply_event_to_graph(graph: CognitiveGraph, ev: GraphEvent) -> None:
    """Apply a single event-log record (including compacted checkpoints) onto ``graph``."""
    d = ev.data or {}
    if ev.event_type == EventType.SNAPSHOT_CREATED:
        for node_payload in d.get("nodes", ()) or ():
            if node_payload is not None:
                graph.upsert_node(_coerce_node(node_payload))
        for edge_payload in d.get("edges", ()) or ():
            if edge_payload is not None:
                edge = (
                    edge_payload
                    if isinstance(edge_payload, HCIREdge)
                    else HCIREdge.model_validate(edge_payload)
                )
                if not graph.has_edge(edge.id):
                    graph.add_edge(edge)
        return
    if ev.event_type == EventType.NODE_ADDED:
        node_payload = d.get("node") or d.get("node_data")
        if node_payload is not None:
            graph.add_node(_coerce_node(node_payload))
    elif ev.event_type == EventType.NODE_MODIFIED:
        node_payload = d.get("node") or d.get("node_data")
        if node_payload is not None:
            graph.upsert_node(_coerce_node(node_payload))
        elif "node_id" in d and "changes" in d and graph.has_node(d["node_id"]):
            curr = graph.get_node(d["node_id"])
            if curr is not None:
                changes: dict[str, Any] = {}
                for k, v in d["changes"].items():
                    if k == "properties" and isinstance(v, dict):
                        merged = dict(curr.properties)
                        merged.update(v)
                        changes["properties"] = merged
                    elif k in type(curr).model_fields:
                        changes[k] = v
                if changes:
                    graph.upsert_node(curr.model_copy(update=changes))
    elif ev.event_type == EventType.NODE_REMOVED and "node_id" in d:
        graph.remove_node(d["node_id"])
    elif ev.event_type == EventType.EDGE_ADDED:
        edge_payload = d.get("edge") or d.get("edge_data")
        if edge_payload is not None:
            graph.add_edge(
                edge_payload
                if isinstance(edge_payload, HCIREdge)
                else HCIREdge.model_validate(edge_payload)
            )
    elif ev.event_type == EventType.EDGE_REMOVED and "edge_id" in d:
        graph.remove_edge(d["edge_id"])


def fold_events_to_snapshot_payload(
    events: Iterable[GraphEvent],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fold a prefix event stream into materialized serialized nodes and edges."""
    graph = CognitiveGraph(enable_native_substrate=False)
    for ev in events:
        apply_event_to_graph(graph, ev)
    return (
        [n.model_dump() for n in graph.all_nodes()],
        [e.model_dump() for e in graph.all_edges()],
    )


@dataclass(frozen=True)
class Snapshot:
    """A versioned bookmark into the event stream.

    Immutable after creation (Kernel Invariant #5).
    """

    version: int
    sequence: int  # Event log sequence number at this point
    content_hash: str  # SHA-256 hash of graph state at this version
    timestamp: float
    branch: str = "main"
    parent_version: int | None = None  # For forked branches


class SnapshotManager:
    """Manages event-sourced graph versioning.

    The SnapshotManager does NOT own the event store.  It receives
    an ``IEventStore`` instance and creates snapshots as bookmarks.

    Usage::

        mgr = SnapshotManager(event_store)
        snap = mgr.create_snapshot(graph, branch="main")
        # Later...
        mgr.rollback(graph, target_version=snap.version)
    """

    def __init__(self, event_store: IEventStore) -> None:
        self._event_store = event_store
        self._snapshots: dict[int, Snapshot] = {}
        self._publish_lock = threading.Lock()
        self._current_version = 0
        self._branches: dict[str, int] = {"main": 0}  # branch → latest version

    @property
    def current_version(self) -> int:
        return self._current_version

    @property
    def branches(self) -> dict[str, int]:
        return dict(self._branches)

    def _maybe_compact(self) -> None:
        """Compact the event log when it is idle and over budget.

        Auto-compaction no longer runs inside ``SQLiteEventStore.append``; the
        snapshot manager is the non-transactional caller responsible for
        keeping the log bounded for direct ``record_*`` paths.
        """
        maybe_compact = getattr(self._event_store, "maybe_compact", None)
        if callable(maybe_compact):
            maybe_compact()

    def record_node_added(self, node: HCIRNode, author: str = "system") -> None:
        """Record a node addition event."""
        seq = self._event_store.latest_sequence() + 1
        self._event_store.append(
            GraphEvent(
                sequence=seq,
                event_type=EventType.NODE_ADDED,
                timestamp=time.time(),
                author=author,
                data={
                    "node_id": node.id,
                    "node_type": node.node_type,
                    "node_data": node.model_dump(),
                },
            )
        )
        self._maybe_compact()

    def record_node_modified(
        self,
        node_id: str,
        changes: dict,
        author: str = "system",
        node: HCIRNode | None = None,
    ) -> None:
        """Record a node modification event.

        When ``node`` is supplied the full post-modification payload is stored so
        the event log remains sufficient to reconstruct state (lossless event sourcing).
        """
        seq = self._event_store.latest_sequence() + 1
        data: dict = {"node_id": node_id, "changes": changes}
        if node is not None:
            data["node_type"] = node.node_type
            data["node_data"] = node.model_dump()
        self._event_store.append(
            GraphEvent(
                sequence=seq,
                event_type=EventType.NODE_MODIFIED,
                timestamp=time.time(),
                author=author,
                data=data,
            )
        )
        self._maybe_compact()

    def record_node_removed(self, node_id: str, author: str = "system") -> None:
        """Record a node removal event."""
        seq = self._event_store.latest_sequence() + 1
        self._event_store.append(
            GraphEvent(
                sequence=seq,
                event_type=EventType.NODE_REMOVED,
                timestamp=time.time(),
                author=author,
                data={"node_id": node_id},
            )
        )
        self._maybe_compact()

    def record_edge_added(self, edge: HCIREdge, author: str = "system") -> None:
        """Record an edge addition event."""
        seq = self._event_store.latest_sequence() + 1
        self._event_store.append(
            GraphEvent(
                sequence=seq,
                event_type=EventType.EDGE_ADDED,
                timestamp=time.time(),
                author=author,
                data={"edge_id": edge.id, "edge_data": edge.model_dump()},
            )
        )
        self._maybe_compact()

    def record_edge_removed(self, edge_id: str, author: str = "system") -> None:
        """Record an edge removal event."""
        seq = self._event_store.latest_sequence() + 1
        self._event_store.append(
            GraphEvent(
                sequence=seq,
                event_type=EventType.EDGE_REMOVED,
                timestamp=time.time(),
                author=author,
                data={"edge_id": edge_id},
            )
        )
        self._maybe_compact()

    def record_kernel_event(
        self, event_type: EventType, data: dict, author: str = "kernel"
    ) -> None:
        """Record a kernel telemetry event."""
        seq = self._event_store.latest_sequence() + 1
        self._event_store.append(
            GraphEvent(
                sequence=seq,
                event_type=event_type,
                timestamp=time.time(),
                author=author,
                data=data,
            )
        )
        self._maybe_compact()

    def create_snapshot(
        self, graph: CognitiveGraph, branch: str = "main", *, publish: bool = True
    ) -> Snapshot:
        """Create a snapshot bookmark at the current event log position."""
        content_hash = self._hash_graph(graph)
        parent = self._branches.get(branch)

        snap = Snapshot(
            version=self._current_version + 1,
            sequence=self._event_store.latest_sequence(),
            content_hash=content_hash,
            timestamp=time.time(),
            branch=branch,
            parent_version=parent,
        )
        if publish:
            return self.publish_snapshot(snap)
        return snap

    def publish_snapshot(self, snap: Snapshot) -> Snapshot:
        """Advance the branch head after the event-store batch commits."""
        with self._publish_lock:
            published = replace(
                snap,
                version=self._current_version + 1,
                parent_version=self._branches.get(snap.branch),
            )
            self._snapshots[published.version] = published
            self._branches[published.branch] = published.version
            self._current_version = published.version
            return published

    def get_snapshot(self, version: int) -> Snapshot | None:
        return self._snapshots.get(version)

    def fork_branch(
        self, graph: CognitiveGraph, new_branch: str, from_branch: str = "main"
    ) -> Snapshot:
        """Create a new branch from an existing branch's latest snapshot."""
        snap = self.create_snapshot(graph, branch=new_branch)
        return snap

    def get_events_since(self, snapshot: Snapshot) -> list[GraphEvent]:
        """Get all events after a snapshot's sequence position."""
        return self._event_store.get_events(from_sequence=snapshot.sequence + 1)

    @staticmethod
    def _hash_graph(graph: CognitiveGraph) -> str:
        """Compute a deterministic, payload-aware hash of the graph state.

        Uses the graph's incrementally maintained O(1) content digest so that
        snapshotting on every commit does not cost O(N log N).
        """
        content_hash = getattr(graph, "content_hash", None)
        if callable(content_hash):
            return content_hash()
        hasher = hashlib.sha256()
        for node in sorted(graph.all_nodes(), key=lambda n: n.id):
            hasher.update(node.model_dump_json().encode())
        for edge in sorted(graph.all_edges(), key=lambda e: e.id):
            hasher.update(edge.model_dump_json().encode())
        return hasher.hexdigest()

    def compact_event_store(
        self,
        *,
        keep_after_sequence: int | None = None,
        max_events: int | None = 2000,
        retain_tail: int | None = None,
    ) -> int:
        """Compact historical events in the bound store into a checkpoint event."""
        return self._event_store.compact(
            keep_after_sequence=keep_after_sequence,
            max_events=max_events,
            retain_tail=retain_tail,
        )

    def replay(self, event_store: IEventStore, to_sequence: int | None = None) -> CognitiveGraph:
        """Replay events from the store up to a given sequence number to reconstruct a CognitiveGraph."""
        graph = CognitiveGraph(enable_native_substrate=False)
        iter_fn = getattr(event_store, "iter_events", None)
        events = iter_fn(to_sequence=to_sequence) if callable(iter_fn) else event_store.get_events()
        for ev in events:
            if to_sequence is not None and ev.sequence > to_sequence:
                break
            apply_event_to_graph(graph, ev)
        return graph
