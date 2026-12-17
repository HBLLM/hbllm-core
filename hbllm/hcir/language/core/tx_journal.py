"""Transaction-scoped cross-tier saga journal and CAS recovery for HBLLM language writes.

Replaces whole-graph diffing with per-transaction item journals across
``TieredWorkspace.persistent``, ``TieredWorkspace.working_state``, and
``LexicalOntologyStore``. All mutations and compensations execute through
``commit_language_operations`` / ``TransactionManager`` with CAS digest checks,
idempotency keys, durable saga states, and ``REPAIR_REQUIRED`` conflict quarantine.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.kernel.commit_authority import _canonicalize_value
from hbllm.hcir.kernel.contracts import HCIRPersistenceError
from hbllm.hcir.stores import EventType
from hbllm.hcir.transactions import TransactionOp, TransactionOperation

logger = logging.getLogger(__name__)


class SagaState(StrEnum):
    """Durable lifecycle state of a cross-tier language ingestion transaction."""

    PREPARED = "PREPARED"
    PERSISTENT_COMMITTED = "PERSISTENT_COMMITTED"
    COMMITTED = "COMMITTED"
    COMPENSATING = "COMPENSATING"
    COMPENSATED = "COMPENSATED"
    REPAIR_REQUIRED = "REPAIR_REQUIRED"


_TERMINAL_SAGA_STATES = frozenset(
    {SagaState.COMMITTED.value, SagaState.COMPENSATED.value, SagaState.REPAIR_REQUIRED.value}
)


def canonical_item_digest(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest for a serialized node or edge dump."""
    if payload is None:
        return ""
    raw = json.dumps(_canonicalize_value(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _serialize_model(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return dict(obj)
    dump_fn = getattr(obj, "model_dump", None)
    if callable(dump_fn):
        res = dump_fn()
        return dict(res) if isinstance(res, dict) else None
    return None


@dataclass
class ScopedItemJournalEntry:
    """Exact pre-image and post-commit digest for one node or edge touched by a saga."""

    item_kind: str  # "node" | "edge"
    item_id: str
    op_kind: str  # "add" | "upsert" | "modify" | "remove"
    had_before: bool
    before_dump: dict[str, Any] | None = None
    before_digest: str = ""
    committed_digest: str = ""
    cascaded_edges: list[dict[str, Any]] = field(default_factory=list)
    batch_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_kind": self.item_kind,
            "item_id": self.item_id,
            "op_kind": self.op_kind,
            "had_before": self.had_before,
            "before_dump": self.before_dump,
            "before_digest": self.before_digest,
            "committed_digest": self.committed_digest,
            "cascaded_edges": list(self.cascaded_edges),
            "batch_index": self.batch_index,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScopedItemJournalEntry:
        return cls(
            item_kind=str(data.get("item_kind", "node")),
            item_id=str(data.get("item_id", "")),
            op_kind=str(data.get("op_kind", "upsert")),
            had_before=bool(data.get("had_before", False)),
            before_dump=data.get("before_dump"),
            before_digest=str(data.get("before_digest", "")),
            committed_digest=str(data.get("committed_digest", "")),
            cascaded_edges=list(data.get("cascaded_edges") or []),
            batch_index=int(data.get("batch_index", 0)),
        )


@dataclass
class SagaRepairItem:
    """Quarantined item that could not be safely compensated due to CAS conflict or error."""

    saga_id: str
    tenant_id: str
    item_kind: str
    item_id: str
    reason: str
    expected_digest: str = ""
    observed_digest: str = ""
    before_dump: dict[str, Any] | None = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "saga_id": self.saga_id,
            "tenant_id": self.tenant_id,
            "item_kind": self.item_kind,
            "item_id": self.item_id,
            "reason": self.reason,
            "expected_digest": self.expected_digest,
            "observed_digest": self.observed_digest,
            "before_dump": self.before_dump,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SagaRepairItem:
        return cls(
            saga_id=str(data.get("saga_id", "")),
            tenant_id=str(data.get("tenant_id", "default")),
            item_kind=str(data.get("item_kind", "node")),
            item_id=str(data.get("item_id", "")),
            reason=str(data.get("reason", "repair_required")),
            expected_digest=str(data.get("expected_digest", "")),
            observed_digest=str(data.get("observed_digest", "")),
            before_dump=data.get("before_dump"),
            timestamp=float(data.get("timestamp", time.time())),
        )


@dataclass
class LanguageTxSagaRecord:
    """Durable journal record for one cross-tier language write saga."""

    saga_id: str
    tenant_id: str
    state: SagaState = SagaState.PREPARED
    idempotency_key: str = ""
    author: str = "hcir_language_gateway"
    before_version: int = 0
    after_version: int = 0
    step_tx_ids: list[str] = field(default_factory=list)
    entries: list[ScopedItemJournalEntry] = field(default_factory=list)
    ontology_snapshots: dict[str, Any] = field(default_factory=dict)
    ontology_source: str = ""
    repair_items: list[SagaRepairItem] = field(default_factory=list)
    result_evidence_id: str = ""
    error_detail: str = ""
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)


class _SagaCasConflictError(RuntimeError):
    """Internal control-flow signal raised inside CAS storage_precondition."""

    def __init__(
        self,
        conflicts: list[tuple[ScopedItemJournalEntry, str, str]],
        safe_entries: list[ScopedItemJournalEntry],
    ) -> None:
        super().__init__("cas_conflict_during_saga_compensation")
        self.conflicts = conflicts
        self.safe_entries = safe_entries


class CrossTierSagaCoordinator:
    """Transaction-scoped journal, CAS compensation, and crash recovery coordinator."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sagas: dict[str, LanguageTxSagaRecord] = {}
        self._idempotency_index: dict[tuple[str, str], str] = {}
        self._repair_queue: list[SagaRepairItem] = []
        self._hydrated_store_ids: set[int] = set()

    @property
    def repair_queue(self) -> list[SagaRepairItem]:
        """Return copy of unresolved REPAIR_REQUIRED quarantine items."""
        with self._lock:
            return list(self._repair_queue)

    def get_saga(self, saga_id: str) -> LanguageTxSagaRecord | None:
        with self._lock:
            return self._sagas.get(saga_id)

    def sagas_for_tenant(self, tenant_id: str) -> list[LanguageTxSagaRecord]:
        with self._lock:
            return [s for s in self._sagas.values() if s.tenant_id == tenant_id]

    @staticmethod
    def _emit_ledger(
        p_ws: Any,
        event_type: EventType,
        payload: dict[str, Any],
        *,
        author: str,
        must_succeed: bool = False,
    ) -> None:
        snap_mgr = getattr(p_ws, "snapshot_manager", None)
        rec_fn = getattr(snap_mgr, "record_kernel_event", None) if snap_mgr is not None else None
        if not callable(rec_fn):
            return
        full_payload = {"language_tx_saga": True, **payload}
        try:
            rec_fn(event_type, full_payload, author=author)
        except Exception as exc:
            logger.warning("Failed to record language saga ledger event: %s", exc)
            if must_succeed:
                raise HCIRPersistenceError(
                    "", f"Durable saga ledger write failed for {payload.get('saga_id')}: {exc}"
                ) from exc

    def hydrate_from_workspace(self, p_ws: Any, *, force: bool = False) -> int:
        """Reconstruct durable saga state and repair queue from persistent EventStore."""
        if p_ws is None:
            return 0
        store = getattr(p_ws, "event_store", None)
        if store is None or not callable(getattr(store, "get_events", None)):
            return 0
        store_key = id(store)
        with self._lock:
            if not force and store_key in self._hydrated_store_ids:
                return 0
            self._hydrated_store_ids.add(store_key)

        try:
            events = store.get_events(
                event_types=[
                    EventType.TRANSACTION_COMMITTED,
                    EventType.TRANSACTION_COMMITTED,
                    EventType.TRANSACTION_COMPENSATED,
                    EventType.TRANSACTION_REJECTED,
                ]
            )
        except Exception as exc:
            logger.warning("Could not hydrate language saga ledger: %s", exc)
            return 0

        by_saga: dict[str, LanguageTxSagaRecord] = {}
        for ev in events:
            data = getattr(ev, "data", None)
            if not isinstance(data, dict) or not data.get("language_tx_saga"):
                continue
            sid = str(data.get("saga_id", "") or "")
            if not sid:
                continue
            rec = by_saga.get(sid)
            if rec is None:
                rec = LanguageTxSagaRecord(
                    saga_id=sid,
                    tenant_id=str(data.get("tenant_id", "default") or "default"),
                    idempotency_key=str(data.get("idempotency_key", "") or ""),
                    author=str(
                        data.get("author", "hcir_language_gateway") or "hcir_language_gateway"
                    ),
                    before_version=int(data.get("before_version", 0) or 0),
                    created_at=float(getattr(ev, "timestamp", time.time())),
                )
                by_saga[sid] = rec
            if "state" in data:
                try:
                    rec.state = SagaState(str(data["state"]))
                except ValueError:
                    pass
            if data.get("idempotency_key"):
                rec.idempotency_key = str(data["idempotency_key"])
            if "after_version" in data:
                rec.after_version = int(data["after_version"] or 0)
            if data.get("tx_id"):
                tx_id = str(data["tx_id"])
                if tx_id not in rec.step_tx_ids:
                    rec.step_tx_ids.append(tx_id)
            if isinstance(data.get("entries"), list):
                for raw_e in data["entries"]:
                    if isinstance(raw_e, dict):
                        rec.entries.append(ScopedItemJournalEntry.from_dict(raw_e))
            if isinstance(data.get("ontology_snapshots"), dict):
                rec.ontology_snapshots = dict(data["ontology_snapshots"])
                rec.ontology_source = str(data.get("ontology_source", "") or "")
            if isinstance(data.get("repair_items"), list):
                rec.repair_items = [
                    SagaRepairItem.from_dict(r) for r in data["repair_items"] if isinstance(r, dict)
                ]
            if data.get("result_evidence_id"):
                rec.result_evidence_id = str(data["result_evidence_id"])
            if data.get("error_detail"):
                rec.error_detail = str(data["error_detail"])
            rec.updated_at = float(getattr(ev, "timestamp", time.time()))

        loaded = 0
        with self._lock:
            for sid, rec in by_saga.items():
                if sid not in self._sagas or self._sagas[sid].updated_at <= rec.updated_at:
                    self._sagas[sid] = rec
                    loaded += 1
                if rec.idempotency_key:
                    self._idempotency_index[(rec.tenant_id, rec.idempotency_key)] = sid
                if rec.state == SagaState.REPAIR_REQUIRED:
                    existing_keys = {
                        (r.saga_id, r.item_kind, r.item_id) for r in self._repair_queue
                    }
                    for r in rec.repair_items:
                        k = (r.saga_id, r.item_kind, r.item_id)
                        if k not in existing_keys:
                            self._repair_queue.append(r)
                            existing_keys.add(k)
        return loaded

    def check_idempotent(
        self,
        p_ws: Any,
        working_ws: Any,
        *,
        idempotency_key: str,
        tenant_id: str,
        ontology_store: Any = None,
        grant: Any = None,
        turn_context: Any | None = None,
    ) -> Any | None:
        """Check prior saga for *idempotency_key*; return existing EvidenceNode or reconcile incomplete attempts."""
        key = idempotency_key.strip()
        if not key:
            return None
        self.hydrate_from_workspace(p_ws)
        with self._lock:
            prior_id = self._idempotency_index.get((tenant_id, key))
            prior = self._sagas.get(prior_id) if prior_id else None
        if prior is None:
            return None
        if prior.state == SagaState.COMMITTED:
            w_graph = getattr(working_ws, "graph", None)
            if prior.result_evidence_id and w_graph is not None:
                ev = w_graph.get_node(prior.result_evidence_id)
                if ev is not None:
                    return ev
            return None
        if prior.state == SagaState.REPAIR_REQUIRED:
            raise HCIRPersistenceError(
                prior.step_tx_ids[-1] if prior.step_tx_ids else "",
                f"idempotency_key '{key}' blocked in REPAIR_REQUIRED state for saga {prior.saga_id}",
            )
        if prior.state in (
            SagaState.PREPARED,
            SagaState.PERSISTENT_COMMITTED,
            SagaState.COMPENSATING,
        ):
            self.compensate_saga(
                p_ws,
                prior,
                ontology_store=ontology_store,
                grant=grant,
                turn_context=turn_context,
                reason=f"reconcile_incomplete_prior_attempt:{prior.saga_id}",
            )
        return None

    def begin_saga(
        self,
        p_ws: Any,
        *,
        tenant_id: str,
        idempotency_key: str = "",
        author: str = "hcir_language_gateway",
    ) -> LanguageTxSagaRecord:
        """Create and durably prepare a new transaction-scoped cross-tier saga."""
        saga_id = f"lsaga_{uuid.uuid4().hex[:14]}"
        before_ver = int(getattr(p_ws, "current_version", 0) or 0) if p_ws is not None else 0
        rec = LanguageTxSagaRecord(
            saga_id=saga_id,
            tenant_id=tenant_id or "default",
            state=SagaState.PREPARED,
            idempotency_key=idempotency_key.strip(),
            author=author,
            before_version=before_ver,
            after_version=before_ver,
        )
        with self._lock:
            self._sagas[saga_id] = rec
            if rec.idempotency_key:
                self._idempotency_index[(rec.tenant_id, rec.idempotency_key)] = saga_id
        if p_ws is not None:
            self._emit_ledger(
                p_ws,
                EventType.TRANSACTION_COMMITTED,
                {
                    "saga_id": saga_id,
                    "tenant_id": rec.tenant_id,
                    "idempotency_key": rec.idempotency_key,
                    "state": SagaState.PREPARED.value,
                    "before_version": before_ver,
                    "author": author,
                },
                author=author,
            )
        return rec

    @staticmethod
    def capture_before_images(
        p_ws: Any, operations: list[TransactionOperation]
    ) -> list[ScopedItemJournalEntry]:
        """Capture exact pre-images ONLY for nodes and edges touched by *operations*."""
        p_graph = getattr(p_ws, "graph", None) if p_ws is not None else None
        entries: list[ScopedItemJournalEntry] = []
        seen: set[tuple[str, str]] = set()
        for op in operations:
            op_name = getattr(op.op, "value", str(op.op)).lower()
            if op.node_id:
                key = ("node", str(op.node_id))
                if key not in seen:
                    seen.add(key)
                    existing = p_graph.get_node(op.node_id) if p_graph is not None else None
                    before_dump = _serialize_model(existing)
                    cascaded: list[dict[str, Any]] = []
                    if (
                        existing is not None
                        and op.op == TransactionOp.REMOVE_NODE
                        and p_graph is not None
                    ):
                        seen_e: set[str] = set()
                        for edge in list(p_graph.edges_from(op.node_id)) + list(
                            p_graph.edges_to(op.node_id)
                        ):
                            if edge.id not in seen_e:
                                seen_e.add(edge.id)
                                edump = _serialize_model(edge)
                                if edump is not None:
                                    cascaded.append(edump)
                    entries.append(
                        ScopedItemJournalEntry(
                            item_kind="node",
                            item_id=str(op.node_id),
                            op_kind=op_name,
                            had_before=before_dump is not None,
                            before_dump=before_dump,
                            before_digest=canonical_item_digest(before_dump),
                            cascaded_edges=cascaded,
                        )
                    )
            if op.edge_id:
                key = ("edge", str(op.edge_id))
                if key not in seen:
                    seen.add(key)
                    existing_e = (
                        p_graph.get_edge(op.edge_id)
                        if p_graph is not None and hasattr(p_graph, "get_edge")
                        else getattr(p_graph, "edges", {}).get(op.edge_id)
                        if p_graph is not None
                        else None
                    )
                    before_dump = _serialize_model(existing_e)
                    entries.append(
                        ScopedItemJournalEntry(
                            item_kind="edge",
                            item_id=str(op.edge_id),
                            op_kind=op_name,
                            had_before=before_dump is not None,
                            before_dump=before_dump,
                            before_digest=canonical_item_digest(before_dump),
                        )
                    )
        return entries

    def record_committed_batch(
        self,
        p_ws: Any,
        saga: LanguageTxSagaRecord,
        prepared_entries: list[ScopedItemJournalEntry],
        tx: Any,
    ) -> None:
        """Record committed post-images, versions, and tx_id for one persistent write batch."""
        p_graph = getattr(p_ws, "graph", None) if p_ws is not None else None
        tx_id = str(getattr(tx, "id", "") or "")
        after_ver = int(
            getattr(tx, "result_version", None)
            or (getattr(p_ws, "current_version", 0) if p_ws is not None else 0)
            or 0
        )
        batch_idx = len(saga.step_tx_ids)
        for entry in prepared_entries:
            entry.batch_index = batch_idx
            if p_graph is not None:
                if entry.item_kind == "node":
                    cur = p_graph.get_node(entry.item_id)
                else:
                    cur = (
                        p_graph.get_edge(entry.item_id)
                        if hasattr(p_graph, "get_edge")
                        else getattr(p_graph, "edges", {}).get(entry.item_id)
                    )
                entry.committed_digest = canonical_item_digest(_serialize_model(cur))
        with self._lock:
            saga.state = SagaState.PERSISTENT_COMMITTED
            if tx_id:
                saga.step_tx_ids.append(tx_id)
            saga.after_version = after_ver
            saga.entries.extend(prepared_entries)
            saga.updated_at = time.time()
        if p_ws is not None:
            self._emit_ledger(
                p_ws,
                EventType.TRANSACTION_COMMITTED,
                {
                    "saga_id": saga.saga_id,
                    "tenant_id": saga.tenant_id,
                    "idempotency_key": saga.idempotency_key,
                    "state": SagaState.PERSISTENT_COMMITTED.value,
                    "tx_id": tx_id,
                    "after_version": after_ver,
                    "entries": [e.to_dict() for e in prepared_entries],
                },
                author=saga.author,
            )

    def record_ontology_write(
        self,
        p_ws: Any,
        saga: LanguageTxSagaRecord,
        snapshots: dict[str, Any],
        source: str,
    ) -> None:
        """Record scoped ontology-store snapshots written during *saga*."""
        with self._lock:
            saga.ontology_snapshots = dict(snapshots)
            saga.ontology_source = source
            saga.updated_at = time.time()
        if p_ws is not None and snapshots:
            self._emit_ledger(
                p_ws,
                EventType.TRANSACTION_COMMITTED,
                {
                    "saga_id": saga.saga_id,
                    "tenant_id": saga.tenant_id,
                    "state": saga.state.value,
                    "ontology_snapshots": snapshots,
                    "ontology_source": source,
                },
                author=saga.author,
            )

    def mark_committed(
        self, p_ws: Any, saga: LanguageTxSagaRecord, *, evidence_id: str = ""
    ) -> None:
        """Durably transition *saga* to terminal COMMITTED state."""
        with self._lock:
            saga.state = SagaState.COMMITTED
            if evidence_id:
                saga.result_evidence_id = evidence_id
            saga.updated_at = time.time()
        if p_ws is not None:
            self._emit_ledger(
                p_ws,
                EventType.TRANSACTION_COMMITTED,
                {
                    "saga_id": saga.saga_id,
                    "tenant_id": saga.tenant_id,
                    "idempotency_key": saga.idempotency_key,
                    "state": SagaState.COMMITTED.value,
                    "result_evidence_id": saga.result_evidence_id,
                },
                author=saga.author,
            )

    @staticmethod
    def _coalesce_reverse_entries(
        entries: list[ScopedItemJournalEntry],
    ) -> list[ScopedItemJournalEntry]:
        """Coalesce multi-batch edits per item keeping earliest before-image & latest after-digest."""
        by_key: dict[tuple[str, str], ScopedItemJournalEntry] = {}
        order: list[tuple[str, str]] = []
        for entry in entries:
            k = (entry.item_kind, entry.item_id)
            if k not in by_key:
                by_key[k] = ScopedItemJournalEntry(
                    item_kind=entry.item_kind,
                    item_id=entry.item_id,
                    op_kind=entry.op_kind,
                    had_before=entry.had_before,
                    before_dump=entry.before_dump,
                    before_digest=entry.before_digest,
                    committed_digest=entry.committed_digest,
                    cascaded_edges=list(entry.cascaded_edges),
                    batch_index=entry.batch_index,
                )
                order.append(k)
            else:
                prev = by_key[k]
                prev.op_kind = entry.op_kind
                prev.committed_digest = entry.committed_digest
                if entry.cascaded_edges and not prev.cascaded_edges:
                    prev.cascaded_edges = list(entry.cascaded_edges)
        return [by_key[k] for k in reversed(order)]

    @staticmethod
    def _current_item_digest(p_ws: Any, item_kind: str, item_id: str) -> tuple[bool, str]:
        p_graph = getattr(p_ws, "graph", None)
        if p_graph is None:
            return False, ""
        if item_kind == "node":
            cur = p_graph.get_node(item_id)
        else:
            cur = (
                p_graph.get_edge(item_id)
                if hasattr(p_graph, "get_edge")
                else getattr(p_graph, "edges", {}).get(item_id)
            )
        if cur is None:
            return False, ""
        return True, canonical_item_digest(_serialize_model(cur))

    @classmethod
    def _evaluate_cas(
        cls, p_ws: Any, entries: list[ScopedItemJournalEntry]
    ) -> tuple[list[ScopedItemJournalEntry], list[tuple[ScopedItemJournalEntry, str, str]]]:
        """Partition *entries* into CAS-safe items vs concurrent-conflict items."""
        safe: list[ScopedItemJournalEntry] = []
        conflicts: list[tuple[ScopedItemJournalEntry, str, str]] = []
        for entry in entries:
            exists, observed_digest = cls._current_item_digest(p_ws, entry.item_kind, entry.item_id)
            if not entry.had_before:
                # Created by this saga: delete only if untouched since this saga wrote it (or already absent)
                if not exists:
                    continue
                if entry.committed_digest and observed_digest != entry.committed_digest:
                    conflicts.append((entry, entry.committed_digest, observed_digest))
                    continue
                safe.append(entry)
            elif entry.op_kind == "remove_node" or entry.op_kind == "remove_edge":
                # Deleted by this saga: restore only if still absent (unless already identical to before_dump)
                if exists and observed_digest != entry.before_digest:
                    conflicts.append((entry, entry.before_digest, observed_digest))
                    continue
                if exists and observed_digest == entry.before_digest:
                    continue
                safe.append(entry)
            else:
                # Modified by this saga: restore only if current state matches what this saga committed
                if not exists:
                    conflicts.append((entry, entry.committed_digest, "<missing>"))
                    continue
                if entry.committed_digest and observed_digest != entry.committed_digest:
                    conflicts.append((entry, entry.committed_digest, observed_digest))
                    continue
                safe.append(entry)
        return safe, conflicts

    @staticmethod
    def _build_inverse_ops(entries: list[ScopedItemJournalEntry]) -> list[TransactionOperation]:
        """Convert CAS-safe journal entries into dependency-safe inverse operations."""
        edge_ops: list[TransactionOperation] = []
        node_ops: list[TransactionOperation] = []
        node_restore_ops: list[TransactionOperation] = []
        for entry in entries:
            if entry.item_kind == "edge":
                if entry.had_before and entry.before_dump is not None:
                    edge_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE,
                            edge_id=entry.item_id,
                            edge_data=entry.before_dump,
                        )
                    )
                else:
                    edge_ops.append(
                        TransactionOperation(
                            op=TransactionOp.REMOVE_EDGE,
                            edge_id=entry.item_id,
                        )
                    )
            else:
                if entry.had_before and entry.before_dump is not None:
                    node_restore_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=entry.item_id,
                            node_data=entry.before_dump,
                        )
                    )
                    for ced in entry.cascaded_edges:
                        ceid = str(ced.get("id", "") or "")
                        if ceid:
                            edge_ops.append(
                                TransactionOperation(
                                    op=TransactionOp.UPSERT_EDGE,
                                    edge_id=ceid,
                                    edge_data=ced,
                                )
                            )
                else:
                    node_ops.append(
                        TransactionOperation(
                            op=TransactionOp.REMOVE_NODE,
                            node_id=entry.item_id,
                        )
                    )
        # Restore nodes first before cascaded edges; remove edges before removing newly created nodes
        return [*node_restore_ops, *edge_ops, *node_ops]

    def _record_repair_required(
        self,
        p_ws: Any,
        saga: LanguageTxSagaRecord,
        repair_items: list[SagaRepairItem],
        *,
        error_detail: str,
    ) -> None:
        with self._lock:
            saga.state = SagaState.REPAIR_REQUIRED
            saga.repair_items = list(repair_items)
            saga.error_detail = error_detail
            saga.updated_at = time.time()
            existing_keys = {(r.saga_id, r.item_kind, r.item_id) for r in self._repair_queue}
            for item in repair_items:
                k = (item.saga_id, item.item_kind, item.item_id)
                if k not in existing_keys:
                    self._repair_queue.append(item)
                    existing_keys.add(k)
        if p_ws is not None:
            self._emit_ledger(
                p_ws,
                EventType.TRANSACTION_REJECTED,
                {
                    "saga_id": saga.saga_id,
                    "tenant_id": saga.tenant_id,
                    "idempotency_key": saga.idempotency_key,
                    "state": SagaState.REPAIR_REQUIRED.value,
                    "repair_items": [r.to_dict() for r in repair_items],
                    "error_detail": error_detail,
                },
                author=f"{saga.author}:repair_required",
            )

    def compensate_saga(
        self,
        p_ws: Any,
        saga: LanguageTxSagaRecord,
        *,
        ontology_store: Any = None,
        grant: Any = None,
        turn_context: Any | None = None,
        reason: str = "working_tier_commit_failed",
    ) -> tuple[bool, list[SagaRepairItem]]:
        """CAS-safely compensate ONLY items written by *saga*. Never mutates concurrent writes."""
        if p_ws is None:
            with self._lock:
                saga.state = SagaState.COMPENSATED
            return True, []

        with self._lock:
            if saga.state == SagaState.COMPENSATED:
                return True, []
            saga.state = SagaState.COMPENSATING
            saga.updated_at = time.time()

        self._emit_ledger(
            p_ws,
            EventType.TRANSACTION_COMPENSATED,
            {
                "saga_id": saga.saga_id,
                "tenant_id": saga.tenant_id,
                "state": SagaState.COMPENSATING.value,
                "reason": reason,
            },
            author=f"{saga.author}:compensate",
        )

        repair_items: list[SagaRepairItem] = []

        # 1. Compensate dependent ontology-store rows touched by this saga (if any)
        if (
            ontology_store is not None
            and saga.ontology_snapshots
            and callable(getattr(ontology_store, "compensate_records", None))
        ):
            try:
                _, onto_conflicts = ontology_store.compensate_records(
                    saga.ontology_snapshots,
                    expected_source=saga.ontology_source or saga.author,
                )
                for c in onto_conflicts:
                    repair_items.append(
                        SagaRepairItem(
                            saga_id=saga.saga_id,
                            tenant_id=saga.tenant_id,
                            item_kind=str(c.get("item_kind", "ontology")),
                            item_id=str(c.get("item_id", "")),
                            reason=str(c.get("reason", "cas_conflict:ontology_store")),
                        )
                    )
            except Exception as exc:
                repair_items.append(
                    SagaRepairItem(
                        saga_id=saga.saga_id,
                        tenant_id=saga.tenant_id,
                        item_kind="ontology_store",
                        item_id=saga.ontology_source or "ontology",
                        reason=f"ontology_compensation_failed:{exc}",
                    )
                )

        # 2. Compensate persistent graph items with atomic CAS storage_precondition
        ordered_entries = self._coalesce_reverse_entries(saga.entries)
        if ordered_entries:
            from hbllm.hcir.language.core.turn_context import commit_language_operations

            def _atomic_compensate(target_entries: list[ScopedItemJournalEntry]) -> None:
                ops = self._build_inverse_ops(target_entries)
                if not ops:
                    return
                cas_box: dict[str, Any] = {}

                def _cas_precondition() -> None:
                    safe_now, conflicts_now = self._evaluate_cas(p_ws, target_entries)
                    if conflicts_now:
                        cas_box["conflicts"] = conflicts_now
                        cas_box["safe_entries"] = safe_now
                        raise _SagaCasConflictError(conflicts_now, safe_now)

                tx = commit_language_operations(
                    p_ws,
                    ops,
                    turn_context=turn_context,
                    author=f"{saga.author}:compensate",
                    capability_name="language.persistent_compensate",
                    tenant_id=saga.tenant_id,
                    grant=grant,
                    metadata={"saga_id": saga.saga_id, "compensating_reason": reason},
                    storage_precondition=_cas_precondition,
                )
                if cas_box.get("conflicts"):
                    raise _SagaCasConflictError(
                        cas_box["conflicts"], cas_box.get("safe_entries", [])
                    )
                if not getattr(tx, "is_committed", False):
                    rej = str(getattr(tx, "rejection_reason", None) or "compensation_rejected")
                    raise HCIRPersistenceError(str(getattr(tx, "id", "") or ""), rej)

            try:
                _atomic_compensate(ordered_entries)
            except _SagaCasConflictError as cas_err:
                for entry, exp_d, obs_d in cas_err.conflicts:
                    repair_items.append(
                        SagaRepairItem(
                            saga_id=saga.saga_id,
                            tenant_id=saga.tenant_id,
                            item_kind=entry.item_kind,
                            item_id=entry.item_id,
                            reason=f"cas_conflict:concurrent_modification:{entry.op_kind}",
                            expected_digest=exp_d,
                            observed_digest=obs_d,
                            before_dump=entry.before_dump,
                        )
                    )
                if cas_err.safe_entries:
                    try:
                        _atomic_compensate(cas_err.safe_entries)
                    except Exception as exc2:
                        repair_items.append(
                            SagaRepairItem(
                                saga_id=saga.saga_id,
                                tenant_id=saga.tenant_id,
                                item_kind="saga_batch",
                                item_id=saga.saga_id,
                                reason=f"partial_compensation_failed:{exc2}",
                            )
                        )
            except Exception as exc:
                repair_items.append(
                    SagaRepairItem(
                        saga_id=saga.saga_id,
                        tenant_id=saga.tenant_id,
                        item_kind="saga_batch",
                        item_id=saga.saga_id,
                        reason=f"compensation_commit_failed:{exc}",
                    )
                )

        if repair_items:
            detail = "; ".join(f"{r.item_kind}:{r.item_id}={r.reason}" for r in repair_items)
            self._record_repair_required(p_ws, saga, repair_items, error_detail=detail)
            return False, repair_items

        with self._lock:
            saga.state = SagaState.COMPENSATED
            saga.updated_at = time.time()
        self._emit_ledger(
            p_ws,
            EventType.TRANSACTION_COMPENSATED,
            {
                "saga_id": saga.saga_id,
                "tenant_id": saga.tenant_id,
                "idempotency_key": saga.idempotency_key,
                "state": SagaState.COMPENSATED.value,
                "reason": reason,
            },
            author=f"{saga.author}:compensate",
        )
        return True, []

    def reconcile_incomplete_sagas(
        self,
        p_ws: Any,
        *,
        working_ws: Any = None,
        ontology_store: Any = None,
        grant: Any = None,
        turn_context: Any | None = None,
    ) -> dict[str, int]:
        """Recover interrupted sagas from durable EventStore after crash/restart."""
        if p_ws is None:
            return {"committed": 0, "compensated": 0, "repair_required": 0}
        self.hydrate_from_workspace(p_ws, force=True)
        with self._lock:
            pending = [
                s for s in self._sagas.values() if s.state.value not in _TERMINAL_SAGA_STATES
            ]
        summary = {"committed": 0, "compensated": 0, "repair_required": 0}
        w_graph = getattr(working_ws, "graph", None) if working_ws is not None else None
        for saga in pending:
            # If working tier already committed the resulting EvidenceNode, finalize cleanly
            if (
                saga.state == SagaState.PERSISTENT_COMMITTED
                and saga.result_evidence_id
                and w_graph is not None
                and w_graph.get_node(saga.result_evidence_id) is not None
            ):
                self.mark_committed(p_ws, saga, evidence_id=saga.result_evidence_id)
                summary["committed"] += 1
                continue
            ok, _ = self.compensate_saga(
                p_ws,
                saga,
                ontology_store=ontology_store,
                grant=grant,
                turn_context=turn_context,
                reason="startup_crash_recovery",
            )
            if ok:
                summary["compensated"] += 1
            else:
                summary["repair_required"] += 1
        return summary


__all__ = [
    "CrossTierSagaCoordinator",
    "LanguageTxSagaRecord",
    "SagaRepairItem",
    "SagaState",
    "ScopedItemJournalEntry",
    "canonical_item_digest",
]
