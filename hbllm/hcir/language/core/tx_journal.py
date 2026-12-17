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


def canonical_request_digest(payload: Any) -> str:
    """Return deterministic SHA-256 hex digest for an idempotency payload."""
    raw = json.dumps(_canonicalize_value(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _op_node_id(op: TransactionOperation) -> str:
    if op.node_id:
        return str(op.node_id)
    if isinstance(op.node_data, dict) and op.node_data.get("id"):
        return str(op.node_data["id"])
    node_obj = getattr(op, "node", None)
    if node_obj is not None and getattr(node_obj, "id", None):
        return str(node_obj.id)
    return ""


def _op_edge_id(op: TransactionOperation) -> str:
    if op.edge_id:
        return str(op.edge_id)
    if isinstance(op.edge_data, dict) and op.edge_data.get("id"):
        return str(op.edge_data["id"])
    edge_obj = getattr(op, "edge", None)
    if edge_obj is not None and getattr(edge_obj, "id", None):
        return str(edge_obj.id)
    return ""


def _expected_post_digest(p_ws: Any, op: TransactionOperation, existing_obj: Any) -> str:
    """Compute exact post-commit canonical item digest inside TransactionManager batch lock."""
    op_kind = op.op
    if op_kind in (TransactionOp.REMOVE_NODE, TransactionOp.REMOVE_EDGE):
        return ""
    if op_kind in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE):
        raw = dict(op.node_data or {})
        nid = _op_node_id(op)
        if "id" not in raw and nid:
            raw["id"] = nid
        tm = getattr(p_ws, "transaction_manager", None) if p_ws is not None else None
        deser = getattr(tm, "_deserialize_node", None) if tm is not None else None
        if callable(deser):
            try:
                return canonical_item_digest(_serialize_model(deser(raw)))
            except (TypeError, ValueError, KeyError) as exc:
                logger.debug("Post-digest model validation fallback for %s: %s", nid, exc)
        return canonical_item_digest(raw)
    if op_kind == TransactionOp.MODIFY_NODE:
        changes = op.changes or op.node_data or {}
        if existing_obj is not None:
            base = _serialize_model(existing_obj) or {}
            base.update(changes)
            try:
                rebuilt = type(existing_obj).model_validate(base)
                return canonical_item_digest(_serialize_model(rebuilt))
            except Exception:
                return canonical_item_digest(base)
        return ""
    if op_kind in (TransactionOp.ADD_EDGE, TransactionOp.UPSERT_EDGE):
        from hbllm.hcir.graph import HCIREdge

        raw_e = dict(op.edge_data or {})
        eid = _op_edge_id(op)
        if "id" not in raw_e and eid:
            raw_e["id"] = eid
        try:
            edge_m = HCIREdge.model_validate(raw_e)
            return canonical_item_digest(_serialize_model(edge_m))
        except Exception:
            return canonical_item_digest(raw_e)
    return ""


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
    step_tag: str = ""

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
            "step_tag": self.step_tag,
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
            step_tag=str(data.get("step_tag", "") or ""),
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
    principal_id: str = ""
    workspace_id: str = ""
    request_digest: str = ""
    planned_evidence_id: str = ""
    is_durable: bool = True
    author: str = "hcir_language_gateway"
    before_version: int = 0
    after_version: int = 0
    step_tx_ids: list[str] = field(default_factory=list)
    step_tags: list[str] = field(default_factory=list)
    entries: list[ScopedItemJournalEntry] = field(default_factory=list)
    ontology_snapshots: dict[str, Any] = field(default_factory=dict)
    ontology_source: str = ""
    repair_items: list[SagaRepairItem] = field(default_factory=list)
    result_evidence_id: str = ""
    error_detail: str = ""
    inverse_committed: bool = False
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
        self._idempotency_index: dict[tuple[str, str, str, str], str] = {}
        self._repair_queue: list[SagaRepairItem] = []
        self._hydrated_store_ids: set[int] = set()
        self._key_locks: dict[tuple[str, str, str, str], threading.Lock] = {}

    def key_lock(
        self,
        *,
        tenant_id: str,
        principal_id: str = "",
        workspace_id: str = "",
        idempotency_key: str = "",
    ) -> threading.Lock:
        """Per-(tenant, principal, workspace, idempotency_key) mutex serializing concurrent retries."""
        k = (
            tenant_id or "default",
            principal_id or "",
            workspace_id or "",
            idempotency_key.strip(),
        )
        with self._lock:
            lk = self._key_locks.get(k)
            if lk is None:
                lk = threading.Lock()
                self._key_locks[k] = lk
            return lk

    @staticmethod
    def _is_durable_workspace(p_ws: Any) -> bool:
        if p_ws is None:
            return False
        store = getattr(p_ws, "event_store", None)
        snap_mgr = getattr(p_ws, "snapshot_manager", None)
        return store is not None and callable(getattr(snap_mgr, "record_kernel_event", None))

    @staticmethod
    def _ws_id(p_ws: Any) -> str:
        if p_ws is None:
            return ""
        return str(
            getattr(p_ws, "workspace_id", None)
            or getattr(p_ws, "id", None)
            or getattr(getattr(p_ws, "graph", None), "id", "")
            or ""
        )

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
            if must_succeed:
                raise HCIRPersistenceError(
                    "", f"Durable saga ledger unavailable for {payload.get('saga_id')}"
                )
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
                    EventType.TRANSACTION_COMPENSATED,
                    EventType.TRANSACTION_REJECTED,
                ]
            )
        except Exception as exc:
            logger.warning("Could not hydrate language saga ledger: %s", exc)
            return 0

        by_saga: dict[str, LanguageTxSagaRecord] = {}
        committed_tx_markers: dict[str, set[str]] = {}
        seen_entry_keys: dict[str, set[tuple[str, str, str, int]]] = {}
        is_dur = self._is_durable_workspace(p_ws)

        for ev in events:
            data = getattr(ev, "data", None)
            if not isinstance(data, dict):
                continue
            # Also track canonical TransactionManager commit markers carrying language_tx_saga_id
            ev_meta = data.get("metadata") if isinstance(data.get("metadata"), dict) else None
            if ev_meta and ev_meta.get("language_tx_saga_id") and not data.get("language_tx_saga"):
                m_sid = str(ev_meta["language_tx_saga_id"])
                m_tag = str(ev_meta.get("language_tx_step_tag", "") or "")
                committed_tx_markers.setdefault(m_sid, set()).add(m_tag)
                rec_m = by_saga.get(m_sid)
                if rec_m is not None:
                    if data.get("tx_id") and str(data["tx_id"]) not in rec_m.step_tx_ids:
                        rec_m.step_tx_ids.append(str(data["tx_id"]))
                    if rec_m.state == SagaState.PREPARED:
                        rec_m.state = SagaState.PERSISTENT_COMMITTED
                continue

            if not data.get("language_tx_saga"):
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
                    principal_id=str(data.get("principal_id", "") or ""),
                    workspace_id=str(data.get("workspace_id", "") or ""),
                    request_digest=str(data.get("request_digest", "") or ""),
                    planned_evidence_id=str(data.get("planned_evidence_id", "") or ""),
                    is_durable=bool(data.get("is_durable", is_dur)),
                    author=str(
                        data.get("author", "hcir_language_gateway") or "hcir_language_gateway"
                    ),
                    before_version=int(data.get("before_version", 0) or 0),
                    created_at=float(getattr(ev, "timestamp", time.time())),
                )
                by_saga[sid] = rec
            if data.get("phase") == "INVERSE_COMMITTED":
                rec.inverse_committed = True
            if "state" in data:
                try:
                    rec.state = SagaState(str(data["state"]))
                except ValueError:
                    pass
            if data.get("idempotency_key"):
                rec.idempotency_key = str(data["idempotency_key"])
            if data.get("principal_id"):
                rec.principal_id = str(data["principal_id"])
            if data.get("workspace_id"):
                rec.workspace_id = str(data["workspace_id"])
            if data.get("request_digest"):
                rec.request_digest = str(data["request_digest"])
            if data.get("planned_evidence_id"):
                rec.planned_evidence_id = str(data["planned_evidence_id"])
            if "after_version" in data:
                rec.after_version = int(data["after_version"] or 0)
            if data.get("tx_id"):
                tx_id = str(data["tx_id"])
                if tx_id not in rec.step_tx_ids:
                    rec.step_tx_ids.append(tx_id)
            if data.get("step_tag"):
                stag = str(data["step_tag"])
                if stag not in rec.step_tags:
                    rec.step_tags.append(stag)
            if isinstance(data.get("entries"), list):
                es_seen = seen_entry_keys.setdefault(sid, set())
                for raw_e in data["entries"]:
                    if isinstance(raw_e, dict):
                        ent = ScopedItemJournalEntry.from_dict(raw_e)
                        ek = (ent.step_tag, ent.item_kind, ent.item_id, ent.batch_index)
                        if ek not in es_seen:
                            es_seen.add(ek)
                            rec.entries.append(ent)
                        else:
                            # Update committed_digest if post-commit batch fills it in
                            for prev_e in rec.entries:
                                if (
                                    prev_e.step_tag,
                                    prev_e.item_kind,
                                    prev_e.item_id,
                                    prev_e.batch_index,
                                ) == ek and ent.committed_digest:
                                    prev_e.committed_digest = ent.committed_digest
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

        for sid, rec in by_saga.items():
            if rec.state == SagaState.PREPARED and (rec.entries or sid in committed_tx_markers):
                rec.state = SagaState.PERSISTENT_COMMITTED

        loaded = 0
        with self._lock:
            for sid, rec in by_saga.items():
                if sid not in self._sagas or self._sagas[sid].updated_at <= rec.updated_at:
                    self._sagas[sid] = rec
                    loaded += 1
                if rec.idempotency_key:
                    self._idempotency_index[
                        (rec.tenant_id, rec.principal_id, rec.workspace_id, rec.idempotency_key)
                    ] = sid
                    # Fallback index key for legacy records without principal/workspace metadata
                    if rec.principal_id or rec.workspace_id:
                        self._idempotency_index.setdefault(
                            (rec.tenant_id, "", "", rec.idempotency_key), sid
                        )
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

    def _lookup_prior_saga_unlocked(
        self,
        *,
        tenant_id: str,
        principal_id: str,
        workspace_id: str,
        idempotency_key: str,
    ) -> LanguageTxSagaRecord | None:
        for k in (
            (tenant_id, principal_id, workspace_id, idempotency_key),
            (tenant_id, principal_id, "", idempotency_key),
            (tenant_id, "", workspace_id, idempotency_key),
            (tenant_id, "", "", idempotency_key),
        ):
            sid = self._idempotency_index.get(k)
            if sid and sid in self._sagas:
                return self._sagas[sid]
        return None

    def check_idempotent(
        self,
        p_ws: Any,
        working_ws: Any,
        *,
        idempotency_key: str,
        tenant_id: str,
        principal_id: str = "",
        workspace_id: str = "",
        request_digest: str = "",
        ontology_store: Any = None,
        grant: Any = None,
        turn_context: Any | None = None,
    ) -> Any | None:
        """Check prior saga for *idempotency_key*; return existing EvidenceNode or reconcile incomplete attempts."""
        key = idempotency_key.strip()
        if not key:
            return None
        eff_ws_id = workspace_id or self._ws_id(p_ws)
        self.hydrate_from_workspace(p_ws)
        with self._lock:
            prior = self._lookup_prior_saga_unlocked(
                tenant_id=tenant_id or "default",
                principal_id=principal_id,
                workspace_id=eff_ws_id,
                idempotency_key=key,
            )
            if prior is None:
                self.hydrate_from_workspace(p_ws, force=True)
                prior = self._lookup_prior_saga_unlocked(
                    tenant_id=tenant_id or "default",
                    principal_id=principal_id,
                    workspace_id=eff_ws_id,
                    idempotency_key=key,
                )
        if prior is None:
            return None
        if prior.request_digest and request_digest and prior.request_digest != request_digest:
            raise HCIRPersistenceError(
                prior.step_tx_ids[-1] if prior.step_tx_ids else "",
                f"idempotency_key '{key}' reused with conflicting payload digest for saga {prior.saga_id}",
            )
        w_graph = getattr(working_ws, "graph", None)
        if prior.state == SagaState.COMMITTED:
            target_ev_id = prior.result_evidence_id or prior.planned_evidence_id
            if target_ev_id and w_graph is not None:
                ev = w_graph.get_node(target_ev_id)
                if ev is not None:
                    return ev
            return None
        if prior.state == SagaState.REPAIR_REQUIRED:
            raise HCIRPersistenceError(
                prior.step_tx_ids[-1] if prior.step_tx_ids else "",
                f"idempotency_key '{key}' blocked in REPAIR_REQUIRED state for saga {prior.saga_id}",
            )
        # Reconcile if working commit actually landed with matching saga marker before crash
        planned_id = prior.result_evidence_id or prior.planned_evidence_id
        if prior.state == SagaState.PERSISTENT_COMMITTED and planned_id and w_graph is not None:
            ev_existing = w_graph.get_node(planned_id)
            if ev_existing is not None and (
                getattr(ev_existing, "properties", {}).get("tx_saga_id")
                in ("", None, prior.saga_id)
            ):
                self.mark_committed(p_ws, prior, evidence_id=planned_id)
                return ev_existing
        if prior.state in (
            SagaState.PREPARED,
            SagaState.PERSISTENT_COMMITTED,
            SagaState.COMPENSATING,
        ):
            ok_rec, _rep = self.compensate_saga(
                p_ws,
                prior,
                ontology_store=ontology_store,
                grant=grant,
                turn_context=turn_context,
                reason=f"reconcile_incomplete_prior_attempt:{prior.saga_id}",
            )
            if not ok_rec:
                raise HCIRPersistenceError(
                    prior.step_tx_ids[-1] if prior.step_tx_ids else "",
                    f"Prior incomplete saga {prior.saga_id} entered REPAIR_REQUIRED: {prior.error_detail}",
                )
        return None

    def begin_saga(
        self,
        p_ws: Any,
        *,
        tenant_id: str,
        idempotency_key: str = "",
        principal_id: str = "",
        workspace_id: str = "",
        request_digest: str = "",
        planned_evidence_id: str = "",
        author: str = "hcir_language_gateway",
    ) -> LanguageTxSagaRecord:
        """Create and durably prepare a new transaction-scoped cross-tier saga."""
        saga_id = f"lsaga_{uuid.uuid4().hex[:14]}"
        before_ver = int(getattr(p_ws, "current_version", 0) or 0) if p_ws is not None else 0
        eff_ws_id = workspace_id or self._ws_id(p_ws)
        is_dur = self._is_durable_workspace(p_ws)
        rec = LanguageTxSagaRecord(
            saga_id=saga_id,
            tenant_id=tenant_id or "default",
            state=SagaState.PREPARED,
            idempotency_key=idempotency_key.strip(),
            principal_id=principal_id.strip(),
            workspace_id=eff_ws_id,
            request_digest=request_digest.strip(),
            planned_evidence_id=planned_evidence_id.strip(),
            is_durable=is_dur,
            author=author,
            before_version=before_ver,
            after_version=before_ver,
        )
        if p_ws is not None:
            self._emit_ledger(
                p_ws,
                EventType.TRANSACTION_COMMITTED,
                {
                    "saga_id": saga_id,
                    "tenant_id": rec.tenant_id,
                    "idempotency_key": rec.idempotency_key,
                    "principal_id": rec.principal_id,
                    "workspace_id": rec.workspace_id,
                    "request_digest": rec.request_digest,
                    "planned_evidence_id": rec.planned_evidence_id,
                    "is_durable": is_dur,
                    "state": SagaState.PREPARED.value,
                    "before_version": before_ver,
                    "author": author,
                },
                author=author,
                must_succeed=is_dur,
            )
        with self._lock:
            self._sagas[saga_id] = rec
            if rec.idempotency_key:
                self._idempotency_index[
                    (rec.tenant_id, rec.principal_id, rec.workspace_id, rec.idempotency_key)
                ] = saga_id
                self._idempotency_index[(rec.tenant_id, "", "", rec.idempotency_key)] = saga_id
        return rec

    @staticmethod
    def capture_before_images(
        p_ws: Any,
        operations: list[TransactionOperation],
        *,
        compute_expected_post: bool = False,
        step_tag: str = "",
    ) -> list[ScopedItemJournalEntry]:
        """Capture exact pre-images ONLY for nodes and edges touched by *operations*."""
        p_graph = getattr(p_ws, "graph", None) if p_ws is not None else None
        entries: list[ScopedItemJournalEntry] = []
        seen: set[tuple[str, str]] = set()
        for op in operations:
            op_name = getattr(op.op, "value", str(op.op)).lower()
            nid = _op_node_id(op)
            if nid:
                key = ("node", nid)
                if key not in seen:
                    seen.add(key)
                    existing = p_graph.get_node(nid) if p_graph is not None else None
                    before_dump = _serialize_model(existing)
                    cascaded: list[dict[str, Any]] = []
                    if (
                        existing is not None
                        and op.op == TransactionOp.REMOVE_NODE
                        and p_graph is not None
                    ):
                        seen_e: set[str] = set()
                        for edge in list(p_graph.edges_from(nid)) + list(p_graph.edges_to(nid)):
                            if edge.id not in seen_e:
                                seen_e.add(edge.id)
                                edump = _serialize_model(edge)
                                if edump is not None:
                                    cascaded.append(edump)
                    post_d = (
                        _expected_post_digest(p_ws, op, existing) if compute_expected_post else ""
                    )
                    entries.append(
                        ScopedItemJournalEntry(
                            item_kind="node",
                            item_id=nid,
                            op_kind=op_name,
                            had_before=before_dump is not None,
                            before_dump=before_dump,
                            before_digest=canonical_item_digest(before_dump),
                            committed_digest=post_d,
                            cascaded_edges=cascaded,
                            step_tag=step_tag,
                        )
                    )
            eid = _op_edge_id(op)
            if eid:
                key = ("edge", eid)
                if key not in seen:
                    seen.add(key)
                    existing_e = (
                        p_graph.get_edge(eid)
                        if p_graph is not None and hasattr(p_graph, "get_edge")
                        else getattr(p_graph, "edges", {}).get(eid)
                        if p_graph is not None
                        else None
                    )
                    before_dump = _serialize_model(existing_e)
                    post_d = (
                        _expected_post_digest(p_ws, op, existing_e) if compute_expected_post else ""
                    )
                    entries.append(
                        ScopedItemJournalEntry(
                            item_kind="edge",
                            item_id=eid,
                            op_kind=op_name,
                            had_before=before_dump is not None,
                            before_dump=before_dump,
                            before_digest=canonical_item_digest(before_dump),
                            committed_digest=post_d,
                            step_tag=step_tag,
                        )
                    )
        return entries

    def prepare_batch_in_lock(
        self,
        p_ws: Any,
        saga: LanguageTxSagaRecord,
        operations: list[TransactionOperation],
        *,
        expected_before_digests: dict[tuple[str, str], str] | None = None,
        step_tag: str = "",
    ) -> list[ScopedItemJournalEntry]:
        """Run inside TransactionManager batch lock: check CAS, capture before+post images, and emit atomic WAL."""
        eff_tag = step_tag or f"step_{uuid.uuid4().hex[:10]}"
        entries = self.capture_before_images(
            p_ws, operations, compute_expected_post=True, step_tag=eff_tag
        )
        if expected_before_digests:
            for ent in entries:
                ek = (ent.item_kind, ent.item_id)
                if ek in expected_before_digests:
                    exp_d = expected_before_digests[ek]
                    if ent.before_digest != exp_d:
                        raise HCIRPersistenceError(
                            "",
                            f"concurrent_modification_before_commit:{ent.item_kind}:{ent.item_id}",
                        )
        batch_idx = len(saga.step_tx_ids)
        for ent in entries:
            ent.batch_index = batch_idx
        if p_ws is not None and entries:
            self._emit_ledger(
                p_ws,
                EventType.TRANSACTION_COMMITTED,
                {
                    "saga_id": saga.saga_id,
                    "tenant_id": saga.tenant_id,
                    "idempotency_key": saga.idempotency_key,
                    "phase": "PREPARED_BATCH",
                    "step_tag": eff_tag,
                    "state": SagaState.PREPARED.value,
                    "entries": [e.to_dict() for e in entries],
                },
                author=saga.author,
                must_succeed=saga.is_durable,
            )
        with self._lock:
            if eff_tag not in saga.step_tags:
                saga.step_tags.append(eff_tag)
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
            if not entry.step_tag:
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
            if tx_id and tx_id not in saga.step_tx_ids:
                saga.step_tx_ids.append(tx_id)
            saga.after_version = after_ver
            existing_k = {(e.step_tag, e.item_kind, e.item_id, e.batch_index) for e in saga.entries}
            for e in prepared_entries:
                k = (e.step_tag, e.item_kind, e.item_id, e.batch_index)
                if k not in existing_k:
                    saga.entries.append(e)
                    existing_k.add(k)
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
                must_succeed=saga.is_durable,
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
                must_succeed=saga.is_durable,
            )

    def mark_committed(
        self, p_ws: Any, saga: LanguageTxSagaRecord, *, evidence_id: str = ""
    ) -> None:
        """Durably transition *saga* to terminal COMMITTED state."""
        target_ev = evidence_id or saga.result_evidence_id or saga.planned_evidence_id
        if p_ws is not None:
            self._emit_ledger(
                p_ws,
                EventType.TRANSACTION_COMMITTED,
                {
                    "saga_id": saga.saga_id,
                    "tenant_id": saga.tenant_id,
                    "idempotency_key": saga.idempotency_key,
                    "state": SagaState.COMMITTED.value,
                    "result_evidence_id": target_ev,
                },
                author=saga.author,
                must_succeed=saga.is_durable,
            )
        with self._lock:
            saga.state = SagaState.COMMITTED
            if target_ev:
                saga.result_evidence_id = target_ev
            saga.updated_at = time.time()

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
        cls,
        p_ws: Any,
        entries: list[ScopedItemJournalEntry],
        *,
        allow_already_restored: bool = False,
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
            elif entry.op_kind in ("remove_node", "remove_edge"):
                # Deleted by this saga: restore only if still absent (unless already identical to before_dump)
                if exists and observed_digest != entry.before_digest:
                    conflicts.append((entry, entry.before_digest, observed_digest))
                    continue
                if exists and observed_digest == entry.before_digest:
                    continue
                safe.append(entry)
            else:
                # Modified by this saga: restore only if current state matches committed_digest
                if allow_already_restored and exists and observed_digest == entry.before_digest:
                    continue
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
            try:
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
                    must_succeed=saga.is_durable,
                )
            except HCIRPersistenceError as exc:
                logger.error(
                    "Failed persisting REPAIR_REQUIRED ledger for %s: %s", saga.saga_id, exc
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
            was_compensating = saga.state == SagaState.COMPENSATING or saga.inverse_committed
            saga.state = SagaState.COMPENSATING
            saga.updated_at = time.time()

        try:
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
                must_succeed=saga.is_durable,
            )
        except HCIRPersistenceError as exc:
            err_item = SagaRepairItem(
                saga_id=saga.saga_id,
                tenant_id=saga.tenant_id,
                item_kind="ledger",
                item_id=saga.saga_id,
                reason=f"compensation_ledger_unavailable:{exc}",
            )
            self._record_repair_required(p_ws, saga, [err_item], error_detail=str(exc))
            return False, [err_item]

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
                cas_box: dict[str, Any] = {}
                # Pre-screen for already-restored entries if resuming COMPENSATING after inverse crash
                pre_safe, pre_conflicts = self._evaluate_cas(
                    p_ws, target_entries, allow_already_restored=was_compensating
                )
                if pre_conflicts:
                    raise _SagaCasConflictError(pre_conflicts, pre_safe)
                if not pre_safe:
                    return
                ops = self._build_inverse_ops(pre_safe)
                if not ops:
                    return

                def _cas_precondition() -> None:
                    safe_now, conflicts_now = self._evaluate_cas(
                        p_ws, pre_safe, allow_already_restored=was_compensating
                    )
                    if conflicts_now:
                        cas_box["conflicts"] = conflicts_now
                        cas_box["safe_entries"] = safe_now
                        raise _SagaCasConflictError(conflicts_now, safe_now)
                    # Record atomic INVERSE_COMMITTED marker inside the same SQLite batch transaction
                    self._emit_ledger(
                        p_ws,
                        EventType.TRANSACTION_COMPENSATED,
                        {
                            "saga_id": saga.saga_id,
                            "tenant_id": saga.tenant_id,
                            "idempotency_key": saga.idempotency_key,
                            "phase": "INVERSE_COMMITTED",
                            "state": SagaState.COMPENSATING.value,
                        },
                        author=f"{saga.author}:compensate",
                        must_succeed=saga.is_durable,
                    )

                tx = commit_language_operations(
                    p_ws,
                    ops,
                    turn_context=turn_context,
                    author=f"{saga.author}:compensate",
                    capability_name="language.persistent_compensate",
                    tenant_id=saga.tenant_id,
                    grant=grant,
                    metadata={
                        "saga_id": saga.saga_id,
                        "compensating_reason": reason,
                        "language_tx_saga_id": saga.saga_id,
                        "language_tx_phase": "compensate",
                    },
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

        try:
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
                must_succeed=saga.is_durable,
            )
        except HCIRPersistenceError as exc:
            err_item = SagaRepairItem(
                saga_id=saga.saga_id,
                tenant_id=saga.tenant_id,
                item_kind="ledger",
                item_id=saga.saga_id,
                reason=f"terminal_compensated_ledger_failed:{exc}",
            )
            self._record_repair_required(p_ws, saga, [err_item], error_detail=str(exc))
            return False, [err_item]

        with self._lock:
            saga.state = SagaState.COMPENSATED
            saga.updated_at = time.time()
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
            target_ev_id = saga.result_evidence_id or saga.planned_evidence_id
            if (
                saga.state == SagaState.PERSISTENT_COMMITTED
                and target_ev_id
                and w_graph is not None
            ):
                ev_node = w_graph.get_node(target_ev_id)
                if ev_node is not None and (
                    getattr(ev_node, "properties", {}).get("tx_saga_id") in ("", None, saga.saga_id)
                ):
                    try:
                        self.mark_committed(p_ws, saga, evidence_id=target_ev_id)
                        summary["committed"] += 1
                        continue
                    except HCIRPersistenceError:
                        summary["repair_required"] += 1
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


def persist_conceptual_assertion(
    gateway: Any,
    p_ws: Any,
    *,
    subject_name: str,
    subject_ref: Any,
    effective_obj: str,
    object_ref: Any,
    obj_desc: str,
    concept_rel: str,
    raw_sent: str,
    is_negated: bool,
    speaker: str,
    frame: Any,
    grant: Any,
    turn_context: Any | None,
    saga: LanguageTxSagaRecord | None,
) -> None:
    """Commit conceptual assertions or negations into *p_ws* with CAS WAL & saga tracking."""
    from hbllm.hcir.graph import BeliefNode, ConceptNode, HCIREdge, HCIREdgeType
    from hbllm.hcir.language.core.semantic_frame import ThematicRole
    from hbllm.hcir.language.english.morphology import singularize_noun
    from hbllm.hcir.language.reading_curriculum import (
        ExtractedProposition,
        _extract_np_modifiers,
        commit_propositions,
    )

    s_raw_clean = subject_name.lower().replace(" ", "_")
    subj_raw_surface = (getattr(subject_ref, "raw_text", "") or "").strip()
    is_proper_s_name = bool(
        subj_raw_surface
        and subj_raw_surface[0].isupper()
        and not subj_raw_surface.lower().startswith(("a ", "an ", "the "))
        and s_raw_clean.endswith(("as", "os"))
    )
    s_clean = s_raw_clean if is_proper_s_name else singularize_noun(s_raw_clean)
    o_raw_clean = effective_obj.lower().replace(" ", "_")
    o_clean = o_raw_clean if concept_rel == "has_property" else singularize_noun(o_raw_clean)

    mod_pairs: list[tuple[str, str]] = []
    if concept_rel == "is_a" and object_ref and object_ref.raw_text:
        mod_pairs.extend(_extract_np_modifiers(object_ref.raw_text))
    if concept_rel != "has_property":
        for extra_ref in (
            frame.get_role(ThematicRole.LOCATION),
            frame.get_role(ThematicRole.DESTINATION),
            frame.get_role(ThematicRole.INSTRUMENT),
        ):
            if extra_ref and extra_ref.concept_name:
                prep = str(extra_ref.properties.get("prep", "")).strip().lower()
                tgt_c = singularize_noun(extra_ref.concept_name.lower().replace(" ", "_"))
                if prep and tgt_c:
                    mod_pairs.append((prep, tgt_c))

    p_graph = getattr(p_ws, "graph", None)
    coord = gateway._tx_coordinator

    if not is_negated:
        if p_graph is not None:
            src_id = f"t4_concept_{s_clean}"
            dst_id = f"t4_concept_{o_clean}"
            retract_ops: list[TransactionOperation] = []
            exp_digests: dict[tuple[str, str], str] = {}
            foreign_neg = False
            for edge in list(p_graph.edges_from(src_id)):
                if any(t == dst_id for t in edge.targets):
                    rel = str(edge.properties.get("relation", "")).lower()
                    etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                    ed_spk = str(edge.properties.get("speaker", "") or "")
                    if etype == "contradicts" and ed_spk not in ("", speaker):
                        foreign_neg = True
                        continue
                    if etype == "contradicts" or rel in (f"not_{concept_rel}", concept_rel):
                        retract_ops.append(
                            TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=edge.id)
                        )
                        exp_digests[("edge", edge.id)] = canonical_item_digest(
                            _serialize_model(edge)
                        )
            for edge in list(p_graph.edges_from(dst_id)):
                if any(t == src_id for t in edge.targets):
                    etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                    ed_spk = str(edge.properties.get("speaker", "") or "")
                    if etype == "contradicts" and ed_spk not in ("", speaker):
                        foreign_neg = True
                        continue
                    if etype == "contradicts":
                        retract_ops.append(
                            TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=edge.id)
                        )
                        exp_digests[("edge", edge.id)] = canonical_item_digest(
                            _serialize_model(edge)
                        )
            for c_eid in (
                f"t4_contradicts_{src_id}__{dst_id}",
                f"t4_contradicts_{src_id}__{dst_id}__not_{concept_rel}",
            ):
                c_edge = p_graph.get_edge(c_eid) if getattr(p_graph, "get_edge", None) else None
                if c_edge is not None and str(c_edge.properties.get("speaker", "") or "") in (
                    "",
                    speaker,
                ):
                    retract_ops.append(
                        TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=c_eid)
                    )
                    exp_digests[("edge", c_eid)] = canonical_item_digest(_serialize_model(c_edge))
            neg_b_id = f"t4_belief_{s_clean}_not_{concept_rel}_{o_clean}"
            neg_b_node = p_graph.get_node(neg_b_id)
            if neg_b_node is not None and not foreign_neg:
                retract_ops.append(
                    TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=neg_b_id)
                )
                exp_digests[("node", neg_b_id)] = canonical_item_digest(
                    _serialize_model(neg_b_node)
                )
            if retract_ops:
                gateway._persistent_commit(
                    p_ws,
                    retract_ops,
                    grant=grant,
                    turn_context=turn_context,
                    saga=saga,
                    expected_before_digests=exp_digests,
                )

        props_to_commit = [
            ExtractedProposition(
                subject=s_clean,
                relation=concept_rel,
                obj=o_clean,
                source_file="dialogue_assertion",
                sentence=raw_sent,
                polarity=True,
                modifiers=tuple(mod_pairs),
            )
        ]
        inf_verb = (
            str(object_ref.properties.get("infinitive_verb", "")).strip().lower()
            if object_ref and object_ref.properties
            else ""
        )
        if inf_verb and concept_rel == "causes":
            for extra_o in (f"{o_clean}_{inf_verb}", inf_verb):
                props_to_commit.append(
                    ExtractedProposition(
                        subject=s_clean,
                        relation="causes",
                        obj=extra_o,
                        source_file="dialogue_assertion",
                        sentence=raw_sent,
                    )
                )
        try:
            commit_propositions(
                props_to_commit,
                p_ws,
                ontology_store=gateway._ontology_store,
                grant=grant,
                author="hcir_language_gateway",
                strict=True,
                turn_context=turn_context,
                on_batch_precondition=(
                    (
                        lambda ops, tag, _ws=p_ws, _sg=saga: coord.prepare_batch_in_lock(
                            _ws, _sg, ops, step_tag=tag
                        )
                    )
                    if saga is not None
                    else None
                ),
                on_batch_committed=(
                    (
                        lambda _ops, prep, tx, _ws=p_ws, _sg=saga: coord.record_committed_batch(
                            _ws, _sg, prep, tx
                        )
                    )
                    if saga is not None
                    else None
                ),
                on_store_prepare=(
                    (
                        lambda snaps, src, _ws=p_ws, _sg=saga: coord.record_ontology_write(
                            _ws, _sg, snaps, src
                        )
                    )
                    if saga is not None
                    else None
                ),
                on_store_committed=(
                    (
                        lambda snaps, src, _ws=p_ws, _sg=saga: coord.record_ontology_write(
                            _ws, _sg, snaps, src
                        )
                    )
                    if saga is not None
                    else None
                ),
                saga_metadata=(
                    {"language_tx_saga_id": saga.saga_id, "idempotency_key": saga.idempotency_key}
                    if saga is not None
                    else None
                ),
            )
        except HCIRPersistenceError:
            raise
        except Exception as exc:
            raise HCIRPersistenceError("", f"proposition commit failed: {exc}") from exc
        return

    # Negated assertion -> persistent concept nodes + speaker-attributed contradiction edge
    src_id = f"t4_concept_{s_clean}"
    dst_id = f"t4_concept_{o_clean}"
    tx_ops: list[TransactionOperation] = []
    neg_exp_digests: dict[tuple[str, str], str] = {}
    for term, cid in ((s_clean, src_id), (o_clean, dst_id)):
        display = term.replace("_", " ")
        existing_n = p_graph.get_node(cid) if p_graph is not None else None
        if existing_n is not None and getattr(existing_n, "definition", None):
            continue
        if existing_n is not None:
            neg_exp_digests[("node", cid)] = canonical_item_digest(_serialize_model(existing_n))
        cnode = ConceptNode(
            id=cid,
            label=display,
            domain="dialogue_negation",
            tags=["t4_negation", display],
        )
        tx_ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=cnode.id,
                node_data=cnode.model_dump(),
            )
        )
    foreign_pos = gateway._has_foreign_positive_evidence(
        subject_name, frame.predicate or "", obj_desc, speaker
    )
    if p_graph is not None and not foreign_pos:
        for edge in list(p_graph.edges_from(src_id)):
            if any(t == dst_id for t in edge.targets):
                rel = str(edge.properties.get("relation", "")).lower()
                etype = getattr(edge.edge_type, "value", str(edge.edge_type)).lower()
                mapped = gateway._predicate_to_edge_type(concept_rel)
                mapped_val = getattr(mapped, "value", "").lower() if mapped else ""
                if (rel and rel == concept_rel) or (not rel and mapped_val and etype == mapped_val):
                    tx_ops.append(
                        TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=edge.id)
                    )
                    neg_exp_digests[("edge", edge.id)] = canonical_item_digest(
                        _serialize_model(edge)
                    )
    belief_id = f"t4_belief_{s_clean}_{concept_rel}_{o_clean}"
    pos_b_node = p_graph.get_node(belief_id) if p_graph is not None else None
    if not foreign_pos and pos_b_node is not None:
        tx_ops.append(TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=belief_id))
        neg_exp_digests[("node", belief_id)] = canonical_item_digest(_serialize_model(pos_b_node))
    edge_id = (
        f"t4_contradicts_{src_id}__{dst_id}__{speaker}"
        if foreign_pos
        else f"t4_contradicts_{src_id}__{dst_id}"
    )
    contra_edge = HCIREdge(
        id=edge_id,
        edge_type=HCIREdgeType.CONTRADICTS,
        sources=[src_id],
        targets=[dst_id],
        weight=1.0,
        properties={
            "relation": f"not_{concept_rel}",
            "polarity": False,
            "source_file": "dialogue_assertion",
            "sentence": raw_sent,
            "speaker": speaker,
        },
    )
    tx_ops.append(
        TransactionOperation(
            op=TransactionOp.UPSERT_EDGE,
            edge_id=contra_edge.id,
            edge_data=contra_edge.model_dump(),
        )
    )
    bnode = BeliefNode(
        id=f"t4_belief_{s_clean}_not_{concept_rel}_{o_clean}",
        statement=f"{s_clean.replace('_', ' ')} not_{concept_rel} {o_clean.replace('_', ' ')}",
        confidence=0.98,
        tags=["t4_negation", f"not_{concept_rel}"],
        properties={"sentence": raw_sent},
    )
    tx_ops.append(
        TransactionOperation(
            op=TransactionOp.UPSERT_NODE,
            node_id=bnode.id,
            node_data=bnode.model_dump(),
        )
    )
    gateway._persistent_commit(
        p_ws,
        tx_ops,
        grant=grant,
        turn_context=turn_context,
        saga=saga,
        expected_before_digests=neg_exp_digests,
    )


__all__ = [
    "CrossTierSagaCoordinator",
    "LanguageTxSagaRecord",
    "SagaRepairItem",
    "SagaState",
    "ScopedItemJournalEntry",
    "canonical_item_digest",
]
