"""Cross-tier transfer contracts, locks, and durable ownership evidence verification."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hbllm.hcir.stores import EventType, IEventStore, InMemoryEventStore
from hbllm.hcir.tier_types import WorkspaceTier
from hbllm.hcir.transactions import TransactionOp
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)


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


def store_lock_key(store: Any) -> tuple[bool, str]:
    """Return canonical ``(is_file_backed, resolved_key)`` for deadlock-free lock ordering."""
    raw = getattr(store, "_db_path", None) or getattr(store, "db_path", None)
    if raw is not None:
        return (True, str(Path(raw).resolve()))
    return (False, f"mem:{id(store)}")


def assert_no_aliased_sqlite_stores(
    source_ws: HCIRWorkspaceState, dest_ws: HCIRWorkspaceState
) -> None:
    """Fail closed when two distinct SQLite event stores alias the same database file."""
    src_store = source_ws.event_store
    dest_store = dest_ws.event_store
    if src_store is None or dest_store is None or src_store is dest_store:
        return
    is_f_src, key_src = store_lock_key(src_store)
    is_f_dest, key_dest = store_lock_key(dest_store)
    if is_f_src and is_f_dest and key_src == key_dest:
        raise RuntimeError(
            "Distinct SQLite event store instances alias the same database file; "
            "cross-tier transfer fencing is unsupported for aliased connections"
        )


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
        is_file, resolved = store_lock_key(store) if store is not None else (False, "")
        if is_file:
            db_paths.add(resolved)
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


def has_source_remove_evidence(
    source_ws: HCIRWorkspaceState,
    node_id: str,
    *,
    after_seq: int,
    transfer_id: str | None = None,
) -> bool:
    """Confirm durable matching transfer TRANSACTION_COMMITTED contains explicit REMOVE_NODE op."""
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
                if not isinstance(node_ids, (list, tuple, set)) or node_id not in node_ids:
                    continue
            return True
    return False


def confirm_dest_transfer_evidence(dest_ws: HCIRWorkspaceState, intent: TierTransferIntent) -> bool:
    """Prove destination node exists, matches digest, and has unconditional transfer tx ownership."""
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
