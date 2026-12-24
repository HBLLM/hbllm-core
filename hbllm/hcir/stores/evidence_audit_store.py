"""Persistent 3-Backend Evidence Audit Store (Phase 4A).

Persists evidence collections, execution replay records (``hcir_evidence_executions``),
and classified conflict triage + HITL ``intervention_id`` links (``hcir_evidence_conflicts``)
across ``InMemoryEvidenceAuditStore``, ``SQLiteEvidenceAuditStore``, and
``PostgresEvidenceAuditStore`` with strict multi-tenant and project isolation.
"""

from __future__ import annotations

import json
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from hbllm.hcir.stores.postgres_event_store import _open_pg_connection
from hbllm.persistence.sqlite_profiles import open_connection


class IEvidenceAuditStore(ABC):
    """Abstract durable storage contract for Evidence collections, executions & conflicts."""

    @abstractmethod
    def upsert_collection(
        self,
        tenant_id: str,
        project_id: str,
        collection_id: str,
        name: str,
        metadata: Mapping[str, Any],
        created_at: float,
        updated_at: float,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def list_collections(
        self,
        tenant_id: str,
        *,
        project_id: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]: ...

    @abstractmethod
    def save_execution(
        self,
        tenant_id: str,
        execution_id: str,
        project_id: str,
        collection_id: str,
        query: str,
        mode: str,
        recorded_at: float,
        payload: Mapping[str, Any],
    ) -> None: ...

    @abstractmethod
    def get_execution(self, tenant_id: str, execution_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def upsert_conflict(self, tenant_id: str, conflict_record: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def get_conflict(self, tenant_id: str, conflict_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def attach_conflict_intervention(
        self,
        tenant_id: str,
        conflict_id: str,
        intervention_id: str,
    ) -> bool: ...

    def commit_execution_and_conflicts(
        self,
        tenant_id: str,
        execution_id: str,
        project_id: str,
        collection_id: str,
        query: str,
        mode: str,
        recorded_at: float,
        payload: Mapping[str, Any],
        conflicts: Sequence[Mapping[str, Any]],
        *,
        expected_revisions: Mapping[str, tuple[str, str]] | None = None,
        principal_id: str = "",
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Persist an execution and its conflicts together (atomic in SQLite)."""
        del expected_revisions, principal_id
        persisted: list[dict[str, Any]] = []
        for cf in conflicts:
            self.upsert_conflict(tenant_id, cf)
            stored = self.get_conflict(tenant_id, str(cf["conflict_id"]))
            persisted.append(stored if stored is not None else dict(cf))
        self.save_execution(
            tenant_id,
            execution_id,
            project_id,
            collection_id,
            query,
            mode,
            recorded_at,
            payload,
        )
        return (True, persisted)

    def close(self) -> None:
        """Release underlying connections (no-op for in-memory stores)."""
        return None


class InMemoryEvidenceAuditStore(IEvidenceAuditStore):
    """In-memory multi-tenant ``IEvidenceAuditStore`` with strict isolation."""

    def __init__(self, *, max_executions: int = 2000) -> None:
        self._lock = threading.RLock()
        self._max_exec = max(16, int(max_executions))
        self._collections: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._executions: dict[tuple[str, str], dict[str, Any]] = {}
        self._conflicts: dict[tuple[str, str], dict[str, Any]] = {}

    def upsert_collection(
        self,
        tenant_id: str,
        project_id: str,
        collection_id: str,
        name: str,
        metadata: Mapping[str, Any],
        created_at: float,
        updated_at: float,
    ) -> dict[str, Any]:
        with self._lock:
            key = (tenant_id, project_id, collection_id)
            prev = self._collections.get(key)
            eff_created = float(prev["created_at"]) if prev is not None else float(created_at)
            rec = {
                "tenant_id": tenant_id,
                "project_id": project_id,
                "collection_id": collection_id,
                "name": str(name or (prev["name"] if prev is not None else collection_id)),
                "metadata": dict(metadata),
                "created_at": eff_created,
                "updated_at": float(updated_at),
            }
            self._collections[key] = rec
            return dict(rec)

    def list_collections(
        self,
        tenant_id: str,
        *,
        project_id: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        allowed = set(authorized_project_ids) if authorized_project_ids is not None else None
        with self._lock:
            out: list[dict[str, Any]] = []
            for (t_id, p_id, _c_id), rec in sorted(self._collections.items()):
                if t_id != tenant_id:
                    continue
                if project_id is not None and p_id != project_id:
                    continue
                if allowed is not None and p_id not in allowed:
                    continue
                out.append(dict(rec))
            return out

    def save_execution(
        self,
        tenant_id: str,
        execution_id: str,
        project_id: str,
        collection_id: str,
        query: str,
        mode: str,
        recorded_at: float,
        payload: Mapping[str, Any],
    ) -> None:
        with self._lock:
            self._executions[(tenant_id, execution_id)] = {
                **dict(payload),
                "tenant_id": tenant_id,
                "execution_id": execution_id,
                "project_id": project_id,
                "collection_id": collection_id,
                "query": query,
                "mode": mode,
                "recorded_at": float(recorded_at),
            }
            if len(self._executions) > self._max_exec:
                oldest = next(iter(self._executions))
                self._executions.pop(oldest, None)

    def get_execution(self, tenant_id: str, execution_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._executions.get((tenant_id, execution_id))
            return dict(rec) if rec is not None else None

    def upsert_conflict(self, tenant_id: str, conflict_record: Mapping[str, Any]) -> None:
        cid = str(conflict_record["conflict_id"])
        with self._lock:
            prev = self._conflicts.get((tenant_id, cid))
            existing_intv = prev.get("intervention_id") if prev is not None else None
            stored = dict(conflict_record)
            stored["tenant_id"] = tenant_id
            if not stored.get("intervention_id") and existing_intv:
                stored["intervention_id"] = existing_intv
            self._conflicts[(tenant_id, cid)] = stored

    def get_conflict(self, tenant_id: str, conflict_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._conflicts.get((tenant_id, conflict_id))
            return dict(rec) if rec is not None else None

    def attach_conflict_intervention(
        self,
        tenant_id: str,
        conflict_id: str,
        intervention_id: str,
    ) -> bool:
        with self._lock:
            rec = self._conflicts.get((tenant_id, conflict_id))
            if rec is None:
                return False
            rec["intervention_id"] = str(intervention_id)
            return True


_SQLITE_DDL = """
CREATE TABLE IF NOT EXISTS hcir_evidence_collections (
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    name TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, project_id, collection_id)
);
CREATE TABLE IF NOT EXISTS hcir_evidence_executions (
    tenant_id TEXT NOT NULL,
    execution_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    query TEXT NOT NULL,
    mode TEXT NOT NULL,
    recorded_at REAL NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id, execution_id)
);
CREATE INDEX IF NOT EXISTS idx_hcir_ev_exec_col
    ON hcir_evidence_executions (tenant_id, project_id, collection_id, recorded_at);
CREATE TABLE IF NOT EXISTS hcir_evidence_conflicts (
    tenant_id TEXT NOT NULL,
    conflict_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    collection_id TEXT NOT NULL,
    execution_id TEXT,
    conflict_class TEXT NOT NULL,
    doc_a TEXT NOT NULL,
    doc_b TEXT NOT NULL,
    requires_human_review INTEGER NOT NULL,
    intervention_id TEXT,
    payload_json TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (tenant_id, conflict_id)
);
CREATE INDEX IF NOT EXISTS idx_hcir_ev_conf_col
    ON hcir_evidence_conflicts (tenant_id, project_id, collection_id, conflict_class);
"""

_POSTGRES_DDL: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS hcir_evidence_collections (
        tenant_id TEXT NOT NULL,
        project_id TEXT NOT NULL,
        collection_id TEXT NOT NULL,
        name TEXT NOT NULL,
        metadata_json TEXT NOT NULL,
        created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (tenant_id, project_id, collection_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS hcir_evidence_executions (
        tenant_id TEXT NOT NULL,
        execution_id TEXT NOT NULL,
        project_id TEXT NOT NULL,
        collection_id TEXT NOT NULL,
        query TEXT NOT NULL,
        mode TEXT NOT NULL,
        recorded_at DOUBLE PRECISION NOT NULL,
        payload_json TEXT NOT NULL,
        PRIMARY KEY (tenant_id, execution_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_hcir_ev_exec_col
        ON hcir_evidence_executions (tenant_id, project_id, collection_id, recorded_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS hcir_evidence_conflicts (
        tenant_id TEXT NOT NULL,
        conflict_id TEXT NOT NULL,
        project_id TEXT NOT NULL,
        collection_id TEXT NOT NULL,
        execution_id TEXT,
        conflict_class TEXT NOT NULL,
        doc_a TEXT NOT NULL,
        doc_b TEXT NOT NULL,
        requires_human_review INTEGER NOT NULL,
        intervention_id TEXT,
        payload_json TEXT NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (tenant_id, conflict_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_hcir_ev_conf_col
        ON hcir_evidence_conflicts (tenant_id, project_id, collection_id, conflict_class)
    """,
)


class SQLiteEvidenceAuditStore(IEvidenceAuditStore):
    """Durable SQLite ``IEvidenceAuditStore`` sharing the database with ``SQLiteSpanStore``."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        raw = str(db_path)
        self._db_path = raw
        self._lock = threading.RLock()
        self._conn = open_connection(raw, profile="event_log", check_same_thread=False)
        self._conn.executescript(_SQLITE_DDL)
        self._conn.commit()

    def upsert_collection(
        self,
        tenant_id: str,
        project_id: str,
        collection_id: str,
        name: str,
        metadata: Mapping[str, Any],
        created_at: float,
        updated_at: float,
    ) -> dict[str, Any]:
        meta_json = json.dumps(dict(metadata), sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hcir_evidence_collections
                    (tenant_id, project_id, collection_id, name, metadata_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, project_id, collection_id) DO UPDATE SET
                    name = excluded.name,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    tenant_id,
                    project_id,
                    collection_id,
                    str(name or collection_id),
                    meta_json,
                    float(created_at),
                    float(updated_at),
                ),
            )
            self._conn.commit()
            row = self._conn.execute(
                """
                SELECT name, metadata_json, created_at, updated_at
                FROM hcir_evidence_collections
                WHERE tenant_id = ? AND project_id = ? AND collection_id = ?
                """,
                (tenant_id, project_id, collection_id),
            ).fetchone()
        assert row is not None
        return {
            "tenant_id": tenant_id,
            "project_id": project_id,
            "collection_id": collection_id,
            "name": str(row[0]),
            "metadata": dict(json.loads(str(row[1]) or "{}")),
            "created_at": float(row[2]),
            "updated_at": float(row[3]),
        }

    def list_collections(
        self,
        tenant_id: str,
        *,
        project_id: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        allowed = set(authorized_project_ids) if authorized_project_ids is not None else None
        sql = """
            SELECT project_id, collection_id, name, metadata_json, created_at, updated_at
            FROM hcir_evidence_collections
            WHERE tenant_id = ?
        """
        params: list[Any] = [tenant_id]
        if project_id is not None:
            sql += " AND project_id = ?"
            params.append(project_id)
        sql += " ORDER BY project_id, collection_id"
        with self._lock:
            rows = self._conn.execute(sql, tuple(params)).fetchall()
        out: list[dict[str, Any]] = []
        for p_id, c_id, name, meta_json, c_at, u_at in rows:
            if allowed is not None and str(p_id) not in allowed:
                continue
            out.append(
                {
                    "tenant_id": tenant_id,
                    "project_id": str(p_id),
                    "collection_id": str(c_id),
                    "name": str(name),
                    "metadata": dict(json.loads(str(meta_json) or "{}")),
                    "created_at": float(c_at),
                    "updated_at": float(u_at),
                }
            )
        return out

    def save_execution(
        self,
        tenant_id: str,
        execution_id: str,
        project_id: str,
        collection_id: str,
        query: str,
        mode: str,
        recorded_at: float,
        payload: Mapping[str, Any],
    ) -> None:
        full_payload = {
            **dict(payload),
            "tenant_id": tenant_id,
            "execution_id": execution_id,
            "project_id": project_id,
            "collection_id": collection_id,
            "query": query,
            "mode": mode,
            "recorded_at": float(recorded_at),
        }
        payload_json = json.dumps(full_payload, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hcir_evidence_executions
                    (tenant_id, execution_id, project_id, collection_id, query, mode, recorded_at, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, execution_id) DO UPDATE SET
                    payload_json = excluded.payload_json,
                    recorded_at = excluded.recorded_at
                """,
                (
                    tenant_id,
                    execution_id,
                    project_id,
                    collection_id,
                    query,
                    mode,
                    float(recorded_at),
                    payload_json,
                ),
            )
            self._conn.commit()

    def get_execution(self, tenant_id: str, execution_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM hcir_evidence_executions WHERE tenant_id = ? AND execution_id = ?",
                (tenant_id, execution_id),
            ).fetchone()
        if row is None:
            return None
        return dict(json.loads(str(row[0])))

    def upsert_conflict(self, tenant_id: str, conflict_record: Mapping[str, Any]) -> None:
        cid = str(conflict_record["conflict_id"])
        stored = dict(conflict_record)
        stored["tenant_id"] = tenant_id
        payload_json = json.dumps(stored, sort_keys=True)
        now_ts = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO hcir_evidence_conflicts
                    (tenant_id, conflict_id, project_id, collection_id, execution_id,
                     conflict_class, doc_a, doc_b, requires_human_review, intervention_id,
                     payload_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, conflict_id) DO UPDATE SET
                    execution_id = COALESCE(excluded.execution_id, hcir_evidence_conflicts.execution_id),
                    intervention_id = COALESCE(hcir_evidence_conflicts.intervention_id, excluded.intervention_id),
                    payload_json = excluded.payload_json,
                    updated_at = excluded.updated_at
                """,
                (
                    tenant_id,
                    cid,
                    str(stored.get("project_id", "default")),
                    str(stored.get("collection_id", "default")),
                    stored.get("execution_id"),
                    str(stored.get("conflict_class", "")),
                    str(stored.get("doc_a", "")),
                    str(stored.get("doc_b", "")),
                    1 if stored.get("requires_human_review") else 0,
                    stored.get("intervention_id"),
                    payload_json,
                    now_ts,
                ),
            )
            self._conn.commit()

    def commit_execution_and_conflicts(
        self,
        tenant_id: str,
        execution_id: str,
        project_id: str,
        collection_id: str,
        query: str,
        mode: str,
        recorded_at: float,
        payload: Mapping[str, Any],
        conflicts: Sequence[Mapping[str, Any]],
        *,
        expected_revisions: Mapping[str, tuple[str, str]] | None = None,
        principal_id: str = "",
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Atomically revalidate source docs/ACL and commit conflicts + execution in ONE tx."""
        now_ts = float(recorded_at)
        clean_pid = str(principal_id or "").strip()
        with self._lock:
            if self._conn.in_transaction:
                raise RuntimeError(
                    "commit_execution_and_conflicts cannot run inside an active uncommitted transaction"
                )
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if expected_revisions:
                    has_docs = self._conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='hcir_documents'"
                    ).fetchone()
                    has_owners = self._conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='large_io_doc_owners'"
                    ).fetchone()
                    for doc_id, (exp_rev, exp_hash) in expected_revisions.items():
                        if has_docs is not None:
                            drow = self._conn.execute(
                                "SELECT revision_id, content_hash FROM hcir_documents "
                                "WHERE tenant_id = ? AND doc_id = ?",
                                (tenant_id, doc_id),
                            ).fetchone()
                            if drow is None or str(drow[0]) != exp_rev or str(drow[1]) != exp_hash:
                                self._conn.rollback()
                                return (False, [])
                        if clean_pid and has_owners is not None:
                            orow = self._conn.execute(
                                "SELECT owner_principal_id, visibility FROM large_io_doc_owners "
                                "WHERE tenant_id = ? AND doc_id = ?",
                                (tenant_id, doc_id),
                            ).fetchone()
                            if orow is None or (
                                str(orow[0]) != clean_pid
                                and str(orow[1] or "private").lower() != "public"
                            ):
                                self._conn.rollback()
                                return (False, [])

                persisted: list[dict[str, Any]] = []
                for cf in conflicts:
                    cid = str(cf["conflict_id"])
                    stored = dict(cf)
                    stored["tenant_id"] = tenant_id
                    prev_row = self._conn.execute(
                        "SELECT intervention_id FROM hcir_evidence_conflicts "
                        "WHERE tenant_id = ? AND conflict_id = ?",
                        (tenant_id, cid),
                    ).fetchone()
                    if prev_row is not None and prev_row[0] is not None:
                        stored["intervention_id"] = str(prev_row[0])
                    payload_json = json.dumps(stored, sort_keys=True)
                    self._conn.execute(
                        """
                        INSERT INTO hcir_evidence_conflicts
                            (tenant_id, conflict_id, project_id, collection_id, execution_id,
                             conflict_class, doc_a, doc_b, requires_human_review, intervention_id,
                             payload_json, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(tenant_id, conflict_id) DO UPDATE SET
                            execution_id = COALESCE(excluded.execution_id, hcir_evidence_conflicts.execution_id),
                            intervention_id = COALESCE(hcir_evidence_conflicts.intervention_id, excluded.intervention_id),
                            payload_json = excluded.payload_json,
                            updated_at = excluded.updated_at
                        """,
                        (
                            tenant_id,
                            cid,
                            str(stored.get("project_id", "default")),
                            str(stored.get("collection_id", "default")),
                            stored.get("execution_id"),
                            str(stored.get("conflict_class", "")),
                            str(stored.get("doc_a", "")),
                            str(stored.get("doc_b", "")),
                            1 if stored.get("requires_human_review") else 0,
                            stored.get("intervention_id"),
                            payload_json,
                            now_ts,
                        ),
                    )
                    persisted.append(stored)

                exec_payload = {
                    **dict(payload),
                    "tenant_id": tenant_id,
                    "execution_id": execution_id,
                    "project_id": project_id,
                    "collection_id": collection_id,
                    "query": query,
                    "mode": mode,
                    "recorded_at": now_ts,
                }
                if conflicts:
                    exec_payload["conflicts"] = persisted
                self._conn.execute(
                    """
                    INSERT INTO hcir_evidence_executions
                        (tenant_id, execution_id, project_id, collection_id, query, mode, recorded_at, payload_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(tenant_id, execution_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        recorded_at = excluded.recorded_at
                    """,
                    (
                        tenant_id,
                        execution_id,
                        project_id,
                        collection_id,
                        query,
                        mode,
                        now_ts,
                        json.dumps(exec_payload, sort_keys=True),
                    ),
                )
                self._conn.commit()
                return (True, persisted)
            except Exception:
                self._conn.rollback()
                raise

    def get_conflict(self, tenant_id: str, conflict_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json, intervention_id FROM hcir_evidence_conflicts WHERE tenant_id = ? AND conflict_id = ?",
                (tenant_id, conflict_id),
            ).fetchone()
        if row is None:
            return None
        data = dict(json.loads(str(row[0])))
        if row[1] and not data.get("intervention_id"):
            data["intervention_id"] = str(row[1])
        return data

    def attach_conflict_intervention(
        self,
        tenant_id: str,
        conflict_id: str,
        intervention_id: str,
    ) -> bool:
        now_ts = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM hcir_evidence_conflicts WHERE tenant_id = ? AND conflict_id = ?",
                (tenant_id, conflict_id),
            ).fetchone()
            if row is None:
                return False
            data = dict(json.loads(str(row[0])))
            data["intervention_id"] = str(intervention_id)
            self._conn.execute(
                """
                UPDATE hcir_evidence_conflicts
                SET intervention_id = ?, payload_json = ?, updated_at = ?
                WHERE tenant_id = ? AND conflict_id = ?
                """,
                (
                    str(intervention_id),
                    json.dumps(data, sort_keys=True),
                    now_ts,
                    tenant_id,
                    conflict_id,
                ),
            )
            self._conn.commit()
            return True

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class PostgresEvidenceAuditStore(IEvidenceAuditStore):
    """Durable PostgreSQL ``IEvidenceAuditStore`` mirroring ``SQLiteEvidenceAuditStore``."""

    def __init__(self, dsn: str = "", *, connection: Any | None = None) -> None:
        if connection is not None:
            self._conn = connection
            self._owns_conn = False
        elif dsn:
            self._conn = _open_pg_connection(dsn)
            self._owns_conn = True
        else:
            raise ValueError("Provide either PostgreSQL 'dsn' or explicit 'connection'")
        self._lock = threading.RLock()
        self._init_schema()

    def _init_schema(self) -> None:
        from hbllm.hcir.stores.postgres_event_store import _pg_existing_tables

        with self._lock:
            existing_tables = _pg_existing_tables(self._conn)
            if existing_tables is not None and {
                "hcir_evidence_collections",
                "hcir_evidence_executions",
                "hcir_evidence_conflicts",
            }.issubset(existing_tables):
                return
            cur = self._conn.cursor()
            try:
                for stmt in _POSTGRES_DDL:
                    cur.execute(stmt)
                self._conn.commit()
            finally:
                cur.close()

    def upsert_collection(
        self,
        tenant_id: str,
        project_id: str,
        collection_id: str,
        name: str,
        metadata: Mapping[str, Any],
        created_at: float,
        updated_at: float,
    ) -> dict[str, Any]:
        meta_json = json.dumps(dict(metadata), sort_keys=True)
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    INSERT INTO hcir_evidence_collections
                        (tenant_id, project_id, collection_id, name, metadata_json, created_at, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(tenant_id, project_id, collection_id) DO UPDATE SET
                        name = excluded.name,
                        metadata_json = excluded.metadata_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        tenant_id,
                        project_id,
                        collection_id,
                        str(name or collection_id),
                        meta_json,
                        float(created_at),
                        float(updated_at),
                    ),
                )
                cur.execute(
                    """
                    SELECT name, metadata_json, created_at, updated_at
                    FROM hcir_evidence_collections
                    WHERE tenant_id = %s AND project_id = %s AND collection_id = %s
                    """,
                    (tenant_id, project_id, collection_id),
                )
                row = cur.fetchone()
                self._conn.commit()
            finally:
                cur.close()
        assert row is not None
        return {
            "tenant_id": tenant_id,
            "project_id": project_id,
            "collection_id": collection_id,
            "name": str(row[0]),
            "metadata": dict(json.loads(str(row[1]) or "{}")),
            "created_at": float(row[2]),
            "updated_at": float(row[3]),
        }

    def list_collections(
        self,
        tenant_id: str,
        *,
        project_id: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        allowed = set(authorized_project_ids) if authorized_project_ids is not None else None
        sql = """
            SELECT project_id, collection_id, name, metadata_json, created_at, updated_at
            FROM hcir_evidence_collections
            WHERE tenant_id = %s
        """
        params: list[Any] = [tenant_id]
        if project_id is not None:
            sql += " AND project_id = %s"
            params.append(project_id)
        sql += " ORDER BY project_id, collection_id"
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
            finally:
                cur.close()
                from hbllm.hcir.stores.postgres_event_store import _pg_finish_read

                _pg_finish_read(self._conn, self._owns_conn)
        out: list[dict[str, Any]] = []
        for p_id, c_id, name, meta_json, c_at, u_at in rows:
            if allowed is not None and str(p_id) not in allowed:
                continue
            out.append(
                {
                    "tenant_id": tenant_id,
                    "project_id": str(p_id),
                    "collection_id": str(c_id),
                    "name": str(name),
                    "metadata": dict(json.loads(str(meta_json) or "{}")),
                    "created_at": float(c_at),
                    "updated_at": float(u_at),
                }
            )
        return out

    def save_execution(
        self,
        tenant_id: str,
        execution_id: str,
        project_id: str,
        collection_id: str,
        query: str,
        mode: str,
        recorded_at: float,
        payload: Mapping[str, Any],
    ) -> None:
        full_payload = {
            **dict(payload),
            "tenant_id": tenant_id,
            "execution_id": execution_id,
            "project_id": project_id,
            "collection_id": collection_id,
            "query": query,
            "mode": mode,
            "recorded_at": float(recorded_at),
        }
        payload_json = json.dumps(full_payload, sort_keys=True)
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    INSERT INTO hcir_evidence_executions
                        (tenant_id, execution_id, project_id, collection_id, query, mode, recorded_at, payload_json)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(tenant_id, execution_id) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        recorded_at = excluded.recorded_at
                    """,
                    (
                        tenant_id,
                        execution_id,
                        project_id,
                        collection_id,
                        query,
                        mode,
                        float(recorded_at),
                        payload_json,
                    ),
                )
                self._conn.commit()
            finally:
                cur.close()

    def get_execution(self, tenant_id: str, execution_id: str) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "SELECT payload_json FROM hcir_evidence_executions WHERE tenant_id = %s AND execution_id = %s",
                    (tenant_id, execution_id),
                )
                row = cur.fetchone()
            finally:
                cur.close()
                from hbllm.hcir.stores.postgres_event_store import _pg_finish_read

                _pg_finish_read(self._conn, self._owns_conn)
        if row is None:
            return None
        return dict(json.loads(str(row[0])))

    def upsert_conflict(self, tenant_id: str, conflict_record: Mapping[str, Any]) -> None:
        cid = str(conflict_record["conflict_id"])
        stored = dict(conflict_record)
        stored["tenant_id"] = tenant_id
        payload_json = json.dumps(stored, sort_keys=True)
        now_ts = time.time()
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    """
                    INSERT INTO hcir_evidence_conflicts
                        (tenant_id, conflict_id, project_id, collection_id, execution_id,
                         conflict_class, doc_a, doc_b, requires_human_review, intervention_id,
                         payload_json, updated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT(tenant_id, conflict_id) DO UPDATE SET
                        execution_id = COALESCE(excluded.execution_id, hcir_evidence_conflicts.execution_id),
                        intervention_id = COALESCE(hcir_evidence_conflicts.intervention_id, excluded.intervention_id),
                        payload_json = excluded.payload_json,
                        updated_at = excluded.updated_at
                    """,
                    (
                        tenant_id,
                        cid,
                        str(stored.get("project_id", "default")),
                        str(stored.get("collection_id", "default")),
                        stored.get("execution_id"),
                        str(stored.get("conflict_class", "")),
                        str(stored.get("doc_a", "")),
                        str(stored.get("doc_b", "")),
                        1 if stored.get("requires_human_review") else 0,
                        stored.get("intervention_id"),
                        payload_json,
                        now_ts,
                    ),
                )
                self._conn.commit()
            finally:
                cur.close()

    def get_conflict(self, tenant_id: str, conflict_id: str) -> dict[str, Any] | None:
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "SELECT payload_json, intervention_id FROM hcir_evidence_conflicts WHERE tenant_id = %s AND conflict_id = %s",
                    (tenant_id, conflict_id),
                )
                row = cur.fetchone()
            finally:
                cur.close()
                from hbllm.hcir.stores.postgres_event_store import _pg_finish_read

                _pg_finish_read(self._conn, self._owns_conn)
        if row is None:
            return None
        data = dict(json.loads(str(row[0])))
        if row[1] and not data.get("intervention_id"):
            data["intervention_id"] = str(row[1])
        return data

    def attach_conflict_intervention(
        self,
        tenant_id: str,
        conflict_id: str,
        intervention_id: str,
    ) -> bool:
        now_ts = time.time()
        with self._lock:
            cur = self._conn.cursor()
            try:
                cur.execute(
                    "SELECT payload_json FROM hcir_evidence_conflicts WHERE tenant_id = %s AND conflict_id = %s",
                    (tenant_id, conflict_id),
                )
                row = cur.fetchone()
                if row is None:
                    if self._owns_conn:
                        self._conn.commit()
                    return False
                data = dict(json.loads(str(row[0])))
                data["intervention_id"] = str(intervention_id)
                cur.execute(
                    """
                    UPDATE hcir_evidence_conflicts
                    SET intervention_id = %s, payload_json = %s, updated_at = %s
                    WHERE tenant_id = %s AND conflict_id = %s
                    """,
                    (
                        str(intervention_id),
                        json.dumps(data, sort_keys=True),
                        now_ts,
                        tenant_id,
                        conflict_id,
                    ),
                )
                self._conn.commit()
                return True
            finally:
                cur.close()

    def close(self) -> None:
        if self._owns_conn and self._conn is not None:
            with self._lock:
                self._conn.close()
