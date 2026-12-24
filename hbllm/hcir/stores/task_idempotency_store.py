"""Durable, tenant/site-scoped, concurrency-safe idempotency & conversation store for /v1/tasks/propose.

Satisfies closure requirements #8 & #9:
- SQLite ``BEGIN IMMEDIATE`` atomic reserve/check/complete (safe under concurrent requests).
- Strictly keyed by ``(tenant_id, site_scope, run_id)`` with exact payload digest conflict check (409).
- Binds ``(tenant_id, site_scope, conversation_id) -> actor_ref`` so another actor cannot hijack
  an existing conversation thread.
- Survives process restarts without relying on volatile dicts.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from hbllm.persistence.sqlite_profiles import open_connection


class TaskIdempotencyStore:
    """Durable SQLite store backing ``POST /v1/tasks/propose`` idempotency and thread ownership."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> Any:
        return open_connection(self._db_path, profile="event_log", isolation_level=None)

    def _init_schema(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_proposal_runs (
                    tenant_id TEXT NOT NULL,
                    site_scope TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    principal_id TEXT NOT NULL DEFAULT '',
                    actor_ref TEXT NOT NULL DEFAULT '',
                    payload_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    response_json TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, site_scope, run_id)
                )
                """
            )
            cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(task_proposal_runs)").fetchall()
            }
            if "principal_id" not in cols:
                conn.execute(
                    "ALTER TABLE task_proposal_runs ADD COLUMN principal_id TEXT NOT NULL DEFAULT ''"
                )
            if "actor_ref" not in cols:
                conn.execute(
                    "ALTER TABLE task_proposal_runs ADD COLUMN actor_ref TEXT NOT NULL DEFAULT ''"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS task_conversation_owners (
                    tenant_id TEXT NOT NULL,
                    site_scope TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    actor_ref TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, site_scope, conversation_id)
                )
                """
            )

    def check_or_bind_conversation(
        self,
        *,
        tenant_id: str,
        site_scope: str,
        conversation_id: str,
        actor_ref: str,
    ) -> bool:
        """Bind conversation to *actor_ref* on first use; return False on cross-actor hijack."""
        clean_actor = str(actor_ref or "").strip()
        if not clean_actor:
            return True
        now_ts = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT actor_ref FROM task_conversation_owners "
                    "WHERE tenant_id = ? AND site_scope = ? AND conversation_id = ?",
                    (tenant_id, site_scope, conversation_id),
                ).fetchone()
                if row is not None:
                    conn.execute("COMMIT")
                    return str(row[0]) == clean_actor
                conn.execute(
                    "INSERT INTO task_conversation_owners "
                    "(tenant_id, site_scope, conversation_id, actor_ref, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (tenant_id, site_scope, conversation_id, clean_actor, now_ts),
                )
                conn.execute("COMMIT")
                return True
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK")
                return False
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def reserve_or_get(
        self,
        *,
        tenant_id: str,
        site_scope: str,
        run_id: str,
        payload_digest: str,
        principal_id: str = "",
        actor_ref: str = "",
        legacy_scope_prefix: str = "",
    ) -> tuple[str, dict[str, Any] | None]:
        """Atomically reserve ``(tenant_id, site_scope, run_id)`` or return prior outcome.

        Returns ``(state, response_dict_or_none)`` where state is one of:
        ``"reserved"``, ``"completed"``, ``"in_progress"``, ``"conflict"``, ``"forbidden"``.
        """
        clean_principal = str(principal_id or "").strip()
        clean_actor = str(actor_ref or "").strip()
        clean_legacy_prefix = str(legacy_scope_prefix or "").strip()
        now_ts = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT payload_digest, status, response_json, principal_id, actor_ref "
                    "FROM task_proposal_runs "
                    "WHERE tenant_id = ? AND site_scope = ? AND run_id = ?",
                    (tenant_id, site_scope, run_id),
                ).fetchone()
                if row is None and clean_legacy_prefix:
                    legacy_rows = conn.execute(
                        "SELECT payload_digest, status, response_json, principal_id, actor_ref "
                        "FROM task_proposal_runs "
                        "WHERE tenant_id = ? AND run_id = ? AND site_scope LIKE ? "
                        "LIMIT 2",
                        (tenant_id, run_id, f"{clean_legacy_prefix}:%"),
                    ).fetchall()
                    if len(legacy_rows) > 1:
                        conn.execute("COMMIT")
                        return "conflict", None
                    if len(legacy_rows) == 1:
                        row = legacy_rows[0]
                if row is not None:
                    prev_digest = str(row[0])
                    prev_status = str(row[1])
                    resp_json = str(row[2] or "")
                    prev_principal = str(row[3] or "")
                    prev_actor = str(row[4] or "")
                    conn.execute("COMMIT")
                    if prev_principal != clean_principal or prev_actor != clean_actor:
                        return "forbidden", None
                    if prev_digest != payload_digest:
                        return "conflict", None
                    if prev_status == "completed" and resp_json:
                        return "completed", dict(json.loads(resp_json))
                    if prev_status == "unknown":
                        payload = dict(json.loads(resp_json)) if resp_json else None
                        return "unknown", payload
                    return "in_progress", None
                conn.execute(
                    "INSERT INTO task_proposal_runs "
                    "(tenant_id, site_scope, run_id, principal_id, actor_ref, payload_digest, status, response_json, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, 'in_progress', '', ?, ?)",
                    (
                        tenant_id,
                        site_scope,
                        run_id,
                        clean_principal,
                        clean_actor,
                        payload_digest,
                        now_ts,
                        now_ts,
                    ),
                )
                conn.execute("COMMIT")
                return "reserved", None
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK")
                return "in_progress", None
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def complete(
        self,
        *,
        tenant_id: str,
        site_scope: str,
        run_id: str,
        payload_digest: str,
        response: dict[str, Any],
        principal_id: str = "",
        actor_ref: str = "",
    ) -> bool:
        """Persist completed response via CAS from ``in_progress`` -> ``completed``."""
        clean_principal = str(principal_id or "").strip()
        clean_actor = str(actor_ref or "").strip()
        now_ts = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE task_proposal_runs SET status = 'completed', response_json = ?, updated_at = ? "
                    "WHERE tenant_id = ? AND site_scope = ? AND run_id = ? "
                    "AND payload_digest = ? AND principal_id = ? AND actor_ref = ? "
                    "AND status = 'in_progress'",
                    (
                        json.dumps(response, sort_keys=True, separators=(",", ":")),
                        now_ts,
                        tenant_id,
                        site_scope,
                        run_id,
                        payload_digest,
                        clean_principal,
                        clean_actor,
                    ),
                )
                conn.execute("COMMIT")
                return bool(cur.rowcount == 1)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_unknown(
        self,
        *,
        tenant_id: str,
        site_scope: str,
        run_id: str,
        payload_digest: str,
        detail: dict[str, Any] | None = None,
        principal_id: str = "",
        actor_ref: str = "",
    ) -> None:
        """Mark an in-flight run as ``unknown`` after a post-dispatch failure (never release)."""
        clean_principal = str(principal_id or "").strip()
        clean_actor = str(actor_ref or "").strip()
        now_ts = time.time()
        encoded = json.dumps(detail, sort_keys=True, separators=(",", ":")) if detail else ""
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE task_proposal_runs SET status = 'unknown', response_json = ?, updated_at = ? "
                    "WHERE tenant_id = ? AND site_scope = ? AND run_id = ? "
                    "AND payload_digest = ? AND principal_id = ? AND actor_ref = ? "
                    "AND status = 'in_progress'",
                    (
                        encoded,
                        now_ts,
                        tenant_id,
                        site_scope,
                        run_id,
                        payload_digest,
                        clean_principal,
                        clean_actor,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release_incomplete(
        self,
        *,
        tenant_id: str,
        site_scope: str,
        run_id: str,
        payload_digest: str,
        principal_id: str = "",
        actor_ref: str = "",
    ) -> None:
        """Remove an incomplete reservation after an unexpected pre-response abort."""
        clean_principal = str(principal_id or "").strip()
        clean_actor = str(actor_ref or "").strip()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "DELETE FROM task_proposal_runs "
                    "WHERE tenant_id = ? AND site_scope = ? AND run_id = ? "
                    "AND payload_digest = ? AND principal_id = ? AND actor_ref = ? "
                    "AND status = 'in_progress'",
                    (
                        tenant_id,
                        site_scope,
                        run_id,
                        payload_digest,
                        clean_principal,
                        clean_actor,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def clear_all(self) -> None:
        """Clear all rows (isolated unit tests only)."""
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM task_proposal_runs")
                conn.execute("DELETE FROM task_conversation_owners")
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
