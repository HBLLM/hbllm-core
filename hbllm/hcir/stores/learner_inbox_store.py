"""Sanctioned SQLite store adapter for LibraryLearner durable wake inbox and support ledger.

Isolates all SQLite access inside ``hbllm/hcir/stores/`` (ADLI-037) and enforces:
- Canonical ``(tenant_scope, principal_scope, world_scope)`` isolation (ADLI-002).
- Indistinguishable unauthorized/not-found lookup semantics to prevent existence leaks (ADLI-039).
- Exact payload digest idempotency with collision rejection.
- Durable consolidated-trace support tracking without silent cache truncation (ADLI-004, ADLI-005).
- Revocation/deletion tombstones so deleted evidence cannot be resurrected (ADLI-011).
- Atomic pending publication intents for multi-tier crash recovery (ADLI-004, ADLI-029).
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from hbllm.persistence.sqlite_profiles import open_connection


class SingleWriterGuard:
    """Process-level non-blocking exclusive lock enforcing single-writer local profile (ADLI-028)."""

    def __init__(self, lock_path: str | Path) -> None:
        self._lock_path = Path(lock_path)
        self._fh: Any = None

    def acquire(self) -> None:
        self._lock_path.parent.mkdir(parents=True, exist_ok=True)
        fh = self._lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise RuntimeError(
                f"Single-writer lock already held for '{self._lock_path}'; "
                "multi-process writers are unsupported on local SQLite profile."
            ) from exc
        self._fh = fh

    def release(self) -> None:
        if self._fh is not None:
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            finally:
                self._fh.close()
                self._fh = None

    def __enter__(self) -> SingleWriterGuard:
        self.acquire()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.release()


class LearnerInboxStore:
    """Durable SQLite-backed inbox, support ledger, and revocation store for ``LibraryLearner``."""

    def __init__(self, db_path: str | Path, *, enforce_single_writer: bool = False) -> None:
        self._db_path = Path(db_path)
        self._writer_guard: SingleWriterGuard | None = None
        if enforce_single_writer:
            guard = SingleWriterGuard(f"{self._db_path}.writer.lock")
            guard.acquire()
            self._writer_guard = guard
        self._init_schema()

    def close(self) -> None:
        """Release any held single-writer lock cleanly."""
        if self._writer_guard is not None:
            self._writer_guard.release()
            self._writer_guard = None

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
                CREATE TABLE IF NOT EXISTS learner_wake_inbox (
                    tenant_scope TEXT NOT NULL DEFAULT '',
                    principal_scope TEXT NOT NULL DEFAULT '',
                    world_scope TEXT NOT NULL DEFAULT '',
                    receipt_key TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    trial_id TEXT NOT NULL DEFAULT '',
                    dependence_group TEXT NOT NULL DEFAULT '',
                    fence_token INTEGER,
                    stream_digest TEXT NOT NULL DEFAULT '',
                    domain TEXT NOT NULL DEFAULT '',
                    episode_epoch INTEGER NOT NULL DEFAULT 0,
                    capabilities_json TEXT NOT NULL DEFAULT '[]',
                    epistemic_modality TEXT NOT NULL DEFAULT 'observed',
                    human_reward REAL,
                    goal_verified INTEGER,
                    stream_json TEXT NOT NULL,
                    accepted_at REAL NOT NULL,
                    PRIMARY KEY (tenant_scope, receipt_key)
                )
                """
            )
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(learner_wake_inbox)").fetchall()
            }
            migrations = (
                ("stream_digest", "TEXT NOT NULL DEFAULT ''"),
                ("principal_scope", "TEXT NOT NULL DEFAULT ''"),
                ("world_scope", "TEXT NOT NULL DEFAULT ''"),
                ("dependence_group", "TEXT NOT NULL DEFAULT ''"),
                ("goal_verified", "INTEGER"),
            )
            for col_name, col_def in migrations:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE learner_wake_inbox ADD COLUMN {col_name} {col_def}")
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_learner_inbox_receipt "
                "ON learner_wake_inbox (tenant_scope, receipt_key)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learner_consolidated_traces (
                    skill_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    tenant_scope TEXT NOT NULL DEFAULT '',
                    principal_scope TEXT NOT NULL DEFAULT '',
                    world_scope TEXT NOT NULL DEFAULT '',
                    dependence_group TEXT NOT NULL DEFAULT '',
                    consolidated_at REAL NOT NULL,
                    PRIMARY KEY (skill_id, trace_id)
                )
                """
            )
            c_cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(learner_consolidated_traces)").fetchall()
            }
            for col_name, col_def in (
                ("tenant_scope", "TEXT NOT NULL DEFAULT ''"),
                ("principal_scope", "TEXT NOT NULL DEFAULT ''"),
                ("world_scope", "TEXT NOT NULL DEFAULT ''"),
                ("dependence_group", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col_name not in c_cols:
                    conn.execute(
                        f"ALTER TABLE learner_consolidated_traces ADD COLUMN {col_name} {col_def}"
                    )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learner_revoked_receipts (
                    tenant_scope TEXT NOT NULL DEFAULT '',
                    principal_scope TEXT NOT NULL DEFAULT '',
                    world_scope TEXT NOT NULL DEFAULT '',
                    receipt_key TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    revoked_at REAL NOT NULL,
                    PRIMARY KEY (tenant_scope, principal_scope, world_scope, receipt_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learner_publication_intents (
                    intent_id TEXT PRIMARY KEY,
                    tenant_scope TEXT NOT NULL DEFAULT '',
                    principal_scope TEXT NOT NULL DEFAULT '',
                    world_scope TEXT NOT NULL DEFAULT '',
                    payload_digest TEXT NOT NULL,
                    status TEXT NOT NULL,
                    skill_ids_json TEXT NOT NULL DEFAULT '[]',
                    tier_acks_json TEXT NOT NULL DEFAULT '[]',
                    reason TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def load_all(
        self,
    ) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], set[tuple[str, str, str, str]]]:
        """Return ``(inbox_rows, consolidated_rows, revoked_keys)`` ordered deterministically."""
        with closing(self._connect()) as conn:
            inbox_rows = conn.execute(
                "SELECT tenant_scope, principal_scope, world_scope, receipt_key, trace_id, "
                "trial_id, dependence_group, fence_token, domain, episode_epoch, "
                "capabilities_json, epistemic_modality, human_reward, goal_verified, "
                "stream_json, stream_digest "
                "FROM learner_wake_inbox ORDER BY accepted_at ASC, trace_id ASC"
            ).fetchall()
            consolidated_rows = conn.execute(
                "SELECT skill_id, trace_id, tenant_scope, principal_scope, world_scope, "
                "dependence_group FROM learner_consolidated_traces"
            ).fetchall()
            revoked_rows = conn.execute(
                "SELECT tenant_scope, principal_scope, world_scope, receipt_key "
                "FROM learner_revoked_receipts"
            ).fetchall()
        revoked = {(str(r[0]), str(r[1]), str(r[2]), str(r[3])) for r in revoked_rows}
        return inbox_rows, consolidated_rows, revoked

    def query_receipt(
        self,
        *,
        tenant_scope: str,
        principal_scope: str,
        world_scope: str,
        receipt_key: str,
    ) -> dict[str, Any] | None:
        """Look up *receipt_key* strictly within the caller's scope (never leaks foreign rows)."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT trace_id, tenant_scope, principal_scope, world_scope, trial_id, "
                "dependence_group, fence_token, stream_digest, stream_json, goal_verified "
                "FROM learner_wake_inbox "
                "WHERE receipt_key = ? AND tenant_scope = ? AND principal_scope = ? AND world_scope = ?",
                (receipt_key, tenant_scope, principal_scope, world_scope),
            ).fetchone()
        if row is None:
            return None
        stream_json = str(row[8])
        digest = str(row[7] or "") or hashlib.sha256(stream_json.encode()).hexdigest()
        return {
            "trace_id": str(row[0]),
            "tenant_scope": str(row[1] or ""),
            "principal_scope": str(row[2] or ""),
            "world_scope": str(row[3] or ""),
            "trial_id": str(row[4] or "") or None,
            "dependence_group": str(row[5] or "") or None,
            "fence_token": int(row[6]) if row[6] is not None else None,
            "stream_digest": digest,
            "stream_json": stream_json,
            "goal_verified": None if row[9] is None else bool(row[9]),
        }

    def is_revoked(
        self,
        *,
        tenant_scope: str,
        principal_scope: str,
        world_scope: str,
        receipt_key: str,
    ) -> bool:
        """Return True iff *receipt_key* has a revocation tombstone in the given scope."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT 1 FROM learner_revoked_receipts "
                "WHERE tenant_scope = ? AND principal_scope = ? AND world_scope = ? AND receipt_key = ?",
                (tenant_scope, principal_scope, world_scope, receipt_key),
            ).fetchone()
        return row is not None

    def insert_receipt_if_absent(
        self,
        *,
        tenant_scope: str,
        principal_scope: str,
        world_scope: str,
        receipt_key: str,
        trace_id: str,
        trial_id: str | None,
        dependence_group: str | None,
        fence_token: int | None,
        stream_digest: str,
        domain: str,
        episode_epoch: int,
        capabilities: Sequence[str],
        epistemic_modality: str,
        human_reward: float | None,
        goal_verified: bool | None,
        stream_json: str,
        fence_checker: Callable[[], bool] | None = None,
    ) -> tuple[str, dict[str, Any] | None]:
        """Atomically admit a receipt or return existing/conflict/revoked/stale status.

        Returns ``(status, row_or_none)`` where status is one of:
        ``"inserted"``, ``"duplicate_match"``, ``"payload_conflict"``,
        ``"scope_conflict"``, ``"revoked"``, ``"stale_fence"``.
        """
        now_ts = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                rev = conn.execute(
                    "SELECT 1 FROM learner_revoked_receipts "
                    "WHERE tenant_scope = ? AND principal_scope = ? AND world_scope = ? AND receipt_key = ?",
                    (tenant_scope, principal_scope, world_scope, receipt_key),
                ).fetchone()
                if rev is not None:
                    conn.execute("COMMIT")
                    return "revoked", None

                row = conn.execute(
                    "SELECT trace_id, tenant_scope, principal_scope, world_scope, trial_id, "
                    "dependence_group, fence_token, stream_digest, stream_json, goal_verified "
                    "FROM learner_wake_inbox WHERE receipt_key = ?",
                    (receipt_key,),
                ).fetchone()
                if row is not None:
                    row_tenant = str(row[1] or "")
                    row_principal = str(row[2] or "")
                    row_world = str(row[3] or "")
                    conn.execute("COMMIT")
                    if (row_tenant, row_principal, row_world) != (
                        tenant_scope,
                        principal_scope,
                        world_scope,
                    ):
                        # Return no foreign details — caller surfaces indistinguishable rejection.
                        return "scope_conflict", None
                    row_json = str(row[8])
                    row_digest = str(row[7] or "") or hashlib.sha256(row_json.encode()).hexdigest()
                    existing = {
                        "trace_id": str(row[0]),
                        "trial_id": str(row[4] or "") or None,
                        "dependence_group": str(row[5] or "") or None,
                        "fence_token": int(row[6]) if row[6] is not None else None,
                        "stream_digest": row_digest,
                        "stream_json": row_json,
                        "goal_verified": None if row[9] is None else bool(row[9]),
                    }
                    if row_digest != stream_digest:
                        return "payload_conflict", existing
                    return "duplicate_match", existing

                if fence_checker is not None:
                    try:
                        fence_valid = bool(fence_checker())
                    except Exception:
                        fence_valid = False
                    if not fence_valid:
                        conn.execute("ROLLBACK")
                        return "stale_fence", None

                try:
                    conn.execute(
                        "INSERT INTO learner_wake_inbox "
                        "(tenant_scope, principal_scope, world_scope, receipt_key, trace_id, "
                        "trial_id, dependence_group, fence_token, stream_digest, domain, "
                        "episode_epoch, capabilities_json, epistemic_modality, human_reward, "
                        "goal_verified, stream_json, accepted_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            tenant_scope,
                            principal_scope,
                            world_scope,
                            receipt_key,
                            trace_id,
                            trial_id or "",
                            dependence_group or "",
                            fence_token,
                            stream_digest,
                            domain,
                            int(episode_epoch),
                            json.dumps(list(capabilities)),
                            epistemic_modality,
                            float(human_reward) if human_reward is not None else None,
                            None if goal_verified is None else int(bool(goal_verified)),
                            stream_json,
                            now_ts,
                        ),
                    )
                    conn.execute("COMMIT")
                    return "inserted", None
                except sqlite3.IntegrityError:
                    conn.execute("ROLLBACK")
                    existing_after = self.query_receipt(
                        tenant_scope=tenant_scope,
                        principal_scope=principal_scope,
                        world_scope=world_scope,
                        receipt_key=receipt_key,
                    )
                    if existing_after is None:
                        return "scope_conflict", None
                    if existing_after["stream_digest"] != stream_digest:
                        return "payload_conflict", existing_after
                    return "duplicate_match", existing_after
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def update_human_reward(
        self,
        *,
        trace_id: str,
        tenant_scope: str,
        principal_scope: str,
        world_scope: str,
        reward: float,
    ) -> int:
        """Update human reward for a trace within its owning scope; returns updated row count."""
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE learner_wake_inbox SET human_reward = ? "
                    "WHERE trace_id = ? AND tenant_scope = ? AND principal_scope = ? AND world_scope = ?",
                    (float(reward), trace_id, tenant_scope, principal_scope, world_scope),
                )
                conn.execute("COMMIT")
                return int(cur.rowcount or 0)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def record_consolidated_traces(
        self,
        entries: Sequence[tuple[str, str, str, str, str, str]],
    ) -> None:
        """Persist ``(skill_id, trace_id, tenant_scope, principal_scope, world_scope, dependence_group)`` rows."""
        if not entries:
            return
        now_c = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.executemany(
                    "INSERT OR IGNORE INTO learner_consolidated_traces "
                    "(skill_id, trace_id, tenant_scope, principal_scope, world_scope, "
                    "dependence_group, consolidated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [(sid, tid, ts, ps, ws, dg, now_c) for sid, tid, ts, ps, ws, dg in entries],
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def record_publication_intent(
        self,
        *,
        intent_id: str,
        tenant_scope: str,
        principal_scope: str,
        world_scope: str,
        payload_digest: str,
        status: str,
        skill_ids: Sequence[str],
        tier_acks: Sequence[str] = (),
        reason: str = "",
    ) -> None:
        """Upsert a durable multi-tier publication saga intent for crash recovery."""
        now_ts = time.time()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "INSERT INTO learner_publication_intents "
                    "(intent_id, tenant_scope, principal_scope, world_scope, payload_digest, "
                    "status, skill_ids_json, tier_acks_json, reason, created_at, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(intent_id) DO UPDATE SET "
                    "status = excluded.status, tier_acks_json = excluded.tier_acks_json, "
                    "reason = excluded.reason, updated_at = excluded.updated_at",
                    (
                        intent_id,
                        tenant_scope,
                        principal_scope,
                        world_scope,
                        payload_digest,
                        status,
                        json.dumps(list(skill_ids)),
                        json.dumps(list(tier_acks)),
                        reason,
                        now_ts,
                        now_ts,
                    ),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def revoke_receipt(
        self,
        *,
        tenant_scope: str,
        principal_scope: str,
        world_scope: str,
        receipt_key: str,
        reason: str = "revoked",
    ) -> list[str]:
        """Delete an inbox receipt and affected support entries, leaving a durable tombstone.

        Returns the list of deleted ``trace_id``s (and skill IDs can be invalidated by caller).
        """
        now_ts = time.time()
        deleted_traces: list[str] = []
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                rows = conn.execute(
                    "SELECT trace_id FROM learner_wake_inbox "
                    "WHERE receipt_key = ? AND tenant_scope = ? AND principal_scope = ? AND world_scope = ?",
                    (receipt_key, tenant_scope, principal_scope, world_scope),
                ).fetchall()
                deleted_traces = [str(r[0]) for r in rows]
                conn.execute(
                    "DELETE FROM learner_wake_inbox "
                    "WHERE receipt_key = ? AND tenant_scope = ? AND principal_scope = ? AND world_scope = ?",
                    (receipt_key, tenant_scope, principal_scope, world_scope),
                )
                for tid in deleted_traces:
                    conn.execute(
                        "DELETE FROM learner_consolidated_traces "
                        "WHERE trace_id = ? AND tenant_scope = ? AND principal_scope = ? AND world_scope = ?",
                        (tid, tenant_scope, principal_scope, world_scope),
                    )
                conn.execute(
                    "INSERT OR REPLACE INTO learner_revoked_receipts "
                    "(tenant_scope, principal_scope, world_scope, receipt_key, reason, revoked_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (tenant_scope, principal_scope, world_scope, receipt_key, reason, now_ts),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
        return deleted_traces

    def list_incomplete_intents(self) -> list[dict[str, Any]]:
        """Return non-terminal publication intents for crash recovery."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT intent_id, tenant_scope, principal_scope, world_scope, payload_digest, "
                "status, skill_ids_json, tier_acks_json, reason "
                "FROM learner_publication_intents "
                "WHERE status NOT IN ('published', 'rolled_back', 'rejected')"
            ).fetchall()
        return [
            {
                "intent_id": str(r[0]),
                "tenant_scope": str(r[1]),
                "principal_scope": str(r[2]),
                "world_scope": str(r[3]),
                "payload_digest": str(r[4]),
                "status": str(r[5]),
                "skill_ids": list(json.loads(str(r[6] or "[]"))),
                "tier_acks": list(json.loads(str(r[7] or "[]"))),
                "reason": str(r[8]),
            }
            for r in rows
        ]
