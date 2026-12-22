"""Durable atomic operation ledger for authorized actuator/device effects (MM-022 / CU-R07)."""

from __future__ import annotations

import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from hbllm.hcir.grounding.contracts.actions import ExecutionEnvelope, OperationLifecycleState


class EffectOperationLedger:
    """Atomic compare-and-consume ledger preventing duplicate, stale, or simulated live effects."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self._db_path: Path | None = (
            Path(db_path) if db_path is not None and str(db_path) != ":memory:" else None
        )
        self._lock = threading.RLock()
        self._ops: dict[str, dict[str, Any]] = {}
        self._by_validation: dict[str, str] = {}
        if self._db_path is not None:
            self._init_schema()

    def _connect(self) -> Any:
        from hbllm.persistence.sqlite_profiles import open_connection

        assert self._db_path is not None
        return open_connection(self._db_path, profile="event_log", isolation_level=None)

    def _init_schema(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS effect_operations (
                    operation_id TEXT PRIMARY KEY,
                    validation_id TEXT UNIQUE NOT NULL,
                    tenant_id TEXT NOT NULL,
                    principal_id TEXT NOT NULL,
                    device_id TEXT NOT NULL,
                    driver_generation INTEGER NOT NULL,
                    world_revision INTEGER NOT NULL,
                    payload_digest TEXT NOT NULL,
                    action_digest TEXT NOT NULL,
                    state TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    raw_ack_digest TEXT NOT NULL DEFAULT '',
                    feedback_digest TEXT NOT NULL DEFAULT '',
                    error_message TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def reserve_for_send(
        self,
        envelope: ExecutionEnvelope,
        *,
        expected_device_id: str,
        expected_generation: int,
        expected_tenant_id: str,
        expected_principal_id: str = "",
        allow_simulated: bool = False,
        now: float | None = None,
    ) -> tuple[bool, str]:
        """Atomically reserve an operation for a single actuator send."""
        if not envelope.operation_id or not envelope.validation_id:
            return False, "ExecutionEnvelope missing operation_id or validation_id"
        if envelope.mode != "live" and not allow_simulated:
            return False, f"Non-live envelope mode '{envelope.mode}' cannot reach live actuator"
        eff_now = time.time() if now is None else float(now)
        if envelope.expires_at <= 0.0 or eff_now > envelope.expires_at:
            return False, "ExecutionEnvelope expired prior to reservation"
        if envelope.device_id != expected_device_id:
            return (
                False,
                f"Envelope device '{envelope.device_id}' mismatches target '{expected_device_id}'",
            )
        if int(envelope.driver_generation) != int(expected_generation):
            return (
                False,
                f"Envelope driver_generation {envelope.driver_generation} != current {expected_generation}",
            )
        eff_tenant = str(expected_tenant_id or "default")
        if envelope.tenant_id != eff_tenant:
            return (
                False,
                f"Envelope tenant '{envelope.tenant_id}' mismatches '{eff_tenant}'",
            )
        eff_principal = str(expected_principal_id or "")
        if envelope.principal_id != eff_principal:
            return (
                False,
                f"Envelope principal '{envelope.principal_id}' mismatches '{eff_principal}'",
            )

        init_state = (
            OperationLifecycleState.RESERVED.value
            if envelope.mode == "live"
            else OperationLifecycleState.SIMULATED.value
        )
        if self._db_path is not None:
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(
                        "INSERT INTO effect_operations ("
                        "operation_id, validation_id, tenant_id, principal_id, device_id, "
                        "driver_generation, world_revision, payload_digest, action_digest, "
                        "state, mode, created_at, updated_at"
                        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            envelope.operation_id,
                            envelope.validation_id,
                            envelope.tenant_id,
                            envelope.principal_id,
                            envelope.device_id,
                            int(envelope.driver_generation),
                            int(envelope.world_revision),
                            envelope.payload_digest,
                            envelope.action_digest,
                            init_state,
                            envelope.mode,
                            eff_now,
                            eff_now,
                        ),
                    )
                    conn.execute("COMMIT")
                    return True, ""
                except sqlite3.IntegrityError:
                    conn.execute("ROLLBACK")
                    return (
                        False,
                        f"Duplicate operation_id '{envelope.operation_id}' or validation_id '{envelope.validation_id}'",
                    )
                except Exception:
                    conn.execute("ROLLBACK")
                    raise

        with self._lock:
            if envelope.operation_id in self._ops or envelope.validation_id in self._by_validation:
                return (
                    False,
                    f"Duplicate operation_id '{envelope.operation_id}' or validation_id '{envelope.validation_id}'",
                )
            self._ops[envelope.operation_id] = {
                "operation_id": envelope.operation_id,
                "validation_id": envelope.validation_id,
                "tenant_id": envelope.tenant_id,
                "principal_id": envelope.principal_id,
                "device_id": envelope.device_id,
                "driver_generation": int(envelope.driver_generation),
                "world_revision": int(envelope.world_revision),
                "payload_digest": envelope.payload_digest,
                "action_digest": envelope.action_digest,
                "state": init_state,
                "mode": envelope.mode,
                "raw_ack_digest": "",
                "feedback_digest": "",
                "error_message": "",
                "created_at": eff_now,
                "updated_at": eff_now,
            }
            self._by_validation[envelope.validation_id] = envelope.operation_id
            return True, ""

    def _cas_transition(
        self,
        operation_id: str,
        allowed_from: tuple[str, ...],
        new_state: str,
        **fields: Any,
    ) -> bool:
        now_ts = time.time()
        if self._db_path is not None:
            set_cols = ["state = ?", "updated_at = ?"]
            params: list[Any] = [new_state, now_ts]
            for key, val in fields.items():
                if key in ("raw_ack_digest", "feedback_digest", "error_message"):
                    set_cols.append(f"{key} = ?")
                    params.append(str(val))
            placeholders = ", ".join("?" for _ in allowed_from)
            params.extend([operation_id, *allowed_from])
            with closing(self._connect()) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    cur = conn.execute(
                        f"UPDATE effect_operations SET {', '.join(set_cols)} "  # nosec B608
                        f"WHERE operation_id = ? AND state IN ({placeholders})",
                        params,
                    )
                    conn.execute("COMMIT")
                    return cur.rowcount == 1
                except Exception:
                    conn.execute("ROLLBACK")
                    raise

        with self._lock:
            row = self._ops.get(operation_id)
            if row is None or row["state"] not in allowed_from:
                return False
            row["state"] = new_state
            row["updated_at"] = now_ts
            for key, val in fields.items():
                if key in ("raw_ack_digest", "feedback_digest", "error_message"):
                    row[key] = str(val)
            return True

    def mark_sent(self, operation_id: str, *, raw_ack_digest: str = "") -> bool:
        return self._cas_transition(
            operation_id,
            (OperationLifecycleState.RESERVED.value,),
            OperationLifecycleState.SENT.value,
            raw_ack_digest=raw_ack_digest,
        )

    def mark_unknown(self, operation_id: str, *, reason: str) -> bool:
        return self._cas_transition(
            operation_id,
            (OperationLifecycleState.RESERVED.value, OperationLifecycleState.SENT.value),
            OperationLifecycleState.UNKNOWN.value,
            error_message=reason,
        )

    def mark_reported(
        self,
        operation_id: str,
        *,
        success: bool,
        feedback_digest: str = "",
        error_message: str = "",
    ) -> bool:
        target = (
            OperationLifecycleState.REPORTED.value
            if success
            else OperationLifecycleState.FAILED.value
        )
        return self._cas_transition(
            operation_id,
            (OperationLifecycleState.RESERVED.value, OperationLifecycleState.SENT.value),
            target,
            feedback_digest=feedback_digest,
            error_message=error_message,
        )

    def mark_verified(self, operation_id: str, *, verified: bool, reason: str = "") -> bool:
        target = (
            OperationLifecycleState.VERIFIED.value
            if verified
            else OperationLifecycleState.FAILED.value
        )
        return self._cas_transition(
            operation_id,
            (OperationLifecycleState.REPORTED.value,),
            target,
            error_message=reason,
        )

    def get_operation(self, operation_id: str) -> dict[str, Any] | None:
        if self._db_path is not None:
            with closing(self._connect()) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT * FROM effect_operations WHERE operation_id = ?",
                    (operation_id,),
                ).fetchone()
                return dict(row) if row is not None else None
        with self._lock:
            row = self._ops.get(operation_id)
            return dict(row) if row is not None else None
