"""Bottom-Up Symbolic Option & Skill Consolidation into HCIR `SkillNode`s."""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.receipt import ExecutionReceipt, ExecutionReceiptLookup
from hbllm.hcir.skills.library_learner import LibraryLearner, StreamRecordOutcome
from hbllm.hcir.types import EpistemicModality, Provenance
from hbllm.persistence.sqlite_profiles import open_connection


@dataclass
class DiscoveredOption:
    """Learned multi-step symbolic option compiled to an ISA v2 SkillNode."""

    option_id: str
    action_sequence: tuple[Any, ...]
    description: str = ""
    confidence: float = 0.8
    bottleneck: Any = None
    params: dict[str, Any] = field(default_factory=dict)

    def to_declarative_skill(self) -> Any:
        from hbllm.hcir.skills.declarative import (
            DeclarativeNeuroSymbolicSkill,
            SubgoalSequence,
            SymbolicSubgoal,
        )
        from hbllm.hcir.spatial_entities import SpatialActionIntent

        skill = DeclarativeNeuroSymbolicSkill()
        skill.skill_name = self.option_id
        skill.description = self.description
        skill.program = SubgoalSequence(
            *[
                SymbolicSubgoal(intent=SpatialActionIntent.ACTUATE, target_query={"action": a})
                for a in self.action_sequence
            ]
        )
        return skill

    def _compile_stream(self) -> InstructionStream:
        instructions: list[Instruction] = [
            Instruction(
                opcode=Opcode.UNIFY,
                params={"pattern": {"node_type": "goal"}, "bind": "$r1"},
                cost_estimate=1,
            )
        ]
        for idx, act in enumerate(self.action_sequence):
            instructions.append(
                Instruction(
                    opcode=Opcode.EXECUTE,
                    params={
                        "capability": "motor.interact",
                        "params": {"step_index": idx, "action_id": act},
                        "bind": "$r2",
                    },
                    cost_estimate=5,
                )
            )
        yield_reg = "$r2" if self.action_sequence else "$r1"
        instructions.append(
            Instruction(opcode=Opcode.RETURN, params={"yield": [yield_reg]}, cost_estimate=0)
        )
        return InstructionStream(
            author="option_discovery",
            description=self.description or f"Option {self.option_id}",
            instructions=instructions,
        )

    def to_skill_node(
        self,
        *,
        verified_receipt: ExecutionReceipt | None = None,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        authoritative_receipts: Any | None = None,
        expected_scope: str | None = None,
        expected_outcome: Any | None = None,
        tenant_id: str | None = None,
    ) -> SkillNode:
        target_val: Any = (
            list(self.bottleneck) if isinstance(self.bottleneck, (tuple, list)) else self.bottleneck
        )
        stream = self._compile_stream()
        is_verified = _verify_option_execution_receipt(
            self,
            stream,
            verified_receipt,
            receipt_lookup=receipt_lookup,
            authoritative_receipts=authoritative_receipts,
            expected_scope=expected_scope,
            expected_outcome=expected_outcome,
            tenant_id=tenant_id,
        )
        postcondition = (
            {"intent": "reach_bottleneck", "target": "?target"}
            if self.bottleneck is not None
            else None
        )
        parameters = (
            [{"name": "?target", "type": "any", "default": target_val}]
            if self.bottleneck is not None
            else [{"name": "?params", "type": "dict"}]
        )
        return SkillNode(
            id=f"option_skill_{self.option_id}",
            skill_name=self.option_id,
            description=self.description or f"Discovered {len(self.action_sequence)}-step option",
            parameters=parameters,
            postcondition_pattern=postcondition,
            bytecode_stream=stream.model_dump(),
            alpha_success=2.0 if is_verified else 1.0,
            beta_failure=1.0,
            success_rate=self.confidence if is_verified else 0.0,
            lifecycle=NodeLifecycle.ACTIVE if is_verified else NodeLifecycle.OBSERVED,
            provenance=Provenance(created_by="option_discovery"),
            properties={"sequence": [{"action_id": a} for a in self.action_sequence]},
            tags=["discovered_option", "domain_blind"],
        )


def _verify_option_execution_receipt(
    option: DiscoveredOption,
    stream: InstructionStream,
    receipt: ExecutionReceipt | None,
    *,
    receipt_lookup: ExecutionReceiptLookup | None = None,
    authoritative_receipts: Any | None = None,
    expected_scope: str | None = None,
    expected_outcome: Any | None = None,
    tenant_id: str | None = None,
) -> bool:
    """Verify a kernel-issued ExecutionReceipt against *option*, scope, tenant, and effect."""
    if not isinstance(receipt, ExecutionReceipt):
        return False
    lookup = receipt_lookup if receipt_lookup is not None else authoritative_receipts
    if not isinstance(lookup, ExecutionReceiptLookup):
        return False
    if receipt.success is not True or receipt.error is not None or not receipt.execution_id.strip():
        return False
    if not lookup.verify_issued(receipt):
        return False
    issued_record = lookup.get_issued_record(receipt.execution_id)
    if issued_record is None:
        return False
    _, issued_tenant, issued_scope = issued_record
    if not issued_tenant or receipt.outputs.get("tenant_id") != issued_tenant:
        return False
    if tenant_id is not None and tenant_id != issued_tenant:
        return False
    if "branch_mode" not in receipt.outputs:
        return False
    branch_mode = str(receipt.outputs.get("branch_mode", "")).strip().lower()
    if branch_mode not in {"live", "reality"} or receipt.outputs.get("simulated") is True:
        return False
    if not isinstance(expected_scope, str) or not expected_scope.strip():
        return False
    if receipt.outputs.get("scope_key") != expected_scope or issued_scope != expected_scope:
        return False
    sem_match = bool(
        receipt.semantic_stream_hash
        and receipt.semantic_stream_hash == stream.compute_semantic_full_hash()
    )
    full_match = bool(
        receipt.instruction_stream_full_hash
        and receipt.instruction_stream_full_hash == stream.compute_full_hash()
    )
    if not (sem_match or full_match):
        return False
    if not option.action_sequence or "motor.interact" not in receipt.capabilities_used:
        return False
    if expected_outcome is None:
        return False
    observed = receipt.outputs.get("observed_outcome", receipt.outputs.get("return_value"))
    if observed != expected_outcome:
        return False
    return True


class _SQLiteOptionReceiptDedup:
    """Two-phase leased SQLite dedup store preventing concurrent steals and crash drops."""

    def __init__(self, db_path: str | Path, *, default_lease_ttl_s: float = 30.0) -> None:
        if (
            isinstance(default_lease_ttl_s, bool)
            or not isinstance(default_lease_ttl_s, (int, float))
            or not math.isfinite(float(default_lease_ttl_s))
            or float(default_lease_ttl_s) <= 0.0
        ):
            raise ValueError(f"Invalid default_lease_ttl_s: {default_lease_ttl_s!r}")
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._default_lease_ttl_s = float(default_lease_ttl_s)
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS option_receipt_dedup (
                    receipt_key TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'committed',
                    owner_id TEXT NOT NULL DEFAULT '',
                    reserved_at REAL NOT NULL DEFAULT 0.0,
                    lease_expires_at REAL NOT NULL DEFAULT 0.0,
                    fence_token INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(option_receipt_dedup)").fetchall()
            }
            if "status" not in cols:
                conn.execute(
                    "ALTER TABLE option_receipt_dedup ADD COLUMN status TEXT NOT NULL DEFAULT 'committed'"
                )
            if "owner_id" not in cols:
                conn.execute(
                    "ALTER TABLE option_receipt_dedup ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''"
                )
            if "reserved_at" not in cols:
                conn.execute(
                    "ALTER TABLE option_receipt_dedup ADD COLUMN reserved_at REAL NOT NULL DEFAULT 0.0"
                )
            if "lease_expires_at" not in cols:
                conn.execute(
                    "ALTER TABLE option_receipt_dedup ADD COLUMN lease_expires_at REAL NOT NULL DEFAULT 0.0"
                )
            if "fence_token" not in cols:
                conn.execute(
                    "ALTER TABLE option_receipt_dedup ADD COLUMN fence_token INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS option_learning_outbox (
                    receipt_key TEXT PRIMARY KEY,
                    option_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL DEFAULT '',
                    trial_id TEXT NOT NULL DEFAULT '',
                    stream_json TEXT NOT NULL,
                    capabilities_json TEXT NOT NULL DEFAULT '[]',
                    domain TEXT NOT NULL DEFAULT 'option_discovery',
                    owner_id TEXT NOT NULL DEFAULT '',
                    fence_token INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'staged',
                    disposition TEXT NOT NULL DEFAULT '',
                    learner_trace_id TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL DEFAULT 0.0
                )
                """
            )

    def _connect(self) -> Any:
        return open_connection(self._db_path, profile="event_log", isolation_level=None)

    def _resolve_ttl(self, lease_ttl_s: float | None) -> float:
        ttl = self._default_lease_ttl_s if lease_ttl_s is None else float(lease_ttl_s)
        if isinstance(lease_ttl_s, bool) or not math.isfinite(ttl) or ttl <= 0.0:
            raise ValueError(f"Invalid lease_ttl_s: {lease_ttl_s!r}")
        return ttl

    def reserve_fenced(
        self,
        receipt_key: str,
        owner_id: str,
        *,
        lease_ttl_s: float | None = None,
        now: float | None = None,
    ) -> int | None:
        """Acquire an exclusive leased reservation and return a monotonic fence token.

        Active unexpired leases CANNOT be stolen by another owner. Only missing rows or
        explicitly expired leases can be claimed/reclaimed.
        """
        ttl = self._resolve_ttl(lease_ttl_s)
        ts = time.time() if now is None else float(now)
        expires_at = ts + ttl
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT status, owner_id, lease_expires_at, fence_token "
                    "FROM option_receipt_dedup WHERE receipt_key = ?",
                    (receipt_key,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO option_receipt_dedup "
                        "(receipt_key, status, owner_id, reserved_at, lease_expires_at, fence_token) "
                        "VALUES (?, 'reserved', ?, ?, ?, 1)",
                        (receipt_key, owner_id, ts, expires_at),
                    )
                    conn.execute("COMMIT")
                    return 1
                status = str(row[0])
                existing_expires = float(row[2] or 0.0)
                if status == "committed":
                    conn.execute("COMMIT")
                    return None
                if status == "reserved" and existing_expires > ts:
                    conn.execute("COMMIT")
                    return None
                next_token = int(row[3] or 0) + 1
                cur = conn.execute(
                    "UPDATE option_receipt_dedup "
                    "SET owner_id = ?, reserved_at = ?, lease_expires_at = ?, fence_token = ? "
                    "WHERE receipt_key = ? AND status = 'reserved' AND lease_expires_at <= ?",
                    (owner_id, ts, expires_at, next_token, receipt_key, ts),
                )
                conn.execute("COMMIT")
                return next_token if cur.rowcount == 1 else None
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def reserve(
        self,
        receipt_key: str,
        owner_id: str,
        *,
        lease_ttl_s: float | None = None,
        now: float | None = None,
    ) -> bool:
        """Reserve an uncommitted receipt slot or reclaim only an expired lease."""
        return (
            self.reserve_fenced(receipt_key, owner_id, lease_ttl_s=lease_ttl_s, now=now) is not None
        )

    def commit(
        self,
        receipt_key: str,
        owner_id: str,
        *,
        fence_token: int | None = None,
    ) -> bool:
        """Finalize a reserved receipt iff caller still owns the matching reservation/token."""
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if fence_token is not None:
                    cur = conn.execute(
                        "UPDATE option_receipt_dedup "
                        "SET status = 'committed', lease_expires_at = 0.0 "
                        "WHERE receipt_key = ? AND status = 'reserved' "
                        "AND owner_id = ? AND fence_token = ?",
                        (receipt_key, owner_id, int(fence_token)),
                    )
                    if cur.rowcount == 1:
                        conn.execute(
                            "UPDATE option_learning_outbox "
                            "SET status = 'committed', owner_id = ?, fence_token = ?, updated_at = ? "
                            "WHERE receipt_key = ?",
                            (owner_id, int(fence_token), time.time(), receipt_key),
                        )
                else:
                    cur = conn.execute(
                        "UPDATE option_receipt_dedup "
                        "SET status = 'committed', lease_expires_at = 0.0 "
                        "WHERE receipt_key = ? AND status = 'reserved' AND owner_id = ?",
                        (receipt_key, owner_id),
                    )
                    if cur.rowcount == 1:
                        conn.execute(
                            "UPDATE option_learning_outbox "
                            "SET status = 'committed', owner_id = ?, updated_at = ? "
                            "WHERE receipt_key = ?",
                            (owner_id, time.time(), receipt_key),
                        )
                conn.execute("COMMIT")
                return bool(cur.rowcount == 1)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release_reservation(
        self,
        receipt_key: str,
        owner_id: str,
        *,
        fence_token: int | None = None,
    ) -> bool:
        """Release an uncommitted reservation iff caller still owns the matching token."""
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if fence_token is not None:
                    cur = conn.execute(
                        "DELETE FROM option_receipt_dedup "
                        "WHERE receipt_key = ? AND status = 'reserved' "
                        "AND owner_id = ? AND fence_token = ?",
                        (receipt_key, owner_id, int(fence_token)),
                    )
                else:
                    cur = conn.execute(
                        "DELETE FROM option_receipt_dedup "
                        "WHERE receipt_key = ? AND status = 'reserved' AND owner_id = ?",
                        (receipt_key, owner_id),
                    )
                conn.execute("COMMIT")
                return bool(cur.rowcount == 1)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def claim(self, receipt_key: str, *, now: float | None = None) -> bool:
        """Atomically claim a receipt as committed iff unclaimed or lease-expired."""
        ts = time.time() if now is None else float(now)
        owner = f"direct:{uuid.uuid4().hex}"
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT status, lease_expires_at, fence_token "
                    "FROM option_receipt_dedup WHERE receipt_key = ?",
                    (receipt_key,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO option_receipt_dedup "
                        "(receipt_key, status, owner_id, reserved_at, lease_expires_at, fence_token) "
                        "VALUES (?, 'committed', ?, ?, 0.0, 1)",
                        (receipt_key, owner, ts),
                    )
                    conn.execute("COMMIT")
                    return True
                status = str(row[0])
                existing_expires = float(row[1] or 0.0)
                if status != "reserved" or existing_expires > ts:
                    conn.execute("COMMIT")
                    return False
                next_token = int(row[2] or 0) + 1
                cur = conn.execute(
                    "UPDATE option_receipt_dedup "
                    "SET status = 'committed', owner_id = ?, reserved_at = ?, "
                    "lease_expires_at = 0.0, fence_token = ? "
                    "WHERE receipt_key = ? AND status = 'reserved' AND lease_expires_at <= ?",
                    (owner, ts, next_token, receipt_key, ts),
                )
                conn.execute("COMMIT")
                return bool(cur.rowcount == 1)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def is_active_owner(
        self,
        receipt_key: str,
        owner_id: str,
        *,
        fence_token: int | None = None,
        now: float | None = None,
    ) -> bool:
        """Return True iff `owner_id` holds an active unexpired fenced reservation."""
        ts = time.time() if now is None else float(now)
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT status, owner_id, lease_expires_at, fence_token "
                "FROM option_receipt_dedup WHERE receipt_key = ?",
                (receipt_key,),
            ).fetchone()
        if row is None:
            return False
        if str(row[0]) != "reserved" or str(row[1]) != owner_id:
            return False
        if float(row[2] or 0.0) <= ts:
            return False
        if fence_token is not None and int(row[3] or 0) != int(fence_token):
            return False
        return True

    def stage_outbox(
        self,
        receipt_key: str,
        *,
        option_id: str,
        tenant_id: str,
        trial_id: str,
        stream_json: str,
        capabilities_json: str,
        domain: str,
        owner_id: str,
        fence_token: int,
        now: float | None = None,
    ) -> bool:
        """Persist recoverable learning intent iff caller owns the active fenced lease."""
        ts = time.time() if now is None else float(now)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT status, owner_id, lease_expires_at, fence_token "
                    "FROM option_receipt_dedup WHERE receipt_key = ?",
                    (receipt_key,),
                ).fetchone()
                if (
                    row is None
                    or str(row[0]) != "reserved"
                    or str(row[1]) != owner_id
                    or float(row[2] or 0.0) <= ts
                    or int(row[3] or 0) != int(fence_token)
                ):
                    conn.execute("ROLLBACK")
                    return False
                conn.execute(
                    """
                    INSERT INTO option_learning_outbox (
                        receipt_key, option_id, tenant_id, trial_id, stream_json,
                        capabilities_json, domain, owner_id, fence_token, status,
                        disposition, learner_trace_id, reason, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'staged', '', '', '', ?)
                    ON CONFLICT(receipt_key) DO UPDATE SET
                        option_id = excluded.option_id,
                        tenant_id = excluded.tenant_id,
                        trial_id = excluded.trial_id,
                        stream_json = excluded.stream_json,
                        capabilities_json = excluded.capabilities_json,
                        domain = excluded.domain,
                        owner_id = excluded.owner_id,
                        fence_token = excluded.fence_token,
                        status = CASE
                            WHEN option_learning_outbox.status = 'committed' THEN 'committed'
                            ELSE 'staged'
                        END,
                        updated_at = excluded.updated_at
                    """,
                    (
                        receipt_key,
                        option_id,
                        tenant_id,
                        trial_id,
                        stream_json,
                        capabilities_json,
                        domain,
                        owner_id,
                        int(fence_token),
                        ts,
                    ),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def record_learner_outcome(
        self,
        receipt_key: str,
        owner_id: str,
        fence_token: int,
        *,
        disposition: str,
        trace_id: str = "",
        reason: str = "",
        now: float | None = None,
    ) -> bool:
        """Record durable learner acknowledgement in outbox iff caller holds active fence."""
        ts = time.time() if now is None else float(now)
        if disposition in ("accepted", "already_accepted"):
            next_status = "learner_accepted"
        elif disposition == "unknown":
            next_status = "uncertain"
        else:
            next_status = "rejected"
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                cur = conn.execute(
                    "UPDATE option_learning_outbox "
                    "SET status = ?, disposition = ?, learner_trace_id = ?, reason = ?, updated_at = ? "
                    "WHERE receipt_key = ? AND owner_id = ? AND fence_token = ? AND status != 'committed'",
                    (
                        next_status,
                        disposition,
                        trace_id,
                        reason,
                        ts,
                        receipt_key,
                        owner_id,
                        int(fence_token),
                    ),
                )
                conn.execute("COMMIT")
                return bool(cur.rowcount == 1)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_rejected(
        self,
        receipt_key: str,
        owner_id: str,
        *,
        fence_token: int | None = None,
        disposition: str = "rejected",
        reason: str = "",
        keep_recoverable: bool = False,
        now: float | None = None,
    ) -> bool:
        """Record rejection or uncertain learner outcome and release caller reservation."""
        ts = time.time() if now is None else float(now)
        outbox_status = "uncertain" if keep_recoverable else "rejected"
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE option_learning_outbox "
                    "SET status = ?, disposition = ?, reason = ?, owner_id = ?, updated_at = ? "
                    "WHERE receipt_key = ? AND status != 'committed'",
                    (outbox_status, disposition, reason, owner_id, ts, receipt_key),
                )
                if fence_token is not None:
                    cur = conn.execute(
                        "DELETE FROM option_receipt_dedup "
                        "WHERE receipt_key = ? AND status = 'reserved' "
                        "AND owner_id = ? AND fence_token = ?",
                        (receipt_key, owner_id, int(fence_token)),
                    )
                else:
                    cur = conn.execute(
                        "DELETE FROM option_receipt_dedup "
                        "WHERE receipt_key = ? AND status = 'reserved' AND owner_id = ?",
                        (receipt_key, owner_id),
                    )
                conn.execute("COMMIT")
                return bool(cur.rowcount == 1)
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def pending_outbox_entries(self) -> list[dict[str, Any]]:
        """List recoverable outbox intents not yet committed in dedup store."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT receipt_key, option_id, tenant_id, trial_id, stream_json, "
                "capabilities_json, domain, owner_id, fence_token, status, disposition, "
                "learner_trace_id, reason, updated_at "
                "FROM option_learning_outbox "
                "WHERE status IN ('staged', 'learner_accepted', 'uncertain') "
                "ORDER BY updated_at ASC, receipt_key ASC"
            ).fetchall()
        return [
            {
                "receipt_key": str(row[0]),
                "option_id": str(row[1]),
                "tenant_id": str(row[2]) or None,
                "trial_id": str(row[3]) or None,
                "stream_json": str(row[4]),
                "capabilities_used": list(json.loads(str(row[5] or "[]"))),
                "domain": str(row[6] or "option_discovery"),
                "owner_id": str(row[7] or ""),
                "fence_token": int(row[8] or 0),
                "status": str(row[9] or ""),
                "disposition": str(row[10] or ""),
                "learner_trace_id": str(row[11] or ""),
                "reason": str(row[12] or ""),
                "updated_at": float(row[13] or 0.0),
            }
            for row in rows
        ]


class SymbolicOptionDiscovery:
    """Maintains recurring multi-step action motifs as executable `SkillNode`s."""

    def __init__(
        self,
        *,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        recorded_receipt_keys: set[str] | None = None,
        dedup_db_path: str | Path | None = None,
        reservation_ttl_s: float = 30.0,
        tenant_id: str | None = None,
        durable_learning_required: bool = False,
        durable_learning_available: bool = False,
    ) -> None:
        self.discovered_options: dict[str, DiscoveredOption] = {}
        self._receipt_lookup: ExecutionReceiptLookup | None = receipt_lookup
        self._tenant_id: str | None = tenant_id
        self._durable_learning_required: bool = bool(durable_learning_required)
        self._durable_learning_available: bool = bool(durable_learning_available)
        self._instance_id: str = uuid.uuid4().hex
        self._lock = threading.Lock()
        self._in_flight_receipt_keys: set[str] = set()
        self._recorded_receipt_keys: set[str] = (
            recorded_receipt_keys if recorded_receipt_keys is not None else set()
        )
        self._dedup_store: _SQLiteOptionReceiptDedup | None = (
            _SQLiteOptionReceiptDedup(dedup_db_path, default_lease_ttl_s=reservation_ttl_s)
            if dedup_db_path is not None
            else None
        )

    def register_sequence(
        self, option_id: str, seq: Sequence[Any], description: str = ""
    ) -> SkillNode:
        opt = DiscoveredOption(
            option_id=option_id,
            action_sequence=tuple(seq),
            description=description,
        )
        self.discovered_options[option_id] = opt
        return opt.to_skill_node()

    def induce_option(
        self,
        bottleneck: Any = None,
        subgoal_sequence: Sequence[Any] = (),
        option_id: str | None = None,
    ) -> DiscoveredOption:
        seq = tuple(subgoal_sequence)
        if not seq:
            raise ValueError("subgoal_sequence must be non-empty")
        oid = option_id or f"opt_{bottleneck}"
        opt = DiscoveredOption(
            option_id=oid,
            action_sequence=seq,
            description=f"Option induced for {oid}",
            bottleneck=bottleneck,
        )
        self.discovered_options[oid] = opt
        return opt

    def _validate_learner_outcome(
        self,
        outcome: StreamRecordOutcome,
        *,
        receipt_key: str,
        trial_id: str,
        fence_token: int | None,
        expected_stream_digest: str,
        require_durable: bool,
        learner: Any | None = None,
    ) -> StreamRecordOutcome:
        """Verify learner acknowledgement binds exact receipt, trial, digest, fence, and durability."""
        if not outcome.accepted or outcome.disposition not in ("accepted", "already_accepted"):
            return outcome
        if not outcome.trace_id or outcome.receipt_key != receipt_key:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason=f"mismatched_ack_receipt_or_trace:{outcome.receipt_key!r}",
                trace_id=outcome.trace_id,
                receipt_key=receipt_key,
                trial_id=trial_id,
                fence_token=fence_token,
            )
        if not outcome.trial_id or outcome.trial_id != trial_id:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason=f"mismatched_ack_trial_id:{outcome.trial_id!r}",
                trace_id=outcome.trace_id,
                receipt_key=receipt_key,
                trial_id=trial_id,
                fence_token=fence_token,
            )
        if outcome.stream_digest != expected_stream_digest:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="mismatched_ack_stream_digest",
                trace_id=outcome.trace_id,
                receipt_key=receipt_key,
                trial_id=trial_id,
                fence_token=fence_token,
            )
        if fence_token is not None:
            if (
                outcome.fence_token is None
                or isinstance(outcome.fence_token, bool)
                or not isinstance(outcome.fence_token, int)
                or outcome.fence_token <= 0
            ):
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason=f"missing_or_invalid_ack_fence_token:{outcome.fence_token!r}",
                    trace_id=outcome.trace_id,
                    receipt_key=receipt_key,
                    trial_id=trial_id,
                    fence_token=fence_token,
                )
            if outcome.disposition == "accepted" and outcome.fence_token != fence_token:
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason=f"mismatched_ack_fence_token:{outcome.fence_token!r}",
                    trace_id=outcome.trace_id,
                    receipt_key=receipt_key,
                    trial_id=trial_id,
                    fence_token=fence_token,
                )
            # Reconciled already_accepted rows retain immutable historical acceptance fence <= current recovery lease
            if outcome.disposition == "already_accepted" and outcome.fence_token > fence_token:
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason=f"future_ack_fence_token:{outcome.fence_token!r}",
                    trace_id=outcome.trace_id,
                    receipt_key=receipt_key,
                    trial_id=trial_id,
                    fence_token=fence_token,
                )
        if require_durable:
            if not outcome.durable_persisted:
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason="volatile_learner_with_durable_outbox",
                    trace_id=outcome.trace_id,
                    receipt_key=receipt_key,
                    trial_id=trial_id,
                    fence_token=fence_token,
                )
            if learner is not None and not isinstance(learner, LibraryLearner):
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason="unverified_custom_durable_claim",
                    trace_id=outcome.trace_id,
                    receipt_key=receipt_key,
                    trial_id=trial_id,
                    fence_token=fence_token,
                )
        return outcome

    def _query_learner_status(
        self,
        learner: Any,
        *,
        receipt_key: str,
        tenant_id: str | None,
        trial_id: str,
        fence_token: int | None,
        expected_stream_digest: str,
    ) -> StreamRecordOutcome | None:
        try:
            query_fn = learner.query_receipt_status
        except AttributeError:
            return None
        if not callable(query_fn):
            return None
        try:
            res = query_fn(receipt_key, tenant_id=tenant_id)
        except (OSError, sqlite3.Error, RuntimeError) as exc:
            return StreamRecordOutcome(
                disposition="unknown",
                accepted=False,
                reason=f"sink_query_io_error:{type(exc).__name__}",
                receipt_key=receipt_key,
                trial_id=trial_id,
                fence_token=fence_token,
            )
        except Exception:
            return None
        if isinstance(res, StreamRecordOutcome):
            return self._validate_learner_outcome(
                res,
                receipt_key=receipt_key,
                trial_id=trial_id,
                fence_token=fence_token,
                expected_stream_digest=expected_stream_digest,
                require_durable=self._dedup_store is not None,
                learner=learner,
            )
        return None

    def _invoke_learner_record_stream(
        self,
        learner: Any,
        stream: InstructionStream,
        *,
        tenant_id: str | None,
        capabilities_used: Sequence[str],
        domain: str,
        receipt_key: str,
        trial_id: str,
        fence_token: int | None,
        fence_checker: Callable[[], bool] | None,
        expected_stream_digest: str,
    ) -> StreamRecordOutcome:
        """Pass verified handoff metadata and require typed exact-bound acknowledgement."""
        kwargs: dict[str, Any] = {
            "success": True,
            "tenant_id": tenant_id,
            "domain": domain,
            "capabilities_used": capabilities_used,
            "epistemic_modality": EpistemicModality.OBSERVED,
            "receipt_key": receipt_key,
            "trial_id": trial_id,
            "fence_token": fence_token,
            "fence_checker": fence_checker,
        }
        try:
            if isinstance(learner, LibraryLearner):
                raw_outcome = learner.record_stream(stream, **kwargs)
            else:
                try:
                    sig = inspect.signature(learner.record_stream)
                    accepts_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    )
                    if not accepts_var_kw:
                        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
                except (TypeError, ValueError):
                    pass
                raw = learner.record_stream(stream, **kwargs)
                if isinstance(raw, StreamRecordOutcome):
                    raw_outcome = raw
                elif raw is False:
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="custom_rejected",
                        receipt_key=receipt_key,
                        trial_id=trial_id,
                        fence_token=fence_token,
                    )
                else:
                    return StreamRecordOutcome(
                        disposition="unknown",
                        accepted=False,
                        reason="untyped_or_unacknowledged_return",
                        receipt_key=receipt_key,
                        trial_id=trial_id,
                        fence_token=fence_token,
                    )
        except (OSError, sqlite3.Error) as exc:
            return StreamRecordOutcome(
                disposition="unknown",
                accepted=False,
                reason=f"sink_write_io_error:{type(exc).__name__}",
                receipt_key=receipt_key,
                trial_id=trial_id,
                fence_token=fence_token,
            )
        return self._validate_learner_outcome(
            raw_outcome,
            receipt_key=receipt_key,
            trial_id=trial_id,
            fence_token=fence_token,
            expected_stream_digest=expected_stream_digest,
            require_durable=self._dedup_store is not None,
            learner=learner,
        )

    def emit_to_library_learner(
        self,
        option: DiscoveredOption,
        learner: Any,
        *,
        tenant_id: str | None = None,
        verified_receipt: ExecutionReceipt | None = None,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        authoritative_receipts: Any | None = None,
        expected_scope: str | None = None,
        expected_outcome: Any | None = None,
        trial_id: str | None = None,
    ) -> StreamRecordOutcome:
        """Emit a discovered option's ISA v2 stream into ``LibraryLearner``."""
        effective_tenant = tenant_id if tenant_id is not None else self._tenant_id
        # Reject per-call swapped lookup when runtime bound a canonical ExecutionReceiptLookup
        if self._receipt_lookup is not None:
            if (receipt_lookup is not None and receipt_lookup is not self._receipt_lookup) or (
                authoritative_receipts is not None
                and authoritative_receipts is not self._receipt_lookup
            ):
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason="untrusted_per_call_receipt_lookup",
                )
            lookup: Any | None = self._receipt_lookup
        else:
            lookup = receipt_lookup if receipt_lookup is not None else authoritative_receipts
        skill_node = option.to_skill_node(
            verified_receipt=verified_receipt,
            receipt_lookup=lookup if isinstance(lookup, ExecutionReceiptLookup) else None,
            authoritative_receipts=lookup,
            expected_scope=expected_scope,
            expected_outcome=expected_outcome,
            tenant_id=effective_tenant,
        )
        if skill_node.bytecode_stream is None:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="missing_bytecode_stream",
            )
        stream = InstructionStream.model_validate(skill_node.bytecode_stream)
        is_verified = skill_node.lifecycle == NodeLifecycle.ACTIVE
        if not is_verified:
            learner.record_stream(
                stream,
                success=False,
                tenant_id=effective_tenant,
                domain="option_discovery",
                epistemic_modality=EpistemicModality.HYPOTHETICAL,
                non_executable=True,
            )
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="unverified_option",
            )
        assert verified_receipt is not None
        assert isinstance(lookup, ExecutionReceiptLookup)
        issued_rec = lookup.get_issued_record(verified_receipt.execution_id)
        bound_tenant = issued_rec[1] if issued_rec is not None else effective_tenant
        if (
            effective_tenant is not None
            and bound_tenant is not None
            and effective_tenant != bound_tenant
        ):
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="tenant_mismatch",
            )
        receipt_key = (
            f"{verified_receipt.execution_id}:{verified_receipt.compute_certificate_hash()}"
        )
        resolved_trial = trial_id or verified_receipt.execution_id
        if self._durable_learning_required and not self._durable_learning_available:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="durable_learning_unavailable_for_postgres_deployment",
                receipt_key=receipt_key,
                trial_id=resolved_trial,
            )
        stream_json_str = stream.model_dump_json()
        expected_stream_digest = hashlib.sha256(stream_json_str.encode()).hexdigest()
        with self._lock:
            if (
                receipt_key in self._recorded_receipt_keys
                or receipt_key in self._in_flight_receipt_keys
            ):
                return StreamRecordOutcome(
                    disposition="already_accepted",
                    accepted=False,
                    reason="already_recorded_or_in_flight",
                    receipt_key=receipt_key,
                    trial_id=resolved_trial,
                )
            self._in_flight_receipt_keys.add(receipt_key)
        owner_token = f"{self._instance_id}:{uuid.uuid4().hex}"
        fence_token: int | None = None
        try:
            if self._dedup_store is not None:
                fence_token = self._dedup_store.reserve_fenced(receipt_key, owner_token)
                if fence_token is None:
                    return StreamRecordOutcome(
                        disposition="already_accepted",
                        accepted=False,
                        reason="dedup_committed_or_active_lease",
                        receipt_key=receipt_key,
                        trial_id=resolved_trial,
                    )
                staged = self._dedup_store.stage_outbox(
                    receipt_key,
                    option_id=option.option_id,
                    tenant_id=str(bound_tenant or ""),
                    trial_id=resolved_trial,
                    stream_json=stream.model_dump_json(),
                    capabilities_json=json.dumps(list(verified_receipt.capabilities_used)),
                    domain="option_discovery",
                    owner_id=owner_token,
                    fence_token=fence_token,
                )
                if not staged:
                    self._dedup_store.release_reservation(
                        receipt_key, owner_token, fence_token=fence_token
                    )
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="lost_fence_before_staging",
                        receipt_key=receipt_key,
                        trial_id=resolved_trial,
                        fence_token=fence_token,
                    )

            def _check_fence() -> bool:
                if self._dedup_store is not None and fence_token is not None:
                    return self._dedup_store.is_active_owner(
                        receipt_key, owner_token, fence_token=fence_token
                    )
                with self._lock:
                    return receipt_key in self._in_flight_receipt_keys

            try:
                outcome = self._invoke_learner_record_stream(
                    learner,
                    stream,
                    tenant_id=bound_tenant,
                    capabilities_used=verified_receipt.capabilities_used,
                    domain="option_discovery",
                    receipt_key=receipt_key,
                    trial_id=resolved_trial,
                    fence_token=fence_token,
                    fence_checker=_check_fence,
                    expected_stream_digest=expected_stream_digest,
                )
            except BaseException:
                if self._dedup_store is not None:
                    self._dedup_store.release_reservation(
                        receipt_key, owner_token, fence_token=fence_token
                    )
                raise

            if outcome.disposition == "unknown":
                queried = self._query_learner_status(
                    learner,
                    receipt_key=receipt_key,
                    tenant_id=bound_tenant,
                    trial_id=resolved_trial,
                    fence_token=fence_token,
                    expected_stream_digest=expected_stream_digest,
                )
                if queried is not None and queried.accepted:
                    outcome = queried
                else:
                    if self._dedup_store is not None:
                        self._dedup_store.mark_rejected(
                            receipt_key,
                            owner_token,
                            fence_token=fence_token,
                            disposition="unknown",
                            reason=outcome.reason or "uncertain_learner_outcome",
                            keep_recoverable=True,
                        )
                    return outcome

            if not outcome.accepted or outcome.disposition not in ("accepted", "already_accepted"):
                if self._dedup_store is not None:
                    self._dedup_store.mark_rejected(
                        receipt_key,
                        owner_token,
                        fence_token=fence_token,
                        disposition=outcome.disposition,
                        reason=outcome.reason or "learner_not_accepted",
                        keep_recoverable=False,
                    )
                return outcome

            if self._dedup_store is not None and fence_token is not None:
                self._dedup_store.record_learner_outcome(
                    receipt_key,
                    owner_token,
                    fence_token,
                    disposition=outcome.disposition,
                    trace_id=outcome.trace_id or "",
                    reason=outcome.reason,
                )
                if not _check_fence():
                    raise RuntimeError(
                        f"Expired exclusive receipt reservation before commit for {receipt_key}"
                    )
                committed = self._dedup_store.commit(
                    receipt_key, owner_token, fence_token=fence_token
                )
                if not committed:
                    raise RuntimeError(
                        f"Lost exclusive receipt reservation before commit for {receipt_key}"
                    )
            with self._lock:
                self._recorded_receipt_keys.add(receipt_key)
            return outcome
        finally:
            with self._lock:
                self._in_flight_receipt_keys.discard(receipt_key)

    def recover_pending_outbox(
        self,
        learner: Any,
        *,
        tenant_id: str | None = None,
    ) -> list[StreamRecordOutcome]:
        """Replay staged/learner-accepted/uncertain outbox intents after crash recovery."""
        if self._dedup_store is None:
            return []
        effective_tenant = tenant_id if tenant_id is not None else self._tenant_id
        outcomes: list[StreamRecordOutcome] = []
        for entry in self._dedup_store.pending_outbox_entries():
            entry_tenant = entry["tenant_id"]
            if (
                effective_tenant is not None
                and entry_tenant is not None
                and entry_tenant != effective_tenant
            ):
                continue
            receipt_key = str(entry["receipt_key"])
            trial_id = str(entry["trial_id"] or "") or receipt_key.split(":", 1)[0]
            owner_token = f"{self._instance_id}:recover:{uuid.uuid4().hex}"
            fence_token = self._dedup_store.reserve_fenced(receipt_key, owner_token)
            if fence_token is None:
                continue
            stream_raw = str(entry["stream_json"])
            stream = InstructionStream.model_validate_json(stream_raw)
            expected_digest = hashlib.sha256(stream.model_dump_json().encode()).hexdigest()
            restaged = self._dedup_store.stage_outbox(
                receipt_key,
                option_id=str(entry["option_id"]),
                tenant_id=str(entry_tenant or ""),
                trial_id=trial_id,
                stream_json=stream_raw,
                capabilities_json=json.dumps(list(entry["capabilities_used"])),
                domain=str(entry["domain"] or "option_discovery"),
                owner_id=owner_token,
                fence_token=fence_token,
            )
            if not restaged:
                self._dedup_store.release_reservation(
                    receipt_key, owner_token, fence_token=fence_token
                )
                outcomes.append(
                    StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="lost_fence_before_recovery_restage",
                        receipt_key=receipt_key,
                        trial_id=trial_id,
                        fence_token=fence_token,
                    )
                )
                continue

            def _check_fence(
                rkey: str = receipt_key, ow: str = owner_token, ft: int = fence_token
            ) -> bool:
                assert self._dedup_store is not None
                return self._dedup_store.is_active_owner(rkey, ow, fence_token=ft)

            entry_status = str(entry.get("status", ""))
            outcome: StreamRecordOutcome | None = None
            if entry_status in ("uncertain", "learner_accepted"):
                queried = self._query_learner_status(
                    learner,
                    receipt_key=receipt_key,
                    tenant_id=entry_tenant,
                    trial_id=trial_id,
                    fence_token=fence_token,
                    expected_stream_digest=expected_digest,
                )
                if queried is not None and queried.accepted:
                    outcome = queried

            if outcome is None:
                try:
                    outcome = self._invoke_learner_record_stream(
                        learner,
                        stream,
                        tenant_id=entry_tenant,
                        capabilities_used=tuple(entry["capabilities_used"]),
                        domain=str(entry["domain"] or "option_discovery"),
                        receipt_key=receipt_key,
                        trial_id=trial_id,
                        fence_token=fence_token,
                        fence_checker=_check_fence,
                        expected_stream_digest=expected_digest,
                    )
                except BaseException:
                    self._dedup_store.release_reservation(
                        receipt_key, owner_token, fence_token=fence_token
                    )
                    raise

            if outcome.disposition == "unknown":
                self._dedup_store.mark_rejected(
                    receipt_key,
                    owner_token,
                    fence_token=fence_token,
                    disposition="unknown",
                    reason=outcome.reason or "uncertain_recovery_outcome",
                    keep_recoverable=True,
                )
                outcomes.append(outcome)
                continue

            if not outcome.accepted or outcome.disposition not in ("accepted", "already_accepted"):
                self._dedup_store.mark_rejected(
                    receipt_key,
                    owner_token,
                    fence_token=fence_token,
                    disposition=outcome.disposition,
                    reason=outcome.reason or "recovery_rejected",
                    keep_recoverable=False,
                )
                outcomes.append(outcome)
                continue

            self._dedup_store.record_learner_outcome(
                receipt_key,
                owner_token,
                fence_token,
                disposition=outcome.disposition,
                trace_id=outcome.trace_id or "",
                reason=outcome.reason,
            )
            if not _check_fence():
                self._dedup_store.release_reservation(
                    receipt_key, owner_token, fence_token=fence_token
                )
                outcomes.append(
                    StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="expired_fence_before_recovery_commit",
                        receipt_key=receipt_key,
                        trial_id=trial_id,
                        fence_token=fence_token,
                    )
                )
                continue
            committed = self._dedup_store.commit(receipt_key, owner_token, fence_token=fence_token)
            if committed:
                with self._lock:
                    self._recorded_receipt_keys.add(receipt_key)
                outcomes.append(outcome)
            else:
                outcomes.append(
                    StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="lost_fence_before_recovery_commit",
                        receipt_key=receipt_key,
                        trial_id=trial_id,
                        fence_token=fence_token,
                    )
                )
        return outcomes


OptionDiscoveryEngine = SymbolicOptionDiscovery

__all__ = ["DiscoveredOption", "OptionDiscoveryEngine", "SymbolicOptionDiscovery"]
