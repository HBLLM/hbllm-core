"""Bottom-Up Symbolic Option & Skill Consolidation into HCIR `SkillNode`s."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.receipt import ExecutionReceipt, ExecutionReceiptLookup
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
    if option.action_sequence and "motor.interact" not in receipt.capabilities_used:
        return False
    if expected_outcome is None:
        return False
    observed = receipt.outputs.get("observed_outcome", receipt.outputs.get("return_value"))
    if observed != expected_outcome:
        return False
    return True


class _SQLiteOptionReceiptDedup:
    """Two-phase durable SQLite dedup store preventing option replay and crash-induced drops."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS option_receipt_dedup (
                    receipt_key TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'committed',
                    owner_id TEXT NOT NULL DEFAULT ''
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

    def _connect(self) -> Any:
        return open_connection(self._db_path, profile="event_log", isolation_level=None)

    def reserve(self, receipt_key: str, owner_id: str) -> bool:
        """Reserve an uncommitted receipt slot or reclaim a stale prior-owner reservation."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT status, owner_id FROM option_receipt_dedup WHERE receipt_key = ?",
                    (receipt_key,),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO option_receipt_dedup (receipt_key, status, owner_id) "
                        "VALUES (?, 'reserved', ?)",
                        (receipt_key, owner_id),
                    )
                    conn.execute("COMMIT")
                    return True
                status, existing_owner = str(row[0]), str(row[1])
                if status == "committed" or existing_owner == owner_id:
                    conn.execute("COMMIT")
                    return False
                conn.execute(
                    "UPDATE option_receipt_dedup SET owner_id = ? "
                    "WHERE receipt_key = ? AND status = 'reserved'",
                    (owner_id, receipt_key),
                )
                conn.execute("COMMIT")
                return True
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def commit(self, receipt_key: str, owner_id: str) -> None:
        """Finalize a reserved receipt after durable learner assimilation succeeded."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE option_receipt_dedup SET status = 'committed' "
                    "WHERE receipt_key = ? AND owner_id = ?",
                    (receipt_key, owner_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release_reservation(self, receipt_key: str, owner_id: str) -> None:
        """Release an uncommitted reservation when learner consumption failed."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "DELETE FROM option_receipt_dedup "
                    "WHERE receipt_key = ? AND status = 'reserved' AND owner_id = ?",
                    (receipt_key, owner_id),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def claim(self, receipt_key: str) -> bool:
        """Atomically reserve and commit for legacy single-step callers."""
        owner = f"direct:{uuid.uuid4().hex}"
        if not self.reserve(receipt_key, owner):
            return False
        self.commit(receipt_key, owner)
        return True


class SymbolicOptionDiscovery:
    """Maintains recurring multi-step action motifs as executable `SkillNode`s."""

    def __init__(
        self,
        *,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        recorded_receipt_keys: set[str] | None = None,
        dedup_db_path: str | Path | None = None,
    ) -> None:
        self.discovered_options: dict[str, DiscoveredOption] = {}
        self._receipt_lookup: ExecutionReceiptLookup | None = receipt_lookup
        self._instance_id: str = uuid.uuid4().hex
        self._recorded_receipt_keys: set[str] = (
            recorded_receipt_keys if recorded_receipt_keys is not None else set()
        )
        self._dedup_store: _SQLiteOptionReceiptDedup | None = (
            _SQLiteOptionReceiptDedup(dedup_db_path) if dedup_db_path is not None else None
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
    ) -> None:
        """Emit a discovered option's ISA v2 stream into ``LibraryLearner``."""
        lookup: Any | None = receipt_lookup
        if lookup is None:
            lookup = (
                authoritative_receipts
                if authoritative_receipts is not None
                else self._receipt_lookup
            )
        skill_node = option.to_skill_node(
            verified_receipt=verified_receipt,
            receipt_lookup=lookup if isinstance(lookup, ExecutionReceiptLookup) else None,
            authoritative_receipts=lookup,
            expected_scope=expected_scope,
            expected_outcome=expected_outcome,
            tenant_id=tenant_id,
        )
        if skill_node.bytecode_stream is None:
            return
        stream = InstructionStream.model_validate(skill_node.bytecode_stream)
        is_verified = skill_node.lifecycle == NodeLifecycle.ACTIVE
        if not is_verified:
            learner.record_stream(
                stream,
                success=False,
                tenant_id=tenant_id,
                domain="option_discovery",
                epistemic_modality=EpistemicModality.HYPOTHETICAL,
                non_executable=True,
            )
            return
        assert verified_receipt is not None
        assert isinstance(lookup, ExecutionReceiptLookup)
        issued_rec = lookup.get_issued_record(verified_receipt.execution_id)
        bound_tenant = issued_rec[1] if issued_rec is not None else tenant_id
        receipt_key = (
            f"{verified_receipt.execution_id}:{verified_receipt.compute_certificate_hash()}"
        )
        if receipt_key in self._recorded_receipt_keys:
            return
        if self._dedup_store is not None:
            if not self._dedup_store.reserve(receipt_key, self._instance_id):
                return
        try:
            learner.record_stream(
                stream,
                success=True,
                tenant_id=bound_tenant,
                domain="option_discovery",
                capabilities_used=verified_receipt.capabilities_used,
                epistemic_modality=EpistemicModality.OBSERVED,
            )
        except BaseException:
            if self._dedup_store is not None:
                self._dedup_store.release_reservation(receipt_key, self._instance_id)
            raise
        if self._dedup_store is not None:
            self._dedup_store.commit(receipt_key, self._instance_id)
        self._recorded_receipt_keys.add(receipt_key)


OptionDiscoveryEngine = SymbolicOptionDiscovery

__all__ = ["DiscoveredOption", "OptionDiscoveryEngine", "SymbolicOptionDiscovery"]
