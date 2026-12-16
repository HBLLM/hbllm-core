"""
HCIR Execution Receipt — execution auditing and verification certificates.

Every cognitive instruction stream execution produces an ``ExecutionReceipt``
that serves as an immutable certificate of what was planned, executed,
verified, and committed.

Receipt Anatomy::

    ExecutionReceipt
    ├── execution_id            (unique run ID)
    ├── process_id / thread_id  (scheduler process binding)
    ├── instruction_stream_hash (SHA256 of bytecode)
    ├── input_snapshot_version  (graph version before run)
    ├── final_snapshot_version  (graph version after run)
    ├── transactions_committed  (list of committed TX IDs)
    ├── transactions_rejected   (list of rejected TX IDs + reasons)
    ├── capabilities_used       (list of capability implementations invoked)
    ├── resources_consumed      (tokens, elapsed_ms, api_calls)
    ├── verification_results    (outcomes of Scope/Schema/Resource/Policy stages)
    └── timestamp               (execution completion time)
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any

from hbllm.hcir.abi import ExecutionMetrics


def _canonicalize_receipt_value(val: Any) -> Any:
    """Validate and canonicalize receipt values without lossy ``default=str`` fallback."""
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float {val!r} is forbidden in canonical receipt digest")
        return val
    if isinstance(val, Enum):
        return _canonicalize_receipt_value(val.value)
    if isinstance(val, (list, tuple)):
        return [_canonicalize_receipt_value(v) for v in val]
    if isinstance(val, dict):
        out: dict[str, Any] = {}
        for k, v in sorted(val.items(), key=lambda kv: str(kv[0])):
            if not isinstance(k, str):
                raise TypeError(
                    f"Non-string dict key {k!r} is forbidden in canonical receipt payload"
                )
            out[k] = _canonicalize_receipt_value(v)
        return out
    if hasattr(val, "model_dump"):
        return _canonicalize_receipt_value(val.model_dump())
    raise TypeError(f"Unsupported type {type(val).__name__} in canonical receipt payload")


@dataclass
class VerificationStageSummary:
    """Summary of a verification stage outcome within a receipt."""

    stage_name: str
    passed: bool
    annotations: list[str] = field(default_factory=list)


@dataclass
class ExecutionReceipt:
    """Certificate of cognitive execution with canonical full-coverage SHA-256 digest."""

    execution_id: str = field(default_factory=lambda: f"rcpt_{uuid.uuid4().hex[:12]}")
    process_id: str = ""
    thread_id: str = ""
    author: str = ""
    instruction_stream_hash: str = ""
    instruction_stream_full_hash: str = ""
    semantic_stream_hash: str = ""
    input_snapshot_version: int = 0
    final_snapshot_version: int = 0
    input_state_hash: str = ""
    final_state_hash: str = ""
    transactions_committed: list[str] = field(default_factory=list)
    committed_tx_digests: list[str] = field(default_factory=list)
    transactions_rejected: list[dict[str, str]] = field(default_factory=list)
    compensated_transactions: list[str] = field(default_factory=list)
    compensation_records: list[dict[str, str]] = field(default_factory=list)
    compensation_digests: list[str] = field(default_factory=list)
    failed_compensations: list[dict[str, str]] = field(default_factory=list)
    capabilities_used: list[str] = field(default_factory=list)
    capabilities_attempted: list[str] = field(default_factory=list)
    capabilities_failed: list[str] = field(default_factory=list)
    capability_calls: list[dict[str, Any]] = field(default_factory=list)
    metrics: ExecutionMetrics = field(default_factory=ExecutionMetrics)
    verification_results: list[VerificationStageSummary] = field(default_factory=list)
    outputs: dict[str, Any] = field(default_factory=dict)
    atomic: bool = True
    success: bool = True
    error: str | None = None
    timestamp: float = field(default_factory=time.time)
    receipt_version: str = "4"
    _sealed_hash: str | None = field(default=None, init=False, repr=False, compare=False)

    def _canonical_v2_payload_dict(self) -> dict[str, Any]:
        return {
            "receipt_version": "2",
            "execution_id": self.execution_id,
            "process_id": self.process_id,
            "thread_id": self.thread_id,
            "author": self.author,
            "stream_hash": self.instruction_stream_hash,
            "input_ver": self.input_snapshot_version,
            "final_ver": self.final_snapshot_version,
            "tx_committed": list(self.transactions_committed),
            "tx_rejected": _canonicalize_receipt_value(self.transactions_rejected),
            "capabilities_used": list(self.capabilities_used),
            "capabilities_attempted": list(self.capabilities_attempted),
            "capabilities_failed": list(self.capabilities_failed),
            "metrics": {
                "elapsed_ms": self.metrics.elapsed_ms,
                "tokens_consumed": self.metrics.tokens_consumed,
                "api_calls": self.metrics.api_calls,
                "memory_bytes": self.metrics.memory_bytes,
            },
            "verification_results": [
                {
                    "stage": v.stage_name,
                    "passed": bool(v.passed),
                    "annotations": list(v.annotations),
                }
                for v in self.verification_results
            ],
            "outputs": _canonicalize_receipt_value(self.outputs),
            "success": bool(self.success),
            "error": self.error,
            "timestamp": _canonicalize_receipt_value(self.timestamp),
        }

    def _canonical_v3_payload_dict(self) -> dict[str, Any]:
        base = self._canonical_v2_payload_dict()
        base.update(
            {
                "receipt_version": "3",
                "stream_full_hash": self.instruction_stream_full_hash,
                "semantic_stream_hash": self.semantic_stream_hash,
                "input_state_hash": self.input_state_hash,
                "final_state_hash": self.final_state_hash,
                "compensated_txs": list(self.compensated_transactions),
                "compensation_records": _canonicalize_receipt_value(self.compensation_records),
                "failed_compensations": _canonicalize_receipt_value(self.failed_compensations),
                "capability_calls": _canonicalize_receipt_value(self.capability_calls),
            }
        )
        return base

    def _canonical_v4_payload_dict(self) -> dict[str, Any]:
        base = self._canonical_v3_payload_dict()
        base.update(
            {
                "receipt_version": "4",
                "atomic": bool(self.atomic),
                "committed_tx_digests": list(self.committed_tx_digests),
                "compensation_digests": list(self.compensation_digests),
            }
        )
        return base

    def _canonical_payload_dict(self) -> dict[str, Any]:
        if self.receipt_version == "2":
            return self._canonical_v2_payload_dict()
        if self.receipt_version == "3":
            return self._canonical_v3_payload_dict()
        if self.receipt_version == "4":
            return self._canonical_v4_payload_dict()
        raise ValueError(f"Unsupported receipt_version {self.receipt_version!r}")

    def compute_certificate_hash(self) -> str:
        """Compute canonical digest of the receipt under its declared ``receipt_version``."""
        if self.receipt_version == "1":
            return self.compute_legacy_v1_hash()
        payload = json.dumps(
            self._canonical_payload_dict(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def compute_legacy_v1_hash(self) -> str:
        """Legacy v1 16-hex digest helper retained solely for v1 migration verification."""
        payload = json.dumps(
            {
                "execution_id": self.execution_id,
                "author": self.author,
                "stream_hash": self.instruction_stream_hash,
                "input_ver": self.input_snapshot_version,
                "final_ver": self.final_snapshot_version,
                "tx_committed": sorted(self.transactions_committed),
                "capabilities": sorted(self.capabilities_used),
                "success": self.success,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def seal(self) -> str:
        """Freeze the expected canonical digest on the receipt."""
        digest = self.compute_certificate_hash()
        self._sealed_hash = digest
        return digest

    def verify_certificate_hash(self, expected_hash: str | None = None) -> bool:
        """Verify receipt contents match *expected_hash* (or sealed hash)."""
        target = expected_hash if expected_hash is not None else self._sealed_hash
        if not target:
            return False
        if self.receipt_version == "1":
            return len(target) == 16 and self.compute_legacy_v1_hash() == target
        if self.receipt_version in ("2", "3", "4"):
            return len(target) == 64 and self.compute_certificate_hash() == target
        return False

    def to_dict(self) -> dict[str, Any]:
        """Serialize receipt to an independent deep-copied dictionary."""
        return {
            "receipt_version": self.receipt_version,
            "execution_id": self.execution_id,
            "process_id": self.process_id,
            "thread_id": self.thread_id,
            "author": self.author,
            "instruction_stream_hash": self.instruction_stream_hash,
            "instruction_stream_full_hash": self.instruction_stream_full_hash,
            "semantic_stream_hash": self.semantic_stream_hash,
            "input_snapshot_version": self.input_snapshot_version,
            "final_snapshot_version": self.final_snapshot_version,
            "input_state_hash": self.input_state_hash,
            "final_state_hash": self.final_state_hash,
            "transactions_committed": list(self.transactions_committed),
            "committed_tx_digests": list(self.committed_tx_digests),
            "transactions_rejected": copy.deepcopy(self.transactions_rejected),
            "compensated_transactions": list(self.compensated_transactions),
            "compensation_records": copy.deepcopy(self.compensation_records),
            "compensation_digests": list(self.compensation_digests),
            "failed_compensations": copy.deepcopy(self.failed_compensations),
            "capabilities_used": list(self.capabilities_used),
            "capabilities_attempted": list(self.capabilities_attempted),
            "capabilities_failed": list(self.capabilities_failed),
            "capability_calls": copy.deepcopy(self.capability_calls),
            "metrics": {
                "elapsed_ms": self.metrics.elapsed_ms,
                "tokens_consumed": self.metrics.tokens_consumed,
                "api_calls": self.metrics.api_calls,
                "memory_bytes": self.metrics.memory_bytes,
            },
            "verification_results": [
                {
                    "stage": v.stage_name,
                    "passed": v.passed,
                    "annotations": list(v.annotations),
                }
                for v in self.verification_results
            ],
            "outputs": copy.deepcopy(self.outputs),
            "atomic": bool(self.atomic),
            "success": self.success,
            "error": self.error,
            "timestamp": self.timestamp,
            "certificate_hash": self.compute_certificate_hash(),
        }


def canonical_transaction_digest(tx: Any) -> str:
    """Compute a deterministic content digest for a committed/compensation transaction."""
    ops_payload: list[dict[str, Any]] = []
    for op in getattr(tx, "operations", ()) or ():
        raw_op = getattr(op, "op", "")
        ops_payload.append(
            {
                "op": str(getattr(raw_op, "value", raw_op)),
                "node_id": getattr(op, "node_id", None),
                "edge_id": getattr(op, "edge_id", None),
                "node_data": _canonicalize_receipt_value(getattr(op, "node_data", None)),
                "edge_data": _canonicalize_receipt_value(getattr(op, "edge_data", None)),
                "changes": _canonicalize_receipt_value(getattr(op, "changes", None)),
            }
        )
    payload = {
        "author": str(getattr(tx, "author", "")),
        "tenant_id": str(getattr(tx, "tenant_id", "")),
        "operations": ops_payload,
    }
    raw = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def collect_tx_digests(
    tx_mgr: Any,
    committed_tx_ids: Sequence[str],
    compensation_records: Sequence[Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    """Return canonical digests for committed transactions and compensations in order."""
    by_id: dict[str, Any] = {
        str(getattr(tx, "id", "")): tx for tx in (getattr(tx_mgr, "committed_log", ()) or ())
    }
    committed_digests = [
        canonical_transaction_digest(by_id[tx_id]) if tx_id in by_id else f"missing:{tx_id}"
        for tx_id in committed_tx_ids
    ]
    comp_digests: list[str] = []
    for rec in compensation_records:
        comp_id = str(rec.get("compensation_tx_id", ""))
        comp_digests.append(
            canonical_transaction_digest(by_id[comp_id])
            if comp_id in by_id
            else f"missing:{comp_id}"
        )
    return committed_digests, comp_digests


def summarize_verification_results(
    tx_mgr: Any,
    committed_tx_ids: Sequence[str],
    rejected_txs: Sequence[Mapping[str, Any]],
) -> list[VerificationStageSummary]:
    """Build deterministic verification-stage provenance for an execution or replay."""
    stages = list(getattr(tx_mgr, "verification_stages", ()) or ())
    stage_names = [type(stage).__name__ for stage in stages]
    by_id: dict[str, Any] = {}
    for log_attr in ("committed_log", "rejected_log"):
        for tx in getattr(tx_mgr, log_attr, ()) or ():
            tx_id = str(getattr(tx, "id", ""))
            if tx_id:
                by_id[tx_id] = tx

    touched_ids: list[str] = [str(tid) for tid in committed_tx_ids if tid]
    for rej in rejected_txs:
        rid = str(rej.get("id") or "")
        if rid and rid not in touched_ids:
            touched_ids.append(rid)

    failed_by_stage: dict[str, list[str]] = {name: [] for name in stage_names}
    for tid in touched_ids:
        tx = by_id.get(tid)
        if tx is None:
            continue
        is_rejected = (
            str(getattr(getattr(tx, "status", None), "value", getattr(tx, "status", "")))
            == "rejected"
        )
        for ann in getattr(tx, "annotations", ()) or ():
            author = str(getattr(ann, "author", ""))
            sev = str(getattr(ann, "severity", ""))
            msg = str(getattr(ann, "assertion", ""))
            if author in failed_by_stage and (is_rejected or sev in ("error", "critical")):
                failed_by_stage[author].append(msg)

    summaries: list[VerificationStageSummary] = []
    for name in stage_names:
        msgs = failed_by_stage.get(name, [])
        summaries.append(
            VerificationStageSummary(
                stage_name=name,
                passed=not msgs,
                annotations=list(msgs),
            )
        )
    return summaries


class ReceiptStore:
    """Store for ExecutionReceipt certificates isolating stored copies via sealing."""

    def __init__(self) -> None:
        self._receipts: dict[str, ExecutionReceipt] = {}

    def store(self, receipt: ExecutionReceipt) -> None:
        """Seal and store an independent snapshot of *receipt*."""
        snapshot = copy.deepcopy(receipt)
        digest = snapshot.seal()
        existing = self._receipts.get(snapshot.execution_id)
        if existing is not None and existing.compute_certificate_hash() != digest:
            raise ValueError(
                f"Receipt ID collision for '{snapshot.execution_id}' with differing digest"
            )
        self._receipts[snapshot.execution_id] = snapshot

    def get(self, execution_id: str) -> ExecutionReceipt | None:
        """Retrieve an independent copy of a stored receipt by ID."""
        stored = self._receipts.get(execution_id)
        return copy.deepcopy(stored) if stored is not None else None

    def list_by_author(self, author: str) -> list[ExecutionReceipt]:
        """List independent copies of receipts generated by *author*."""
        return [copy.deepcopy(r) for r in self._receipts.values() if r.author == author]

    def list_by_process(self, process_id: str) -> list[ExecutionReceipt]:
        """List independent copies of receipts bound to *process_id*."""
        return [copy.deepcopy(r) for r in self._receipts.values() if r.process_id == process_id]

    @property
    def count(self) -> int:
        return len(self._receipts)


_LEDGER_LOOKUP_TOKEN = object()


class ExecutionReceiptLookup:
    """Kernel-minted read-only authority lookup over interpreter-issued receipts."""

    __slots__ = ("_ledger",)

    def __init__(self, ledger: ExecutionReceiptLedger, *, _token: object | None = None) -> None:
        if _token is not _LEDGER_LOOKUP_TOKEN:
            raise TypeError(
                "ExecutionReceiptLookup cannot be forged directly; obtain via KernelServices.receipt_lookup"
            )
        self._ledger = ledger

    def verify_issued(self, receipt: ExecutionReceipt) -> bool:
        """Return True iff *receipt* was issued by the kernel ledger and its seal matches."""
        if not isinstance(receipt, ExecutionReceipt) or not receipt.execution_id.strip():
            return False
        record = self._ledger._records.get(receipt.execution_id)
        if record is None:
            return False
        return receipt.verify_certificate_hash(record[0])

    def get_issued_record(self, execution_id: str) -> tuple[str, str, str] | None:
        """Return immutable ``(digest, tenant_id, scope_key)`` tuple if issued."""
        return self._ledger._records.get(execution_id)

    def get_digest(self, execution_id: str) -> str | None:
        """Return sealed certificate digest if *execution_id* was issued."""
        record = self._ledger._records.get(execution_id)
        return record[0] if record is not None else None

    def __contains__(self, execution_id: object) -> bool:
        return isinstance(execution_id, str) and execution_id in self._ledger._records

    def __len__(self) -> int:
        return len(self._ledger._records)


class ExecutionReceiptLedger:
    """Authoritative append-only kernel ledger of interpreter-issued ExecutionReceipts."""

    def __init__(self) -> None:
        self._records: dict[str, tuple[str, str, str]] = {}
        self._digests: dict[str, str] = {}

    def record_issued(
        self,
        receipt: ExecutionReceipt,
        *,
        digest: str,
        tenant_id: str,
        scope_key: str,
    ) -> None:
        """Record an interpreter-sealed receipt with immutable tenant and scope metadata."""
        exec_id = receipt.execution_id.strip() if isinstance(receipt.execution_id, str) else ""
        cleaned_digest = digest.strip() if isinstance(digest, str) else ""
        cleaned_tenant = tenant_id.strip() if isinstance(tenant_id, str) else ""
        cleaned_scope = scope_key.strip() if isinstance(scope_key, str) else ""
        if not exec_id or not cleaned_digest or not cleaned_tenant or not cleaned_scope:
            raise ValueError(
                "ExecutionReceiptLedger.record_issued requires non-empty execution_id, digest, tenant_id, and scope_key"
            )
        if not receipt.verify_certificate_hash(cleaned_digest):
            raise ValueError(
                "ExecutionReceipt failed canonical digest verification at ledger admission"
            )
        entry = (cleaned_digest, cleaned_tenant, cleaned_scope)
        existing = self._records.get(exec_id)
        if existing is not None:
            if existing == entry:
                return
            raise ValueError(f"Conflicting receipt ledger entry for execution_id {exec_id!r}")
        self._records[exec_id] = entry
        self._digests[exec_id] = cleaned_digest

    def as_read_only(self) -> ExecutionReceiptLookup:
        """Mint a non-forgeable read-only lookup capability over this ledger."""
        return ExecutionReceiptLookup(self, _token=_LEDGER_LOOKUP_TOKEN)

    @property
    def digests_view(self) -> Mapping[str, str]:
        """Read-only digest mapping view for backward-compatible inspection."""
        return MappingProxyType(self._digests)


__all__ = [
    "ExecutionReceipt",
    "ExecutionReceiptLedger",
    "ExecutionReceiptLookup",
    "ReceiptStore",
    "VerificationStageSummary",
]
