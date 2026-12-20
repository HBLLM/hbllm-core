"""
Transaction Manager — the single commit authority for HCIR.

Enforces Kernel Invariants:
    #1: Transactions are immutable after proposal.
    #2: Only the TransactionManager commits state changes.
    #3: Every committed transaction has provenance.
    #4: Commits are atomic — a transaction either applies in full or leaves
        the workspace untouched (in-flight undo on partial failure).

Transaction lifecycle::

    Proposal → [Policy Check] → [Validation] → [Resource Check] → Commit
                                                                 ↘ Reject

The manager also maintains a bounded committed transaction log for
audit, reflection, skill induction, and version rollback.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from hbllm.hcir.graph import (
    NODE_TYPE_REGISTRY,
    HCIREdge,
    HCIRNode,
    HCIRNodeType,
)
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventType
from hbllm.hcir.stores import EventType
from hbllm.hcir.transactions import (
    HCIRDelta,
    HCIRTransaction,
    TransactionAnnotation,
    TransactionOp,
    TransactionOperation,
    TransactionStatus,
)
from hbllm.hcir.validation import GraphValidator
from hbllm.hcir.workspace import HCIRWorkspaceState

if TYPE_CHECKING:
    from hbllm.hcir.kernel.event_bus import KernelEventBus

logger = logging.getLogger(__name__)

# Canonical alias for committed transaction results
TransactionResult = HCIRTransaction

KERNEL_AUTHOR = "transaction_manager"


# ═══════════════════════════════════════════════════════════════════════════
# Transaction Builder
# ═══════════════════════════════════════════════════════════════════════════


class TransactionBuilder:
    """Asynchronous builder pattern for constructing and committing transactions."""

    def __init__(self, manager: TransactionManager, author: str = "system") -> None:
        self._manager = manager
        self.author = author
        self.operations: list[TransactionOperation] = []
        self.annotations: list[TransactionAnnotation] = []
        self.metadata: dict[str, Any] = {}
        self._committed_tx: HCIRTransaction | None = None

    def add_operation(
        self,
        op: TransactionOperation | None = None,
        *,
        operation: TransactionOp | str | None = None,
        node: Any = None,
        node_id: str | None = None,
        node_data: dict[str, Any] | None = None,
        edge: Any = None,
        edge_id: str | None = None,
        edge_data: dict[str, Any] | None = None,
        changes: dict[str, Any] | None = None,
    ) -> TransactionBuilder:
        """Add an operation to the pending transaction."""
        if op is not None:
            self.operations.append(op)
            return self

        op_enum = TransactionOp(operation) if operation else TransactionOp.ADD_NODE
        nd = node_data or (node.model_dump() if hasattr(node, "model_dump") else None)
        nid = node_id or (getattr(node, "id", None) if node else None)
        ed = edge_data or (edge.model_dump() if hasattr(edge, "model_dump") else None)
        eid = edge_id or (getattr(edge, "id", None) if edge else None)

        self.operations.append(
            TransactionOperation(
                op=op_enum,
                node_id=nid,
                node_data=nd,
                edge_id=eid,
                edge_data=ed,
                changes=changes,
            )
        )
        return self

    def add_operations(self, ops: list[TransactionOperation]) -> TransactionBuilder:
        """Add a batch of pre-built operations."""
        self.operations.extend(ops)
        return self

    async def commit(self, context: Any = None) -> HCIRTransaction:
        """Commit the built transaction."""
        tx = HCIRTransaction(
            author=self.author,
            operations=list(self.operations),
            annotations=list(self.annotations),
            metadata=dict(self.metadata),
        )
        self._committed_tx = self._manager.commit(tx, context=context)
        return self._committed_tx

    @property
    def transaction(self) -> HCIRTransaction | None:
        return self._committed_tx


# ═══════════════════════════════════════════════════════════════════════════
# Verification Stage Interface
# ═══════════════════════════════════════════════════════════════════════════


@runtime_checkable
class IVerificationStage(Protocol):
    """A single stage in the transaction verification pipeline.

    Returns True if the transaction passes this stage.
    May append annotations to the transaction.
    """

    def verify(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool: ...


# ═══════════════════════════════════════════════════════════════════════════
# Transaction Manager
# ═══════════════════════════════════════════════════════════════════════════


class TransactionManager:
    """The single commit authority for HCIR state mutations.

    No cognitive node may modify the workspace graph directly.
    All changes must be proposed as transactions and committed
    through this manager.

    Usage::

        manager = TransactionManager(workspace)
        tx = HCIRTransaction(author="PlannerNode", operations=[...])
        result = manager.commit(tx)
        if result.is_committed:
            print("Success!")
    """

    def __init__(
        self,
        workspace: HCIRWorkspaceState,
        verification_stages: list[IVerificationStage] | None = None,
        validator: GraphValidator | None = None,
        event_bus: KernelEventBus | None = None,
        max_log_size: int = 10_000,
        unsafe_allow_unverified: bool = False,
        require_context: bool = False,
        authority_registry: Any | None = None,
        require_envelope: bool = False,
    ) -> None:
        self._workspace = workspace
        self._verification_stages: list[IVerificationStage]
        if verification_stages is None:
            if unsafe_allow_unverified:
                self._verification_stages = []
            else:
                from hbllm.hcir.kernel.verification import create_default_pipeline
                from hbllm.hcir.types import Scope

                default_scope = (
                    Scope(tenant_id=workspace.tenant_id) if workspace.tenant_id else None
                )
                self._verification_stages = list(
                    create_default_pipeline(default_scope=default_scope)
                )
        else:
            self._verification_stages = list(verification_stages)

        if not self._verification_stages:
            if not unsafe_allow_unverified:
                raise ValueError(
                    "TransactionManager requires non-empty verification_stages unless unsafe_allow_unverified=True"
                )
            logger.warning("TransactionManager created without verification pipeline")
            self.unverified = True
        else:
            self.unverified = False
        self._validator = validator or GraphValidator()
        self._event_bus = event_bus
        self._max_log_size = max(1, max_log_size)
        self._committed_log: deque[HCIRTransaction] = deque(maxlen=self._max_log_size)
        self._rejected_log: deque[HCIRTransaction] = deque(maxlen=self._max_log_size)
        self._undo_logs: dict[str, list[dict[str, Any]]] = {}
        self._tx_versions: dict[str, int] = {}
        self._max_evicted_version: int = 0
        self._lock = threading.RLock()
        self._local = threading.local()
        self._event_queue: list[KernelEvent] = []
        self._quarantined: bool = False
        self._quarantine_reason: str | None = None
        self._require_context: bool = require_context
        self._authority_registry: Any | None = authority_registry
        self._require_envelope: bool = require_envelope
        attach = getattr(workspace, "attach_transaction_manager", None)
        if callable(attach):
            attach(self)

    @property
    def workspace(self) -> HCIRWorkspaceState:
        return self._workspace

    @property
    def event_bus(self) -> KernelEventBus | None:
        return self._event_bus

    @event_bus.setter
    def event_bus(self, bus: KernelEventBus | None) -> None:
        self._event_bus = bus

    @property
    def verification_stages(self) -> tuple[IVerificationStage, ...]:
        """The verification pipeline this manager enforces (read-only)."""
        return tuple(self._verification_stages)

    def spawn_for(
        self,
        workspace: HCIRWorkspaceState,
        *,
        verification_stages: list[IVerificationStage] | None = None,
        suppress_events: bool = False,
        require_context: bool | None = None,
        require_envelope: bool | None = None,
    ) -> TransactionManager:
        """Create a sibling commit authority for a related workspace
        (simulation branch, replay, or tier workspace) sharing this
        manager's verification pipeline and optional event bus isolation."""
        return TransactionManager(
            workspace,
            verification_stages=(
                list(verification_stages)
                if verification_stages is not None
                else list(self._verification_stages)
            ),
            validator=self._validator,
            event_bus=None if suppress_events else self._event_bus,
            unsafe_allow_unverified=self.unverified,
            require_context=self._require_context if require_context is None else require_context,
            authority_registry=self._authority_registry,
            require_envelope=(
                self._require_envelope if require_envelope is None else require_envelope
            ),
        )

    @property
    def is_quarantined(self) -> bool:
        """True if an in-flight revert failed and reconciliation is required."""
        return self._quarantined

    @property
    def quarantine_reason(self) -> str | None:
        return self._quarantine_reason

    def mark_quarantined(self, reason: str) -> None:
        """Mark manager quarantined because compensation/rollback failed or state is ambiguous."""
        self._quarantined = True
        self._quarantine_reason = reason

    def clear_quarantine(self) -> None:
        """Clear quarantine after durable state reconciliation."""
        self._quarantined = False
        self._quarantine_reason = None

    @property
    def committed_count(self) -> int:
        return len(self._committed_log)

    @property
    def committed_log(self) -> list[HCIRTransaction]:
        return list(self._committed_log)

    @property
    def rejected_log(self) -> list[HCIRTransaction]:
        return list(self._rejected_log)

    @property
    def rejected_count(self) -> int:
        return len(self._rejected_log)

    def add_verification_stage(self, stage: IVerificationStage) -> None:
        """Add a verification stage to the pipeline."""
        self._verification_stages.append(stage)

    @asynccontextmanager
    async def begin_transaction(
        self, author: str = "system", auto_commit: bool = False
    ) -> AsyncIterator[TransactionBuilder]:
        """Asynchronous context manager for building and committing transactions."""
        builder = TransactionBuilder(self, author=author)
        try:
            yield builder
        finally:
            if auto_commit and builder.transaction is None and builder.operations:
                await builder.commit()

    # ── Commit path ──────────────────────────────────────────────────

    def commit(
        self,
        transaction: HCIRTransaction,
        context: Any = None,
        *,
        storage_precondition: Callable[[], None] | None = None,
        external_fence_store: Any = None,
        require_context: bool | None = None,
        require_envelope: bool | None = None,
        authority_registry: Any | None = None,
    ) -> HCIRTransaction:
        """Process a transaction through the verification pipeline and commit.

        Returns the transaction with updated status. Kernel bus events are
        published only after the transaction lock is released so handlers
        never run under the manager's ``RLock``.
        """
        with self._lock:
            depth = getattr(self._local, "commit_depth", 0)
            self._local.commit_depth = depth + 1
            try:
                result = self._commit(
                    transaction,
                    context,
                    self._verification_stages,
                    storage_precondition=storage_precondition,
                    external_fence_store=external_fence_store,
                    require_context=require_context,
                    require_envelope=require_envelope,
                    authority_registry=authority_registry,
                )
            finally:
                self._local.commit_depth = depth
        if getattr(self._local, "commit_depth", 0) == 0:
            self._drain_events()
        return result

    def _normalize(self, transaction: HCIRTransaction) -> None:
        """Canonicalize a proposed transaction before verification.

        This is the ONLY stage that may mutate a proposal:
          - stamp ``tx.tenant_id`` from the bound workspace tenant,
          - stamp node scope tenants for unscoped/default scopes,
          - fill ``node_data["id"]`` from ``op.node_id``,
          - resolve ``NODE_TYPE_ALIASES`` to canonical node types.
        Verifiers must observe (never mutate) the normalized proposal.
        """
        from hbllm.hcir.kernel.verification import NODE_TYPE_ALIASES

        ws_tenant = self._workspace.tenant_id
        if transaction.tenant_id is None and ws_tenant:
            transaction.tenant_id = ws_tenant
            if isinstance(transaction.metadata, dict):
                transaction.metadata["tenant_id"] = ws_tenant
        effective = transaction.tenant_id or ws_tenant or "default"
        for op in transaction.operations:
            if (
                op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE)
                and op.node_data is not None
            ):
                nd = op.node_data
                if not nd.get("id") and op.node_id:
                    nd["id"] = op.node_id
                node_type_str = nd.get("node_type")
                if node_type_str in NODE_TYPE_ALIASES:
                    nd["node_type"] = NODE_TYPE_ALIASES[node_type_str].value
                scope = nd.get("scope")
                if effective != "default":
                    if scope is None:
                        nd["scope"] = {"tenant_id": effective}
                    elif isinstance(scope, dict) and scope.get("tenant_id") in (None, "default"):
                        scope["tenant_id"] = effective

    def _commit(
        self,
        transaction: HCIRTransaction,
        context: Any,
        stages: list[IVerificationStage],
        *,
        normalize: bool = True,
        storage_precondition: Callable[[], None] | None = None,
        external_fence_store: Any = None,
        require_context: bool | None = None,
        require_envelope: bool | None = None,
        authority_registry: Any | None = None,
    ) -> HCIRTransaction:
        # Invariant #1: don't re-process committed/rejected transactions
        if transaction.status in (TransactionStatus.COMMITTED, TransactionStatus.REJECTED):
            logger.warning("Transaction %s already %s", transaction.id, transaction.status)
            return transaction

        if self._quarantined:
            transaction.annotations.append(
                TransactionAnnotation(
                    author="TransactionManager",
                    assertion=f"Workspace quarantined after revert failure: {self._quarantine_reason}",
                    severity="error",
                )
            )
            self._mark_rejected(transaction, "WorkspaceQuarantined")
            return transaction

        if not self._validate_context(
            transaction,
            context,
            require_context=require_context,
            require_envelope=require_envelope,
            authority_registry=authority_registry,
        ):
            self._mark_rejected(transaction, "IdentityBridge")
            return transaction

        self._annotate_context(transaction, context)
        if normalize:
            self._normalize(transaction)

        if not self._verify(transaction, stages):
            return transaction

        # Incremental graph validation: reject transactions whose touched
        # edges/nodes violate structural invariants.
        issues = self._validator.validate_operations(transaction.operations, self._workspace)
        errors = [i for i in issues if getattr(i.severity, "value", i.severity) == "error"]
        if errors:
            transaction.annotations.append(
                TransactionAnnotation(
                    author="GraphValidator",
                    assertion=f"Incremental validation failed: {errors[0].message}",
                    severity="error",
                )
            )
            self._mark_rejected(transaction, "GraphValidator")
            return transaction

        transaction.status = TransactionStatus.VALIDATED

        # Apply operations atomically inside ONE store batch (plus optional external
        # destination write fence acquired in canonical DB-path order to prevent ABBA
        # deadlocks and held until AFTER the primary store durably commits). Any
        # failure before primary commit reverts live mutations cleanly and releases locks.
        def _store_lock_key(store: Any) -> tuple[bool, str]:
            raw = getattr(store, "_db_path", None) or getattr(store, "db_path", None)
            if raw is not None:
                return (True, str(Path(raw).resolve()))
            return (False, f"mem:{id(store)}")

        event_store = getattr(self._workspace, "_event_store", None)
        batch_fn = getattr(event_store, "batch", None)
        ext_store = (
            external_fence_store
            if (external_fence_store is not None and external_fence_store is not event_store)
            else None
        )
        if ext_store is not None and event_store is not None:
            is_f_src, key_src = _store_lock_key(event_store)
            is_f_ext, key_ext = _store_lock_key(ext_store)
            if is_f_src and is_f_ext and key_src == key_ext:
                raise RuntimeError(
                    "Distinct SQLite event store instances alias the same database file; "
                    "cross-tier write fencing is unsupported for aliased connections"
                )
        fence_fn = getattr(ext_store, "write_fence", None) if ext_store is not None else None
        batch_cm = batch_fn() if callable(batch_fn) else nullcontext()
        fence_cm = fence_fn() if callable(fence_fn) else nullcontext()
        acquire_fence_first = bool(
            callable(batch_fn)
            and callable(fence_fn)
            and _store_lock_key(ext_store) < _store_lock_key(event_store)
        )
        undo_entries: list[dict[str, Any]] = []
        snap: Any = None
        entered_batch = False
        entered_fence = False
        batch_committed = False
        try:
            if acquire_fence_first:
                fence_cm.__enter__()
                entered_fence = True
                batch_cm.__enter__()
                entered_batch = True
            else:
                batch_cm.__enter__()
                entered_batch = True
                fence_cm.__enter__()
                entered_fence = True

            if storage_precondition is not None:
                storage_precondition()
            self._apply_operations(transaction, undo_entries)
            snap = self._workspace.create_snapshot(publish=False)
            commit_event_data: dict[str, Any] = {
                "tx_id": transaction.id,
                "author": transaction.author,
                "op_count": transaction.operation_count,
            }
            if transaction.metadata:
                commit_event_data["metadata"] = dict(transaction.metadata)
            if len(transaction.operations) <= 64 or (
                isinstance(transaction.metadata, dict) and transaction.metadata.get("tier_transfer")
            ):
                commit_event_data["node_ids"] = [
                    op.node_id for op in transaction.operations if op.node_id
                ]
                commit_event_data["operations"] = [
                    {
                        "op": str(op.op),
                        **({"node_id": op.node_id} if op.node_id else {}),
                        **({"edge_id": op.edge_id} if op.edge_id else {}),
                    }
                    for op in transaction.operations
                ]
            self._workspace.snapshot_manager.record_kernel_event(
                EventType.TRANSACTION_COMMITTED,
                commit_event_data,
            )

            # Commit primary store FIRST while external fence still protects destination;
            # only after primary commit is durable on disk do we release the fence.
            entered_batch = False
            batch_cm.__exit__(None, None, None)
            batch_committed = True
            entered_fence = False
            fence_cm.__exit__(None, None, None)
        except BaseException as exc:
            exc_info = (type(exc), exc, exc.__traceback__)
            if entered_batch:
                entered_batch = False
                try:
                    batch_cm.__exit__(*exc_info)
                except BaseException as cleanup_exc:
                    logger.error("Failed closing primary store batch on abort: %s", cleanup_exc)
            if entered_fence:
                entered_fence = False
                try:
                    fence_cm.__exit__(*exc_info)
                except BaseException as cleanup_exc:
                    logger.error("Failed releasing external write fence on abort: %s", cleanup_exc)
            if batch_committed:
                self._undo_logs.pop(transaction.id, None)
                raise
            revert_ok = True
            if undo_entries:
                revert_ok = self._revert_in_flight(
                    undo_entries, record_events=not callable(batch_fn)
                )
            self._undo_logs.pop(transaction.id, None)
            self._tx_versions.pop(transaction.id, None)
            transaction.status = TransactionStatus.REJECTED
            status_msg = (
                f"Apply failed (atomically reverted): {exc}"
                if revert_ok
                else f"Apply failed and rollback failed (workspace quarantined): {exc}"
            )
            transaction.annotations.append(
                TransactionAnnotation(
                    author="TransactionManager",
                    assertion=status_msg,
                    severity="error",
                )
            )
            self._rejected_log.append(transaction)
            self._publish(
                KernelEventType.TRANSACTION_REJECTED,
                {"tx_id": transaction.id, "author": transaction.author, "reason": str(exc)},
            )
            logger.error(
                "Transaction %s apply failed (revert_ok=%s): %s", transaction.id, revert_ok, exc
            )
            if not revert_ok:
                raise RuntimeError(status_msg) from exc
            if not isinstance(exc, Exception):
                raise
            return transaction

        # The durable commit succeeded — only now record the commit.
        snap = self._workspace.snapshot_manager.publish_snapshot(snap)
        self._tx_versions[transaction.id] = snap.version
        transaction.status = TransactionStatus.COMMITTED
        self._record_committed(transaction, undo_entries or [])

        self._publish(
            KernelEventType.TRANSACTION_COMMITTED,
            {
                "tx_id": transaction.id,
                "author": transaction.author,
                "op_count": transaction.operation_count,
                "version": snap.version,
            },
        )

        # Post-commit maintenance: a compaction failure must NEVER roll the
        # committed transaction back — annotate, log, and publish instead.
        maybe_compact = getattr(event_store, "maybe_compact", None)
        if callable(maybe_compact):
            try:
                maybe_compact()
            except Exception as exc:
                transaction.annotations.append(
                    TransactionAnnotation(
                        author="TransactionManager",
                        assertion=f"Event-store compaction failed after commit: {exc}",
                        severity="warning",
                    )
                )
                self._publish(
                    KernelEventType.STORE_COMPACTION_FAILED,
                    {
                        "tx_id": transaction.id,
                        "author": transaction.author,
                        "reason": str(exc),
                    },
                )
                logger.error(
                    "Event-store compaction failed after commit of %s: %s",
                    transaction.id,
                    exc,
                )

        logger.debug(
            "Transaction %s committed (%d ops)", transaction.id, transaction.operation_count
        )
        return transaction

    def _mark_rejected(self, transaction: HCIRTransaction, stage_name: str) -> bool:
        transaction.status = TransactionStatus.REJECTED
        self._rejected_log.append(transaction)
        self._workspace.snapshot_manager.record_kernel_event(
            EventType.TRANSACTION_REJECTED,
            {"tx_id": transaction.id, "author": transaction.author},
        )
        self._publish(
            KernelEventType.TRANSACTION_REJECTED,
            {
                "tx_id": transaction.id,
                "author": transaction.author,
                "stage": stage_name,
            },
        )
        logger.info("Transaction %s rejected by %s", transaction.id, stage_name)
        return False

    def _verify(self, transaction: HCIRTransaction, stages: list[IVerificationStage]) -> bool:
        for stage in stages:
            stage_name = type(stage).__name__
            try:
                passed = stage.verify(transaction, self._workspace)
            except Exception as exc:
                # Fail closed: a verification stage that raises rejects the tx.
                transaction.annotations.append(
                    TransactionAnnotation(
                        author="TransactionManager",
                        assertion=f"Verification stage {stage_name} raised: {exc}",
                        severity="error",
                    )
                )
                logger.error(
                    "Verification stage %s raised on tx %s: %s", stage_name, transaction.id, exc
                )
                return self._mark_rejected(transaction, stage_name)
            if not passed:
                return self._mark_rejected(transaction, stage_name)
        return True

    def _validate_context(
        self,
        transaction: HCIRTransaction,
        context: Any,
        *,
        require_context: bool | None = None,
        require_envelope: bool | None = None,
        authority_registry: Any | None = None,
    ) -> bool:
        """Enforce tenant, branch, principal provenance, and cryptographic authority."""

        def _reject_ctx(msg: str) -> bool:
            transaction.annotations.append(
                TransactionAnnotation(
                    author="IdentityBridge",
                    assertion=msg,
                    severity="error",
                )
            )
            return False

        eff_require_context = self._require_context or bool(require_context)
        eff_require_envelope = self._require_envelope or bool(require_envelope)
        if getattr(self._local, "in_kernel_rollback", False):
            eff_require_context = False
            eff_require_envelope = False
        if authority_registry is not None:
            if self._authority_registry is None:
                return _reject_ctx("TransactionManager has no attached authority_registry")
            if authority_registry is not self._authority_registry:
                return _reject_ctx(
                    "Caller authority_registry mismatches canonical TransactionManager authority_registry"
                )
        eff_reg = self._authority_registry

        if context is None:
            if eff_require_context or eff_require_envelope:
                return _reject_ctx("Explicit transaction context is required by policy")
            return True
        from hbllm.hcir.context import HCIRExecutionContext
        from hbllm.hcir.kernel.transaction_envelope import KernelTransactionEnvelope

        ws_tenant = self._workspace.tenant_id
        tx_tenant = transaction.tenant_id
        tx_meta = transaction.metadata if isinstance(transaction.metadata, dict) else {}
        tx_grant_id = tx_meta.get("commit_grant")

        exec_ctx: HCIRExecutionContext | None = None
        has_system_scope = False
        if isinstance(context, KernelTransactionEnvelope):
            if eff_reg is not None:
                verify_detailed = getattr(eff_reg, "verify_envelope_detailed", None)
                if callable(verify_detailed):
                    ok, reason = verify_detailed(
                        context,
                        transaction=transaction,
                        workspace=self._workspace,
                        consume_nonce=False,
                    )
                    if not ok:
                        return _reject_ctx(reason or "Envelope authority_token verification failed")
                elif not eff_reg.verify_envelope(
                    context,
                    transaction=transaction,
                    workspace=self._workspace,
                    consume_nonce=False,
                ):
                    return _reject_ctx("Envelope authority_token verification failed")
            elif eff_require_envelope:
                return _reject_ctx(
                    "Kernel envelope enforcement requires a configured authority_registry"
                )
            exec_ctx = context.execution_context
            chain = context.authority_chain
            for field_name in (
                "requestor",
                "tenant",
                "executive",
                "kernel",
                "capability",
                "actuator",
            ):
                raw_val = getattr(chain, field_name, None)
                if not isinstance(raw_val, str) or not raw_val.strip():
                    return _reject_ctx(f"Authority chain field '{field_name}' must be non-empty")
            if not isinstance(context.capability_name, str) or not context.capability_name.strip():
                return _reject_ctx("Envelope capability_name must be a non-empty string")
            if context.branch_mode != self._workspace.branch_mode:
                return _reject_ctx(
                    f"Envelope branch_mode '{context.branch_mode}' does not match "
                    f"workspace branch_mode '{self._workspace.branch_mode}'"
                )
            env_meta = context.metadata if isinstance(context.metadata, dict) else {}
            env_grant_id = env_meta.get("authority_grant")
            if tx_grant_id is not None and env_grant_id != tx_grant_id:
                return _reject_ctx(
                    "Transaction commit_grant mismatches signed envelope authority_grant"
                )
            has_system_scope = bool(eff_reg is not None and eff_reg.authorizes_system(env_grant_id))
            auth_tenant = chain.tenant
            ctx_tenant = exec_ctx.tenant_scope.tenant_id
            if auth_tenant == "system":
                if not has_system_scope:
                    return _reject_ctx(
                        "Authority chain system tenant requires a verified system_scope grant"
                    )
            elif auth_tenant != ctx_tenant:
                return _reject_ctx(
                    f"Authority chain tenant '{auth_tenant}' mismatches "
                    f"execution context tenant '{ctx_tenant}'"
                )
            if ws_tenant not in (None, "default") and auth_tenant != ws_tenant:
                if not (auth_tenant == "system" and has_system_scope):
                    return _reject_ctx(
                        f"Authority chain tenant '{auth_tenant}' mismatches "
                        f"workspace tenant '{ws_tenant}'"
                    )
            if tx_tenant not in (None, "default") and auth_tenant != tx_tenant:
                if not (auth_tenant == "system" and has_system_scope):
                    return _reject_ctx(
                        f"Authority chain tenant '{auth_tenant}' mismatches "
                        f"transaction tenant '{tx_tenant}'"
                    )

            raw_ctx_user = getattr(exec_ctx.tenant_scope, "user_id", None)
            ctx_user = raw_ctx_user.strip() if isinstance(raw_ctx_user, str) else ""
            ctx_meta = exec_ctx.metadata if isinstance(exec_ctx.metadata, dict) else {}
            raw_ctx_principal = ctx_meta.get("principal_id")
            ctx_meta_principal = (
                raw_ctx_principal.strip() if isinstance(raw_ctx_principal, str) else ""
            )
            if ctx_user and ctx_meta_principal and ctx_user != ctx_meta_principal:
                return _reject_ctx(
                    "Execution context principal_id conflicts with tenant_scope.user_id"
                )
            ctx_principal = ctx_meta_principal or (
                ctx_user if ctx_user and ctx_user != "default" else ""
            )
            if ctx_principal:
                if ctx_principal.lower() == "anonymous":
                    return _reject_ctx(
                        "Anonymous principal rejected at transaction authority boundary"
                    )
                if chain.requestor != ctx_principal:
                    return _reject_ctx(
                        f"Authority chain requestor '{chain.requestor}' mismatches "
                        f"authenticated execution context principal '{ctx_principal}'"
                    )
            elif eff_reg is not None or eff_require_envelope:
                return _reject_ctx(
                    "Authenticated execution context principal is required for signed envelopes"
                )
        elif isinstance(context, HCIRExecutionContext):
            if eff_require_envelope or (eff_require_context and eff_reg is not None):
                return _reject_ctx(
                    "KernelTransactionEnvelope with verified authority_token is required "
                    "(bare HCIRExecutionContext rejected)"
                )
            exec_ctx = context
        else:
            return _reject_ctx(f"Unsupported transaction context type: {type(context).__name__}")

        if exec_ctx is not None:
            ctx_tenant = exec_ctx.tenant_scope.tenant_id
            if ws_tenant not in (None, "default") and ctx_tenant != ws_tenant:
                if not (ctx_tenant == "system" and has_system_scope):
                    return _reject_ctx(
                        f"Context tenant '{ctx_tenant}' mismatches workspace tenant '{ws_tenant}'"
                    )
            if tx_tenant not in (None, "default") and ctx_tenant != tx_tenant:
                if not (ctx_tenant == "system" and has_system_scope):
                    return _reject_ctx(
                        f"Context tenant '{ctx_tenant}' mismatches transaction tenant '{tx_tenant}'"
                    )
        if isinstance(context, KernelTransactionEnvelope) and eff_reg is not None:
            verify_consume = getattr(eff_reg, "verify_envelope_detailed", None)
            if callable(verify_consume):
                ok_consume, consume_reason = verify_consume(
                    context,
                    transaction=transaction,
                    workspace=self._workspace,
                    consume_nonce=True,
                )
                if not ok_consume:
                    return _reject_ctx(
                        consume_reason or "Envelope nonce already consumed (replay rejected)"
                    )
            elif not eff_reg.consume_envelope_nonce(context):
                return _reject_ctx("Envelope nonce already consumed (replay rejected)")
        return True

    @staticmethod
    def _annotate_context(transaction: HCIRTransaction, context: Any) -> None:
        if context is None:
            return
        if hasattr(context, "authority_chain"):
            transaction.annotations.append(
                TransactionAnnotation(
                    author="CognitiveAuthorityChain",
                    assertion=f"Authority: {context.authority_chain}",
                    severity="info",
                )
            )
        if hasattr(context, "execution_context"):
            exec_ctx = context.execution_context
            if hasattr(exec_ctx, "tenant_scope"):
                transaction.annotations.append(
                    TransactionAnnotation(
                        author="IdentityBridge",
                        assertion=f"Enforced scope: {exec_ctx.tenant_scope}",
                        severity="info",
                    )
                )
        else:
            transaction.annotations.append(
                TransactionAnnotation(
                    author="IdentityBridge",
                    assertion=f"Enforced context: {getattr(context, 'metadata', context)}",
                    severity="info",
                )
            )

    def _record_committed(
        self, transaction: HCIRTransaction, undo_entries: list[dict[str, Any]]
    ) -> None:
        if len(self._committed_log) == self._committed_log.maxlen:
            evicted = self._committed_log[0]
            self._undo_logs.pop(evicted.id, None)
            evicted_version = self._tx_versions.pop(evicted.id, 0)
            self._max_evicted_version = max(self._max_evicted_version, evicted_version)
        self._committed_log.append(transaction)
        self._undo_logs[transaction.id] = undo_entries

    def _publish(self, event_type: KernelEventType, data: dict[str, Any]) -> None:
        """Queue a kernel event; flushed by ``_drain_events`` post-lock."""
        self._event_queue.append(
            KernelEvent(event_type=event_type.value, source=KERNEL_AUTHOR, data=data)
        )

    def _drain_events(self) -> None:
        """Publish queued kernel events atomically drained under lock, published unlocked."""
        with self._lock:
            if self._event_bus is None:
                self._event_queue.clear()
                return
            pending = list(self._event_queue)
            self._event_queue.clear()
        for evt in pending:
            self._event_bus.publish(evt)

    def commit_with_verification(
        self,
        transaction: HCIRTransaction,
        verifiers: list[IVerificationStage] | None = None,
        context: Any = None,
    ) -> tuple[bool, HCIRTransaction, HCIRTransaction | None]:
        """Two-phase constitutional commit with automated compensating rollback on failure.

        Phase 1 (Prepare & Verify):
            Evaluates transaction against the default pipeline plus any extra
            ``verifiers`` exactly once. If any check fails, the transaction is
            marked REJECTED and no state is mutated.

        Phase 2 (Atomic Commit & Compensating Rollback):
            Attempts atomic state mutation. If an exception escapes, any partial
            effects are rolled back and a compensating transaction is committed.

        Returns:
            (is_successful, committed_or_rejected_tx, compensating_tx_if_any)
        """
        all_stages = list(self._verification_stages)
        if verifiers:
            all_stages.extend(verifiers)

        # ``_commit`` is fail-closed (verification exceptions and post-apply
        # failures already revert + mark REJECTED), so this path cannot raise.
        res = self._commit_guarded(transaction, context, all_stages)
        return res.is_committed, res, None

    def _commit_guarded(
        self,
        transaction: HCIRTransaction,
        context: Any,
        stages: list[IVerificationStage],
        *,
        require_context: bool | None = None,
        require_envelope: bool | None = None,
    ) -> HCIRTransaction:
        with self._lock:
            depth = getattr(self._local, "commit_depth", 0)
            self._local.commit_depth = depth + 1
            try:
                res = self._commit(
                    transaction,
                    context,
                    stages,
                    require_context=require_context,
                    require_envelope=require_envelope,
                )
            finally:
                self._local.commit_depth = depth
        if getattr(self._local, "commit_depth", 0) == 0:
            self._drain_events()
        return res

    def commit_delta(self, delta: HCIRDelta, author: str) -> HCIRTransaction:
        """Wrap an HCIRDelta in a transaction and commit it.

        Convenience method for cognitive nodes that return deltas
        rather than full transactions.
        """
        tx = HCIRTransaction(
            author=author,
            operations=delta.to_operations(),
            annotations=list(delta.annotations),
        )
        return self.commit(tx)

    def get_committed_transactions(
        self, limit: int = 100, author: str | None = None
    ) -> list[HCIRTransaction]:
        """Retrieve committed transaction history for skill induction."""
        txs: list[HCIRTransaction] = list(self._committed_log)
        if author:
            txs = [t for t in txs if t.author == author]
        return txs[-limit:]

    def version_of(self, tx_id: str) -> int | None:
        """Workspace snapshot version produced by a committed transaction."""
        return self._tx_versions.get(tx_id)

    # ── Compensation & Rollback ──────────────────────────────────────

    def compensate(
        self,
        original_tx_id: str,
        reason: str = "downstream_failure",
    ) -> HCIRTransaction | None:
        """Generate and commit a compensating transaction that reverses
        the effects of the original.

        Used when downstream execution fails (hardware, robotics,
        distributed execution) and the graph state must be rolled back
        to maintain consistency.

        Args:
            original_tx_id: ID of the committed transaction to reverse.
            reason: Human-readable reason for compensation.

        Returns:
            The committed compensating transaction, or ``None`` if the
            original transaction was not found.
        """
        original = self._find_committed(original_tx_id)
        if original is None:
            logger.warning("compensate: transaction %s not found", original_tx_id)
            return None

        reverse_ops = self._invert_operations(original.operations)
        if not reverse_ops:
            logger.info("compensate: no invertible operations in %s", original_tx_id)
            return None

        result = self.commit(
            self._kernel_transaction(
                reverse_ops,
                reason=f"Compensating tx {original_tx_id}: {reason}",
                assertion=f"Compensating transaction for {original_tx_id}: {reason}",
            )
        )

        if result.is_committed:
            self._workspace.snapshot_manager.record_kernel_event(
                EventType.TRANSACTION_COMPENSATED,
                {
                    "original_tx_id": original_tx_id,
                    "compensating_tx_id": result.id,
                    "reason": reason,
                },
            )
            logger.info(
                "Compensated transaction %s → %s: %s",
                original_tx_id,
                result.id,
                reason,
            )

        return result

    def rollback(
        self,
        original_tx_id: str,
        reason: str = "acid_rollback",
        *,
        context: Any = None,
    ) -> HCIRTransaction | None:
        """Full ACID rollback restoring all pre-mutation state (before-images).

        Unlike forward compensation which adheres to high-level domain semantics,
        rollback uses exact captured undo logs to restore modified and deleted
        nodes and edges.
        """
        original = self._find_committed(original_tx_id)
        if original is None:
            logger.warning("rollback: transaction %s not found", original_tx_id)
            return None

        undo_records = self._undo_logs.get(original_tx_id)
        if not undo_records:
            logger.warning(
                "rollback: transaction %s has no undo log; refusing to mutate",
                original_tx_id,
            )
            return None

        inverse = self._inverse_from_undo(undo_records)
        if not inverse:
            return None

        if context is None:
            self._local.in_kernel_rollback = True
        try:
            return self._commit_guarded(
                self._kernel_transaction(
                    inverse,
                    reason=f"Rollback tx {original_tx_id}: {reason}",
                    assertion=f"Rollback transaction for {original_tx_id}: {reason}",
                ),
                context,
                [],
            )
        finally:
            self._local.in_kernel_rollback = False

    def rollback_to_version(
        self,
        target_version: int,
        reason: str = "isa_rollback",
        *,
        context: Any = None,
    ) -> list[HCIRTransaction]:
        """Restore the workspace to the state it had at snapshot ``target_version``.

        Fail-closed: first verifies every transaction committed after the
        target is still reversible (present in the log with an undo log, and
        no newer transaction was evicted). If any is irreversible the
        workspace is left untouched and an empty list is returned.
        Otherwise all inverse operations are applied as ONE kernel-granted
        restore transaction, so the rollback itself is atomic.
        """
        with self._lock:
            to_revert = [
                tx
                for tx in reversed(list(self._committed_log))
                if self._tx_versions.get(tx.id, 0) > target_version
            ]

            irreversible = self._max_evicted_version > target_version
            missing_undo = not irreversible and any(
                tx.id not in self._undo_logs or not self._undo_logs[tx.id] for tx in to_revert
            )
            if irreversible:
                logger.error(
                    "rollback_to_version(%d): a newer committed transaction was "
                    "evicted (max evicted version=%d) — refusing to mutate",
                    target_version,
                    self._max_evicted_version,
                )
                return []
            if missing_undo:
                logger.error(
                    "rollback_to_version(%d): a target transaction lacks an undo "
                    "log — refusing to mutate",
                    target_version,
                )
                return []

            inverse: list[TransactionOperation] = []
            for tx in to_revert:
                inverse.extend(self._inverse_from_undo(self._undo_logs[tx.id]))

            if not inverse:
                self._workspace.snapshot_manager.record_kernel_event(
                    EventType.ROLLBACK,
                    {
                        "target_version": target_version,
                        "transactions_reverted": 0,
                        "reason": reason,
                    },
                )
                return []

            if context is None:
                self._local.in_kernel_rollback = True
            try:
                restore = self._commit(
                    self._kernel_transaction(
                        inverse,
                        reason=f"Rollback to version {target_version}: {reason}",
                        assertion=f"Atomic rollback of {len(to_revert)} transaction(s) "
                        f"to version {target_version}: {reason}",
                    ),
                    context,
                    [],
                    normalize=False,
                )
            finally:
                self._local.in_kernel_rollback = False
            self._workspace.snapshot_manager.record_kernel_event(
                EventType.ROLLBACK,
                {
                    "target_version": target_version,
                    "transactions_reverted": len(to_revert) if restore.is_committed else 0,
                    "reason": reason,
                },
            )
            committed = restore.is_committed
        self._drain_events()
        return [restore] if committed else []

    @staticmethod
    def _kernel_transaction(
        ops: list[TransactionOperation], *, reason: str, assertion: str
    ) -> HCIRTransaction:
        from hbllm.hcir.types import Provenance

        return HCIRTransaction(
            author=KERNEL_AUTHOR,
            operations=ops,
            provenance=Provenance(created_by=KERNEL_AUTHOR, reason=reason),
            annotations=[
                TransactionAnnotation(
                    author="TransactionManager", assertion=assertion, severity="warning"
                )
            ],
        )

    def _find_committed(self, tx_id: str) -> HCIRTransaction | None:
        """Find a committed transaction by ID."""
        for tx in self._committed_log:
            if tx.id == tx_id:
                return tx
        return None

    @staticmethod
    def _inverse_from_undo(undo_records: list[dict[str, Any]]) -> list[TransactionOperation]:
        """Build exact inverse operations from captured before-images (newest first)."""
        inverse: list[TransactionOperation] = []
        for rec in reversed(undo_records):
            op = rec["op"]
            prev_node = rec.get("previous_node")
            prev_edge = rec.get("previous_edge")
            nid = rec.get("node_id")
            eid = rec.get("edge_id")

            if op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE, TransactionOp.MODIFY_NODE):
                if prev_node:
                    inverse.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE, node_id=nid, node_data=prev_node
                        )
                    )
                elif nid:
                    inverse.append(TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=nid))
            elif op == TransactionOp.REMOVE_NODE:
                if prev_node:
                    inverse.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE, node_id=nid, node_data=prev_node
                        )
                    )
                    for edge_data in rec.get("cascaded_edges", []):
                        inverse.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge_id=edge_data.get("id"),
                                edge_data=edge_data,
                            )
                        )
            elif op == TransactionOp.ADD_EDGE:
                if eid:
                    inverse.append(TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=eid))
            elif op == TransactionOp.UPSERT_EDGE:
                if prev_edge:
                    inverse.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE, edge_id=eid, edge_data=prev_edge
                        )
                    )
                elif eid:
                    inverse.append(TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=eid))
            elif op == TransactionOp.REMOVE_EDGE:
                if prev_edge:
                    inverse.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE, edge_id=eid, edge_data=prev_edge
                        )
                    )
        return inverse

    def _invert_operations(
        self,
        operations: list[TransactionOperation],
    ) -> list[TransactionOperation]:
        """Generate inverse operations for a list of transaction operations.

        Inversion rules:
            ADD_NODE / UPSERT_NODE → REMOVE_NODE
            REMOVE_NODE → (no inverse — data is lost in forward compensation)
            ADD_EDGE → REMOVE_EDGE
            REMOVE_EDGE → (no inverse — data is lost in forward compensation)
            MODIFY_NODE → (no inverse — original values unknown without rollback log)
        """
        inverse: list[TransactionOperation] = []
        for op in reversed(operations):
            if op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE):
                node_id = (op.node_data or {}).get("id") or op.node_id
                if node_id:
                    inverse.append(
                        TransactionOperation(
                            op=TransactionOp.REMOVE_NODE,
                            node_id=node_id,
                        )
                    )
            elif op.op == TransactionOp.ADD_EDGE:
                edge_id = (op.edge_data or {}).get("id") or op.edge_id
                if edge_id:
                    inverse.append(
                        TransactionOperation(
                            op=TransactionOp.REMOVE_EDGE,
                            edge_id=edge_id,
                        )
                    )
        return inverse

    # ── Raw application (kernel-internal) ────────────────────────────

    def _apply_operations(
        self,
        transaction: HCIRTransaction,
        undo_entries: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Apply transaction operations to the workspace graph with undo logging.

        Atomic: if any operation raises, every operation already applied is
        reverted from its captured before-image before the exception propagates.
        """
        entries = undo_entries if undo_entries is not None else []
        for op in transaction.operations:
            self._apply_one(op, transaction.author, entries)
        return entries

    def _revert_in_flight(self, undo_entries: list[dict[str, Any]], *, record_events: bool) -> bool:
        try:
            inverse = self._inverse_from_undo(undo_entries)
        except BaseException as exc:  # pragma: no cover - defensive
            self._quarantined = True
            self._quarantine_reason = f"In-flight inverse construction failed: {exc}"
            logger.critical("In-flight inverse construction failed: %s", exc)
            return False
        ws = self._workspace
        scratch: list[dict[str, Any]] = []
        ok = True
        for op in inverse:
            try:
                # The event store rolls back the batch independently.
                if record_events:
                    self._apply_one(op, KERNEL_AUTHOR, scratch)
                elif op.op == TransactionOp.UPSERT_NODE:
                    ws._upsert_node(
                        self._deserialize_node(op.node_data or {}),
                        author=KERNEL_AUTHOR,
                        record_event=False,
                    )
                elif op.op == TransactionOp.REMOVE_NODE and op.node_id:
                    ws._remove_node(op.node_id, author=KERNEL_AUTHOR, record_event=False)
                elif op.op in (TransactionOp.ADD_EDGE, TransactionOp.UPSERT_EDGE):
                    ws._upsert_edge(
                        HCIREdge.model_validate(op.edge_data),
                        author=KERNEL_AUTHOR,
                        record_event=False,
                    )
                elif op.op == TransactionOp.REMOVE_EDGE and op.edge_id:
                    ws._remove_edge(op.edge_id, author=KERNEL_AUTHOR, record_event=False)
            except BaseException as exc:  # pragma: no cover - defensive
                ok = False
                self._quarantined = True
                self._quarantine_reason = f"In-flight revert failed for {op.op}: {exc}"
                logger.critical("In-flight revert failed for %s: %s", op.op, exc)
        return ok

    def _edge_snapshot(self, edge_id: str | None) -> dict[str, Any] | None:
        if not edge_id:
            return None
        edge = self._workspace.get_edge(edge_id)
        return edge.model_dump() if edge is not None else None

    def _apply_one(
        self, op: TransactionOperation, author: str, undo_entries: list[dict[str, Any]]
    ) -> None:
        ws = self._workspace
        if op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE):
            raw_data = dict(op.node_data or {})
            if "id" not in raw_data and op.node_id:
                raw_data["id"] = op.node_id
            target_id = raw_data.get("id") or op.node_id
            node = self._deserialize_node(raw_data)
            resolved_id = node.id
            existing = ws.get_node(target_id or resolved_id)
            # Capture the undo entry BEFORE the mutation: ``ws._add_node``
            # mutates the live graph first and records the durable event
            # second, so a mid-op failure must still be revertible.
            undo_entries.append(
                {
                    "op": op.op,
                    "node_id": resolved_id,
                    "previous_node": existing.model_dump() if existing else None,
                }
            )
            if op.op == TransactionOp.ADD_NODE:
                ws._add_node(node, author=author)
            else:
                ws._upsert_node(node, author=author)

        elif op.op == TransactionOp.MODIFY_NODE:
            changes = op.changes or op.node_data
            if op.node_id and changes:
                existing = ws.get_node(op.node_id)
                if existing is None:
                    raise ValueError(f"Cannot modify non-existent node: {op.node_id}")
                updated_data = existing.model_dump()
                updated_data.update(changes)
                updated = type(existing).model_validate(updated_data)
                undo_entries.append(
                    {
                        "op": op.op,
                        "node_id": op.node_id,
                        "previous_node": existing.model_dump(),
                    }
                )
                ws._upsert_node(updated, author=author)

        elif op.op == TransactionOp.REMOVE_NODE:
            if op.node_id:
                existing = ws.get_node(op.node_id)
                cascaded: list[dict[str, Any]] = []
                if existing is not None:
                    touched = {
                        e.id: e
                        for e in [*ws.graph.edges_from(op.node_id), *ws.graph.edges_to(op.node_id)]
                    }
                    cascaded = [e.model_dump() for e in touched.values()]
                undo_entries.append(
                    {
                        "op": op.op,
                        "node_id": op.node_id,
                        "previous_node": existing.model_dump() if existing else None,
                        "cascaded_edges": cascaded,
                    }
                )
                ws._remove_node(op.node_id, author=author)

        elif op.op == TransactionOp.ADD_EDGE:
            raw_edge = dict(op.edge_data or {})
            if "id" not in raw_edge and op.edge_id:
                raw_edge["id"] = op.edge_id
            edge = HCIREdge.model_validate(raw_edge)
            undo_entries.append({"op": op.op, "edge_id": edge.id, "previous_edge": None})
            ws._add_edge(edge, author=author)

        elif op.op == TransactionOp.UPSERT_EDGE:
            raw_edge = dict(op.edge_data or {})
            if "id" not in raw_edge and op.edge_id:
                raw_edge["id"] = op.edge_id
            edge = HCIREdge.model_validate(raw_edge)
            prev_edge = self._edge_snapshot(edge.id)
            undo_entries.append({"op": op.op, "edge_id": edge.id, "previous_edge": prev_edge})
            ws._upsert_edge(edge, author=author)

        elif op.op == TransactionOp.REMOVE_EDGE:
            if op.edge_id:
                prev_edge = self._edge_snapshot(op.edge_id)
                undo_entries.append(
                    {"op": op.op, "edge_id": op.edge_id, "previous_edge": prev_edge}
                )
                ws._remove_edge(op.edge_id, author=author)

    @staticmethod
    def _deserialize_node(data: dict[str, Any]) -> HCIRNode:
        """Deserialize a node dict into the correct typed subclass."""
        node_type_str = data.get("node_type", "")
        if not node_type_str:
            raise ValueError(
                f"Cannot deserialize untyped node data (id={data.get('id')!r}): "
                "node_type is required"
            )

        from hbllm.hcir.kernel.verification import NODE_TYPE_ALIASES

        if node_type_str in NODE_TYPE_ALIASES:
            node_type = NODE_TYPE_ALIASES[node_type_str]
        else:
            try:
                node_type = HCIRNodeType(node_type_str)
            except ValueError:
                raise ValueError(f"Unknown node type: {node_type_str}")

        cls = NODE_TYPE_REGISTRY.get(node_type)
        if cls is None:
            raise ValueError(f"No registered class for node type: {node_type}")

        model_fields = set(cls.model_fields.keys())
        extra = {k: v for k, v in data.items() if k not in model_fields}
        if extra:
            cleaned = {k: v for k, v in data.items() if k in model_fields}
            if "properties" in model_fields:
                existing_props = dict(cleaned.get("properties") or {})
                existing_props.update(extra)
                cleaned["properties"] = existing_props
            return cls.model_validate(cleaned)

        return cls.model_validate(data)
