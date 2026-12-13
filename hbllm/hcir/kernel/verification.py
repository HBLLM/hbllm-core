"""
HCIR Verification Pipeline — staged transaction verification.

Every ``HCIRTransaction`` passes through an ordered pipeline of
``IVerificationStage`` implementations before it can be committed.
This module provides the concrete stages:

    ScopeVerifier        — tenant/user/device isolation enforcement
    SchemaVerifier       — structural integrity of operations
    ResourceVerifier     — resource budget checks
    PolicyVerifier       — governance policy enforcement

Pipeline::

    Transaction
        │
        ▼
    ┌──────────────┐
    │ ScopeVerifier │
    └──────┬───────┘
           │
    ┌──────▼──────────┐
    │ SchemaVerifier   │
    └──────┬───────────┘
           │
    ┌──────▼──────────┐
    │ ResourceVerifier │
    └──────┬───────────┘
           │
    ┌──────▼──────────┐
    │ PolicyVerifier   │
    └──────┬───────────┘
           │
           ▼
       Commit / Reject
"""

from __future__ import annotations

import logging
from typing import Any

from hbllm.hcir.graph import NODE_TYPE_REGISTRY, HCIRNodeType
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionAnnotation,
    TransactionOp,
    TransactionOperation,
)
from hbllm.hcir.types import Scope, SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Scope Verifier — Kernel Invariant #4 (absolute scope isolation)
# ═══════════════════════════════════════════════════════════════════════════


class ScopeVerifier:
    """The single scope/tenant authority enforced at the mutation boundary.

    Effective tenant ``E`` = ``tx.tenant_id`` or ``ws.tenant_id`` or
    ``default_scope.tenant_id``.  Transactions are normalized before
    verification, so node/edge scopes are inspected post-stamping.

    Rules:
        1. A workspace bound to a tenant rejects transactions stamped
           with a different tenant.
        2. New nodes must be owned by ``E``; existing nodes may only be
           overwritten/modified/removed by their owner.
        3. ``SYSTEM`` security-level nodes and explicit ``scope`` changes
           in MODIFY require a kernel ``commit_grant`` with system scope.
        4. Edges may only connect endpoints owned by ``E`` or SYSTEM nodes.

    ``privileged`` = the transaction carries a live system-scoped grant
    from ``authority_registry``, or no registry is configured and the
    workspace is untenanted (standalone/dev back-compat).
    """

    def __init__(
        self,
        default_scope: Scope | None = None,
        strict: bool = True,
        authority_registry: Any | None = None,
    ) -> None:
        self._default_scope = default_scope or Scope()
        self._strict = strict
        self.authority_registry = authority_registry

    @staticmethod
    def _effective_tenant(
        transaction: HCIRTransaction, workspace: HCIRWorkspaceState, default: Scope
    ) -> str:
        return transaction.tenant_id or workspace.tenant_id or default.tenant_id or "default"

    @staticmethod
    def _owner(scope_tenant: str | None, ws_tenant: str | None) -> str:
        """Node owner: ``default`` in a tenant-bound workspace counts as the
        workspace tenant (legacy data)."""
        t = scope_tenant or "default"
        if t == "default" and ws_tenant:
            return ws_tenant
        return t

    def _privileged(self, transaction: HCIRTransaction, ws_tenant: str | None) -> bool:
        if self.authority_registry is not None:
            grant_id = (
                transaction.metadata.get("commit_grant")
                if isinstance(transaction.metadata, dict)
                else None
            )
            return bool(self.authority_registry.authorizes_system(grant_id))
        # Standalone/dev mode: untenanted workspace without a registry.
        return not ws_tenant

    def verify(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        """Verify all operations in the transaction respect scope isolation."""
        ws_tenant = workspace.tenant_id
        tx_tenant = transaction.tenant_id
        if ws_tenant and tx_tenant and tx_tenant != ws_tenant:
            self._reject(
                transaction,
                f"Scope violation: tx tenant={tx_tenant} vs workspace tenant={ws_tenant}",
            )
            return False

        effective = self._effective_tenant(transaction, workspace, self._default_scope)
        privileged = self._privileged(transaction, ws_tenant)

        # Pre-index nodes created/upserted in this transaction so edge
        # endpoint ownership can include same-transaction nodes.
        pending: dict[str, tuple[str, str]] = {}  # node_id → (owner, security_level)
        for op in transaction.operations:
            if op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE) and op.node_data:
                nid = op.node_data.get("id") or op.node_id
                if nid:
                    scope = op.node_data.get("scope") or {}
                    pending[str(nid)] = (
                        self._owner(scope.get("tenant_id"), ws_tenant),
                        str(scope.get("security_level", SecurityLevel.TENANT)),
                    )

        for op in transaction.operations:
            if not self._verify_operation(
                op, workspace, transaction, effective, privileged, pending, ws_tenant
            ):
                return False
        return True

    def _verify_operation(
        self,
        op: TransactionOperation,
        workspace: HCIRWorkspaceState,
        transaction: HCIRTransaction,
        effective: str,
        privileged: bool,
        pending: dict[str, tuple[str, str]],
        ws_tenant: str | None,
    ) -> bool:
        if op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE):
            return self._verify_node_scope(
                op, workspace, transaction, effective, privileged, ws_tenant
            )
        if op.op == TransactionOp.MODIFY_NODE:
            return self._verify_modify_scope(
                op, workspace, transaction, effective, privileged, ws_tenant
            )
        if op.op == TransactionOp.REMOVE_NODE:
            return self._verify_remove_scope(
                op, workspace, transaction, effective, privileged, ws_tenant
            )
        if op.op in (TransactionOp.ADD_EDGE, TransactionOp.UPSERT_EDGE):
            return self._verify_edge_scope(
                op, workspace, transaction, effective, privileged, pending, ws_tenant
            )
        if op.op == TransactionOp.REMOVE_EDGE:
            return self._verify_remove_edge(
                op, workspace, transaction, effective, privileged, ws_tenant
            )
        return True

    def _verify_node_scope(
        self,
        op: TransactionOperation,
        workspace: HCIRWorkspaceState,
        transaction: HCIRTransaction,
        effective: str,
        privileged: bool,
        ws_tenant: str | None,
    ) -> bool:
        if op.node_data is None:
            return True
        scope = op.node_data.get("scope") or {}
        node_owner = self._owner(scope.get("tenant_id"), ws_tenant)
        node_security = str(scope.get("security_level", SecurityLevel.TENANT))

        if node_security == SecurityLevel.SYSTEM and not privileged:
            self._reject(
                transaction,
                "Scope violation: creating/overwriting a SYSTEM node requires a system-scope grant",
            )
            return False
        if node_owner != effective and not privileged:
            self._reject(
                transaction,
                f"Scope violation: tx (tenant={effective}) cannot create node in tenant={node_owner}",
            )
            return False

        target_id = op.node_data.get("id") or op.node_id
        existing = workspace.get_node(target_id) if target_id else None
        if existing is not None:
            if existing.scope.security_level == SecurityLevel.SYSTEM and not privileged:
                self._reject(
                    transaction,
                    f"Scope violation: overwriting SYSTEM node '{target_id}' requires a system-scope grant",
                )
                return False
            ex_owner = self._owner(existing.scope.tenant_id, ws_tenant)
            if ex_owner != effective and not privileged:
                self._reject(
                    transaction,
                    f"Scope violation: tx (tenant={effective}) cannot overwrite node '{target_id}' owned by {ex_owner}",
                )
                return False
        return True

    def _verify_modify_scope(
        self,
        op: TransactionOperation,
        workspace: HCIRWorkspaceState,
        transaction: HCIRTransaction,
        effective: str,
        privileged: bool,
        ws_tenant: str | None,
    ) -> bool:
        if op.node_id is None:
            return True
        if "scope" in (op.changes or {}) and not privileged:
            self._reject(
                transaction,
                f"Scope violation: MODIFY of '{op.node_id}' changing scope requires a system-scope grant",
            )
            return False
        existing = workspace.get_node(op.node_id)
        if existing is None:
            return True
        if existing.scope.security_level == SecurityLevel.SYSTEM and not privileged:
            self._reject(
                transaction,
                f"Scope violation: modifying SYSTEM node '{op.node_id}' requires a system-scope grant",
            )
            return False
        ex_owner = self._owner(existing.scope.tenant_id, ws_tenant)
        if ex_owner != effective and not privileged:
            self._reject(
                transaction,
                f"Scope violation: tx (tenant={effective}) cannot modify node '{op.node_id}' owned by {ex_owner}",
            )
            return False
        return True

    def _verify_remove_scope(
        self,
        op: TransactionOperation,
        workspace: HCIRWorkspaceState,
        transaction: HCIRTransaction,
        effective: str,
        privileged: bool,
        ws_tenant: str | None,
    ) -> bool:
        if op.node_id is None:
            return True
        existing = workspace.get_node(op.node_id)
        if existing is None:
            return True
        if existing.scope.security_level == SecurityLevel.SYSTEM and not privileged:
            self._reject(
                transaction,
                f"Scope violation: removing SYSTEM node '{op.node_id}' requires a system-scope grant",
            )
            return False
        ex_owner = self._owner(existing.scope.tenant_id, ws_tenant)
        if ex_owner != effective and not privileged:
            self._reject(
                transaction,
                f"Scope violation: tx (tenant={effective}) cannot remove node '{op.node_id}' owned by {ex_owner}",
            )
            return False
        return True

    def _edge_endpoint_ok(
        self,
        nid: str,
        workspace: HCIRWorkspaceState,
        effective: str,
        pending: dict[str, tuple[str, str]],
        ws_tenant: str | None,
    ) -> bool:
        pending_scope = pending.get(nid)
        if pending_scope is not None:
            owner, security = pending_scope
            return security == SecurityLevel.SYSTEM or owner == effective
        node = workspace.get_node(nid)
        if node is None:
            return True  # Missing endpoint is a schema concern, not scope
        if node.scope.security_level == SecurityLevel.SYSTEM:
            return True
        return self._owner(node.scope.tenant_id, ws_tenant) == effective

    def _verify_edge_scope(
        self,
        op: TransactionOperation,
        workspace: HCIRWorkspaceState,
        transaction: HCIRTransaction,
        effective: str,
        privileged: bool,
        pending: dict[str, tuple[str, str]],
        ws_tenant: str | None,
    ) -> bool:
        endpoint_ids: list[str] = []
        if op.edge_data is not None:
            endpoint_ids = [
                str(n) for n in [*op.edge_data.get("sources", []), *op.edge_data.get("targets", [])]
            ]
        existing_edge = None
        if op.op == TransactionOp.UPSERT_EDGE:
            eid = op.edge_id or (op.edge_data.get("id") if op.edge_data else None)
            existing_edge = workspace.get_edge(eid) if eid else None
            if existing_edge is not None:
                endpoint_ids.extend([*existing_edge.sources, *existing_edge.targets])
        if existing_edge is not None and not privileged:
            existing_eps = [*existing_edge.sources, *existing_edge.targets]
            if existing_eps and all(
                (n := workspace.get_node(ep)) is not None
                and n.scope.security_level == SecurityLevel.SYSTEM
                for ep in existing_eps
            ):
                self._reject(
                    transaction,
                    f"Scope violation: UPSERT_EDGE on SYSTEM edge '{existing_edge.id}' requires SYSTEM grant",
                )
                return False
        for nid in endpoint_ids:
            if not self._edge_endpoint_ok(nid, workspace, effective, pending, ws_tenant):
                self._reject(
                    transaction,
                    f"Scope violation: edge endpoint '{nid}' is not owned by tenant={effective}",
                )
                return False
        return True

    def _verify_remove_edge(
        self,
        op: TransactionOperation,
        workspace: HCIRWorkspaceState,
        transaction: HCIRTransaction,
        effective: str,
        privileged: bool,
        ws_tenant: str | None,
    ) -> bool:
        if not op.edge_id:
            return True
        edge = workspace.get_edge(op.edge_id)
        if edge is None:
            return True
        all_system = True
        for nid in [*edge.sources, *edge.targets]:
            node = workspace.get_node(nid)
            if node is None:
                continue
            if node.scope.security_level == SecurityLevel.SYSTEM:
                continue
            all_system = False
            if self._owner(node.scope.tenant_id, ws_tenant) != effective:
                self._reject(
                    transaction,
                    f"Scope violation: removing edge '{op.edge_id}' touches node '{nid}' "
                    f"owned by {self._owner(node.scope.tenant_id, ws_tenant)}",
                )
                return False
        if all_system and not privileged:
            self._reject(
                transaction,
                f"Scope violation: removing system edge '{op.edge_id}' requires a system-scope grant",
            )
            return False
        return True

    @staticmethod
    def _reject(transaction: HCIRTransaction, message: str) -> None:
        """Annotate a transaction with a scope violation."""
        transaction.annotations.append(
            TransactionAnnotation(
                author="ScopeVerifier",
                assertion=message,
                severity="error",
            )
        )
        logger.warning("HCIR_SCOPE_VIOLATION: %s (tx=%s)", message, transaction.id)


# ═══════════════════════════════════════════════════════════════════════════
# Schema Verifier — structural validity of operations
# ═══════════════════════════════════════════════════════════════════════════


NODE_TYPE_ALIASES: dict[str, HCIRNodeType] = {
    "context": HCIRNodeType.ENVIRONMENT_STATE,
    "transaction_envelope": HCIRNodeType.EVENT,
    "epistemic_phase": HCIRNodeType.EVENT,
    "model": HCIRNodeType.PREDICTIVE_MODEL,
    "model_version": HCIRNodeType.PREDICTIVE_MODEL,
    "predictor_weight": HCIRNodeType.PREDICTIVE_MODEL,
    "capability_evidence": HCIRNodeType.PERCEPTUAL_EVIDENCE,
    "capability_summary": HCIRNodeType.CAPABILITY,
    "budget_governor": HCIRNodeType.RESOURCE,
    "counterfactual_branch": HCIRNodeType.HYPOTHESIS,
    "disagreement_report": HCIRNodeType.CONTRADICTION,
    "prediction_receipt": HCIRNodeType.PREDICTION,
    "precondition": HCIRNodeType.CONSTRAINT,
    "process": HCIRNodeType.PROCEDURE,
    "outcome": HCIRNodeType.OBSERVATION,
}


class SchemaVerifier:
    """Verify that operations contain valid, well-formed data.

    Checks:
        - ADD_NODE operations have valid node_type and required fields.
        - MODIFY_NODE operations reference existing nodes.
        - ADD_EDGE operations have valid sources and targets.
        - All node types are registered in ``NODE_TYPE_REGISTRY``.
    """

    def verify(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        effective_nodes: dict[str, dict[str, Any]] = {}
        for op in transaction.operations:
            if not self._verify_op(op, workspace, transaction, effective_nodes):
                return False
        return True

    def _verify_op(
        self,
        op: TransactionOperation,
        workspace: HCIRWorkspaceState,
        transaction: HCIRTransaction,
        effective_nodes: dict[str, dict[str, Any]],
    ) -> bool:
        if op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE):
            if op.node_data is None:
                self._reject(transaction, f"{op.op}: missing node_data")
                return False
            node_type_str = op.node_data.get("node_type")
            if not node_type_str:
                self._reject(transaction, f"{op.op}: missing node_type")
                return False
            if node_type_str in NODE_TYPE_ALIASES:
                nt = NODE_TYPE_ALIASES[node_type_str]
            else:
                try:
                    nt = HCIRNodeType(node_type_str)
                except ValueError:
                    self._reject(transaction, f"{op.op}: unknown node_type '{node_type_str}'")
                    return False
            if nt not in NODE_TYPE_REGISTRY:
                self._reject(transaction, f"{op.op}: unregistered node_type '{nt}'")
                return False
            bytecode_stream = op.node_data.get("bytecode_stream")
            if bytecode_stream is not None:
                from hbllm.hcir.stream_verifier import verify_stream_data

                for issue in verify_stream_data(
                    bytecode_stream, parameters=op.node_data.get("parameters")
                ):
                    if issue.severity == "error":
                        self._reject(
                            transaction,
                            f"{op.op}: bytecode_stream instruction {issue.instruction_index}: "
                            f"{issue.message}",
                        )
                        return False
            nid = op.node_id or op.node_data.get("id")
            if nid:
                effective_nodes[str(nid)] = dict(op.node_data)

        elif op.op == TransactionOp.MODIFY_NODE:
            if not op.node_id:
                self._reject(transaction, "MODIFY_NODE: missing node_id")
                return False
            if not op.changes:
                self._reject(transaction, "MODIFY_NODE: empty changes dict")
                return False
            if "id" in op.changes or "node_type" in op.changes:
                self._reject(
                    transaction,
                    "MODIFY_NODE: changes may not alter 'id' or 'node_type'",
                )
                return False
            base_state = effective_nodes.get(op.node_id)
            if base_state is None:
                existing_node = workspace.get_node(op.node_id)
                if existing_node is not None:
                    base_state = existing_node.model_dump()
            merged_state = dict(base_state) if base_state is not None else {}
            merged_state.update(op.changes)
            effective_nodes[op.node_id] = merged_state
            if "bytecode_stream" in op.changes or "parameters" in op.changes:
                bytecode_stream = merged_state.get("bytecode_stream")
                if bytecode_stream is not None:
                    from hbllm.hcir.stream_verifier import verify_stream_data

                    for issue in verify_stream_data(
                        bytecode_stream, parameters=merged_state.get("parameters")
                    ):
                        if issue.severity == "error":
                            self._reject(
                                transaction,
                                f"MODIFY_NODE: bytecode_stream instruction {issue.instruction_index}: "
                                f"{issue.message}",
                            )
                            return False

        elif op.op == TransactionOp.REMOVE_NODE:
            if not op.node_id:
                self._reject(transaction, "REMOVE_NODE: missing node_id")
                return False
            effective_nodes.pop(op.node_id, None)

        elif op.op in (TransactionOp.ADD_EDGE, TransactionOp.UPSERT_EDGE):
            if op.edge_data is None:
                self._reject(transaction, f"{op.op}: missing edge_data")
                return False
            if not op.edge_data.get("sources"):
                self._reject(transaction, f"{op.op}: missing sources")
                return False
            if not op.edge_data.get("targets"):
                self._reject(transaction, f"{op.op}: missing targets")
                return False
            if not op.edge_data.get("edge_type"):
                self._reject(transaction, f"{op.op}: missing edge_type")
                return False

        elif op.op == TransactionOp.REMOVE_EDGE:
            if not op.edge_id:
                self._reject(transaction, "REMOVE_EDGE: missing edge_id")
                return False

        return True

    @staticmethod
    def _reject(transaction: HCIRTransaction, message: str) -> None:
        transaction.annotations.append(
            TransactionAnnotation(
                author="SchemaVerifier",
                assertion=message,
                severity="error",
            )
        )
        logger.warning("HCIR_SCHEMA_VIOLATION: %s (tx=%s)", message, transaction.id)


# ═══════════════════════════════════════════════════════════════════════════
# Resource Verifier — budget enforcement
# ═══════════════════════════════════════════════════════════════════════════


class ResourceVerifier:
    """Verify that the workspace has sufficient resources for the transaction.

    Checks hard resource budgets (tokens, API calls) and rejects
    transactions that would exceed limits.
    """

    def __init__(self, check_resources: list[str] | None = None) -> None:
        self._check_resources = check_resources or ["tokens"]

    def verify(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        for resource_name in self._check_resources:
            budget = workspace.get_resource(resource_name)
            if budget is None:
                continue  # Unconstrained
            if budget.is_exceeded:
                transaction.annotations.append(
                    TransactionAnnotation(
                        author="ResourceVerifier",
                        assertion=(
                            f"Resource '{resource_name}' exceeded: "
                            f"consumed={budget.consumed}, limit={budget.limit}"
                        ),
                        severity="error",
                    )
                )
                logger.warning("HCIR_RESOURCE_EXCEEDED: %s (tx=%s)", resource_name, transaction.id)
                return False
        return True


# ═══════════════════════════════════════════════════════════════════════════
# Policy Verifier — governance policy enforcement
# ═══════════════════════════════════════════════════════════════════════════


class PolicyVerifier:
    """Enforce governance policies on transactions.

    Bridges the existing HBLLM ``PolicyEngine`` into the HCIR
    verification pipeline.  Operates on a configurable set of
    policy rules that can block, annotate, or transform transactions.

    Each rule is a callable that receives (transaction, workspace)
    and returns True (pass) or False (block).
    """

    def __init__(self) -> None:
        self._rules: list[tuple[str, Any]] = []  # (name, callable)

    def add_rule(self, name: str, rule_fn: Any) -> None:
        """Add a policy rule.

        Args:
            name: Human-readable rule name.
            rule_fn: Callable(transaction, workspace) → bool.
        """
        self._rules.append((name, rule_fn))

    def verify(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        for name, rule_fn in self._rules:
            try:
                if not rule_fn(transaction, workspace):
                    transaction.annotations.append(
                        TransactionAnnotation(
                            author="PolicyVerifier",
                            assertion=f"Policy '{name}' rejected transaction",
                            severity="error",
                        )
                    )
                    logger.warning("HCIR_POLICY_VIOLATION: rule '%s' (tx=%s)", name, transaction.id)
                    return False
            except Exception as exc:
                logger.error("Policy rule '%s' raised exception: %s", name, exc)
                transaction.annotations.append(
                    TransactionAnnotation(
                        author="PolicyVerifier",
                        assertion=f"Policy '{name}' error: {exc}",
                        severity="error",
                    )
                )
                return False
        return True


# ═══════════════════════════════════════════════════════════════════════════
# Branch Mode Verifier — Mode-level mutation isolation
# ═══════════════════════════════════════════════════════════════════════════


class BranchModeVerifier:
    """Enforces BranchMode mutation rules (LIVE, SIMULATION, REPLAY, TRAINING)."""

    def __init__(self, *, allow_isolated_replay: bool = False) -> None:
        self._allow_isolated_replay = allow_isolated_replay

    def verify(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        from hbllm.hcir.types import BranchMode

        mode = workspace.branch_mode

        if mode == BranchMode.REPLAY and not (
            self._allow_isolated_replay and workspace.branch_name != "main"
        ):
            # Replay mode is strictly read-only for persistent workspace state
            transaction.annotations.append(
                TransactionAnnotation(
                    author="BranchModeVerifier",
                    assertion="Transaction rejected: workspace branch is in REPLAY mode (read-only)",
                    severity="error",
                )
            )
            logger.warning("HCIR_BRANCH_MODE_REJECTED: REPLAY mode (tx=%s)", transaction.id)
            return False

        return True


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline Factory
# ═══════════════════════════════════════════════════════════════════════════


class NormativeMonotonicityVerifier:
    """Enforces ADR 009 Tier 0 > Tier 1 > Tier 2 non-weakening monotonicity on constraints."""

    def verify(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        from hbllm.hcir.kernel.normative import NormativeEvaluator

        ok, reason = NormativeEvaluator.verify_constraint_mutation(transaction, workspace)
        if not ok:
            transaction.annotations.append(
                TransactionAnnotation(
                    author="NormativeMonotonicityVerifier",
                    assertion=reason,
                    severity="error",
                )
            )
            logger.warning("HCIR_NORMATIVE_VIOLATION: %s (tx=%s)", reason, transaction.id)
            return False
        return True


def create_default_pipeline(
    default_scope: Scope | None = None,
    check_resources: list[str] | None = None,
    constitutional_verifier: Any | None = None,
) -> list[Any]:
    """Create the default HCIR verification pipeline.

    Order matters: BranchMode → Scope → Schema → Normative → Resource → Constitutional → Policy.

    Returns:
        Ordered list of verification stages.
    """
    from hbllm.hcir.kernel.governance.constitutional_verifier import ConstitutionalVerifier

    c_verifier = constitutional_verifier or ConstitutionalVerifier()
    return [
        BranchModeVerifier(),
        ScopeVerifier(default_scope=default_scope),
        SchemaVerifier(),
        NormativeMonotonicityVerifier(),
        ResourceVerifier(check_resources=check_resources),
        c_verifier,
        PolicyVerifier(),
    ]
