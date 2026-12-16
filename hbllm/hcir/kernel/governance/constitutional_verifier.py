"""
Constitutional Verifier — governance enforcement as IVerificationStage.

Evaluates every transaction against the constitution BEFORE commit.
This is enforcement, not observation.

    Transaction → ConstitutionalVerifier → Approved? → Commit
                                        → Blocked  → Reject

Checks:
    1. Safety: no operations violate safety constraints
    2. Operation count: per-transaction DoS limits are respected
    3. Provenance: every transaction carries an author
    4. Tier authority: gated tiers require a kernel commit grant

Tenant/scope isolation is enforced separately by ``ScopeVerifier`` —
the single scope authority in the verification pipeline.

Usage::

    verifier = ConstitutionalVerifier()
    tx_manager.add_verification_stage(verifier)
    # Now every transaction is constitutionally verified before commit
"""

from __future__ import annotations

import logging
from typing import Any

from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionAnnotation,
    TransactionOp,
)
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.workspace_tiers import WorkspaceTier

logger = logging.getLogger(__name__)


class ConstitutionalViolationError(RuntimeError):
    """Raised when an operation or transaction violates constitutional constraints."""


class ConstitutionalVerifier:
    """Evaluates every transaction against the constitution before commit.

    Implements ``IVerificationStage`` for the ``TransactionManager``
    pipeline.  This is the governance gate — transactions that fail
    any constitutional check are rejected and never committed.

    Configurable rules:
        - ``max_operations_per_tx``: Maximum operations in a single transaction
        - ``forbidden_node_types``: Node types that cannot be created/modified
        - ``require_provenance``: Require non-empty provenance on every transaction

    Usage::

        verifier = ConstitutionalVerifier(
            max_operations_per_tx=100,
            require_provenance=True,
        )
        tx_manager.add_verification_stage(verifier)
    """

    def __init__(
        self,
        max_operations_per_tx: int = 5000,
        forbidden_node_types: list[str] | None = None,
        require_provenance: bool = True,
        authority_registry: Any | None = None,
    ) -> None:
        self._max_operations = max_operations_per_tx
        self._forbidden_types = set(forbidden_node_types or [])
        self._require_provenance = require_provenance
        self.authority_registry = authority_registry
        self._policy_version: int = 1
        self._evaluations: int = 0
        self._approvals: int = 0
        self._rejections: int = 0

    @property
    def evaluations(self) -> int:
        return self._evaluations

    @property
    def approvals(self) -> int:
        return self._approvals

    @property
    def rejections(self) -> int:
        return self._rejections

    @property
    def approval_rate(self) -> float:
        if self._evaluations == 0:
            return 1.0
        return self._approvals / self._evaluations

    @property
    def policy_version(self) -> int:
        return self._policy_version

    @property
    def forbidden_node_types(self) -> frozenset[str]:
        return frozenset(self._forbidden_types)

    def add_forbidden_node_type(self, node_type: str) -> None:
        """Explicitly forbid a node type and bump policy version."""
        clean = str(node_type).strip()
        if not clean:
            raise ValueError("node_type must be non-empty")
        if clean not in self._forbidden_types:
            self._forbidden_types.add(clean)
            self._policy_version += 1

    def remove_forbidden_node_type(self, node_type: str) -> None:
        """Explicitly remove a forbidden node type and bump policy version."""
        if node_type in self._forbidden_types:
            self._forbidden_types.discard(node_type)
            self._policy_version += 1

    def verify(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        """Evaluate a transaction against the constitution.

        Returns True if the transaction passes all checks.
        Appends rejection annotations on failure.
        """
        self._evaluations += 1

        # Check 1: Operation count limit
        if not self._check_operation_count(transaction):
            self._rejections += 1
            return False

        # Check 2: Provenance requirement
        if not self._check_provenance(transaction):
            self._rejections += 1
            return False

        # Check 3: Forbidden node types
        if not self._check_forbidden_types(transaction):
            self._rejections += 1
            return False

        # Check 5: Safety (no destructive operations on protected nodes)
        if not self._check_safety(transaction, workspace):
            self._rejections += 1
            return False

        # Check 6: Per-tier commit authority (WP6)
        if not self._check_tier_commit_authority(transaction, workspace):
            self._rejections += 1
            return False

        # Check 6b: Persistent skills are removed only via supersession
        if not self._check_persistent_supersede(transaction, workspace):
            self._rejections += 1
            return False

        self._approvals += 1
        transaction.annotations.append(
            TransactionAnnotation(
                author="ConstitutionalVerifier",
                assertion="Transaction approved by constitutional review",
                severity="info",
            )
        )
        return True

    # ── Individual Checks ────────────────────────────────────────────

    def _check_operation_count(self, transaction: HCIRTransaction) -> bool:
        """Reject transactions with too many operations (DoS protection)."""
        if transaction.operation_count > self._max_operations:
            transaction.annotations.append(
                TransactionAnnotation(
                    author="ConstitutionalVerifier",
                    assertion=(
                        f"Operation count {transaction.operation_count} exceeds "
                        f"limit {self._max_operations}"
                    ),
                    severity="error",
                )
            )
            logger.warning(
                "Constitutional rejection: tx %s has %d ops (limit=%d)",
                transaction.id,
                transaction.operation_count,
                self._max_operations,
            )
            return False
        return True

    def _check_provenance(self, transaction: HCIRTransaction) -> bool:
        """Require non-empty provenance on every transaction."""
        if not self._require_provenance:
            return True

        if not transaction.author:
            transaction.annotations.append(
                TransactionAnnotation(
                    author="ConstitutionalVerifier",
                    assertion="Transaction author is empty — provenance required",
                    severity="error",
                )
            )
            return False
        return True

    def _check_forbidden_types(self, transaction: HCIRTransaction) -> bool:
        """Reject transactions that create/modify forbidden node types."""
        if not self._forbidden_types:
            return True

        for op in transaction.operations:
            if op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE):
                node_type = (op.node_data or {}).get("node_type", "")
                if node_type in self._forbidden_types:
                    transaction.annotations.append(
                        TransactionAnnotation(
                            author="ConstitutionalVerifier",
                            assertion=f"Forbidden node type: {node_type}",
                            severity="error",
                        )
                    )
                    return False
        return True

    def _check_safety(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        """Check for unsafe operations (removing active goals, etc.)."""
        for op in transaction.operations:
            if op.op == TransactionOp.REMOVE_NODE and op.node_id:
                node = workspace.get_node(op.node_id)
                if node is not None:
                    # Prevent removing nodes in active lifecycle
                    from hbllm.hcir.graph import GoalNode, NodeLifecycle

                    if isinstance(node, GoalNode) and node.lifecycle == NodeLifecycle.ACTIVE:
                        transaction.annotations.append(
                            TransactionAnnotation(
                                author="ConstitutionalVerifier",
                                assertion=(
                                    f"Safety violation: cannot remove active goal {op.node_id}"
                                ),
                                severity="error",
                            )
                        )
                        return False
        return True

    def _check_tier_commit_authority(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        """Enforce per-tier commit authority via kernel-issued grants (WP6.4).

        WORKING is always open. Higher tiers require a ``commit_grant``
        metadata entry naming a live grant issued by the kernel's
        CommitAuthorityRegistry — self-declared author strings are ignored.
        Without a configured registry (standalone workspaces) all tiers
        remain open for backward compatibility.
        """
        if self.authority_registry is None:
            return True
        target_tier = getattr(workspace, "tier", None)
        if target_tier is None or target_tier == WorkspaceTier.WORKING:
            return True
        grant_id = (
            transaction.metadata.get("commit_grant")
            if isinstance(transaction.metadata, dict)
            else None
        )
        if self.authority_registry.authorizes(grant_id, target_tier):
            return True
        transaction.annotations.append(
            TransactionAnnotation(
                author="ConstitutionalVerifier",
                assertion=(
                    f"Commit authority violation: no valid grant for tier "
                    f"'{target_tier}' (author '{transaction.author}')"
                ),
                severity="critical",
            )
        )
        return False

    def _check_persistent_supersede(
        self,
        transaction: HCIRTransaction,
        workspace: HCIRWorkspaceState,
    ) -> bool:
        """PERSISTENT: removing or deactivating an active SkillNode requires valid replacement."""
        if getattr(workspace, "tier", None) != WorkspaceTier.PERSISTENT:
            return True
        from hbllm.hcir.graph import SkillNode
        from hbllm.hcir.nodes import HCIRNodeType, NodeLifecycle, skill_dependency_ids

        meta = transaction.metadata if isinstance(transaction.metadata, dict) else {}
        supersedes = meta.get("supersedes")
        # Only a live kernel-issued system grant may waive compatibility checks;
        # self-asserted metadata flags such as `supersedes_verified` are ignored.
        grant_id = meta.get("commit_grant")
        supersedes_system_verified = bool(
            self.authority_registry is not None
            and hasattr(self.authority_registry, "authorizes_system")
            and self.authority_registry.authorizes_system(grant_id)
        )

        # Build post-transaction effective node view so atomic replace+remove works.
        effective_nodes: dict[str, dict[str, Any]] = {}
        removed_ids: set[str] = set()
        for tx_op in transaction.operations:
            if tx_op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE) and tx_op.node_data:
                nid = tx_op.node_id or tx_op.node_data.get("id")
                if nid:
                    effective_nodes[str(nid)] = dict(tx_op.node_data)
                    removed_ids.discard(str(nid))
            elif tx_op.op == TransactionOp.MODIFY_NODE and tx_op.node_id and tx_op.changes:
                base = effective_nodes.get(tx_op.node_id)
                if base is None:
                    cur = workspace.get_node(tx_op.node_id)
                    if cur is not None:
                        base = cur.model_dump()
                if base is not None:
                    base = dict(base)
                    base.update(tx_op.changes)
                    effective_nodes[tx_op.node_id] = base
            elif tx_op.op == TransactionOp.REMOVE_NODE and tx_op.node_id:
                removed_ids.add(tx_op.node_id)
                effective_nodes.pop(tx_op.node_id, None)

        # Post-transaction persistent skill table for cycle & dependency continuity checks.
        post_skills: dict[str, dict[str, Any]] = {}
        for nid, existing in workspace.graph.nodes.items():
            if nid in removed_ids:
                continue
            if nid in effective_nodes:
                if str(effective_nodes[nid].get("node_type", "")) == HCIRNodeType.SKILL.value:
                    post_skills[nid] = effective_nodes[nid]
            elif isinstance(existing, SkillNode):
                post_skills[nid] = existing.model_dump()
        for nid, ndata in effective_nodes.items():
            if (
                nid not in removed_ids
                and str(ndata.get("node_type", "")) == HCIRNodeType.SKILL.value
            ):
                post_skills[nid] = ndata

        # Identify operations removing, overwriting, or deactivating an ACTIVE SkillNode.
        superseded_targets: list[tuple[str, SkillNode]] = []
        superseded_ids: set[str] = set()
        in_place_updates: dict[str, SkillNode] = {}
        for op in transaction.operations:
            if op.op == TransactionOp.REMOVE_NODE and op.node_id:
                node = workspace.get_node(op.node_id)
                if isinstance(node, SkillNode) and op.node_id not in superseded_ids:
                    superseded_targets.append((op.node_id, node))
                    superseded_ids.add(op.node_id)
            elif op.op == TransactionOp.MODIFY_NODE and op.node_id and op.changes:
                node = workspace.get_node(op.node_id)
                if isinstance(node, SkillNode) and node.lifecycle == NodeLifecycle.ACTIVE:
                    eff = effective_nodes.get(op.node_id, {})
                    new_type = str(eff.get("node_type", HCIRNodeType.SKILL.value))
                    new_lc = eff.get("lifecycle", NodeLifecycle.ACTIVE.value)
                    if new_type != HCIRNodeType.SKILL.value or (
                        new_lc is not None and str(new_lc) != NodeLifecycle.ACTIVE.value
                    ):
                        if op.node_id not in superseded_ids:
                            superseded_targets.append((op.node_id, node))
                            superseded_ids.add(op.node_id)
                    else:
                        in_place_updates[op.node_id] = node
            elif op.op in (TransactionOp.UPSERT_NODE, TransactionOp.ADD_NODE) and op.node_data:
                nid = str(op.node_id or op.node_data.get("id") or "")
                if not nid:
                    continue
                node = workspace.get_node(nid)
                if isinstance(node, SkillNode):
                    eff = effective_nodes.get(nid, op.node_data)
                    new_type = str(eff.get("node_type", ""))
                    new_lc = str(eff.get("lifecycle", NodeLifecycle.ACTIVE.value))
                    if new_type != HCIRNodeType.SKILL.value or (
                        node.lifecycle == NodeLifecycle.ACTIVE
                        and new_lc != NodeLifecycle.ACTIVE.value
                    ):
                        if nid not in superseded_ids:
                            superseded_targets.append((nid, node))
                            superseded_ids.add(nid)
                    elif node.lifecycle == NodeLifecycle.ACTIVE:
                        in_place_updates[nid] = node

        def _reject(msg: str) -> bool:
            transaction.annotations.append(
                TransactionAnnotation(
                    author="ConstitutionalVerifier",
                    assertion=msg,
                    severity="critical",
                )
            )
            return False

        def _check_contract(
            tgt_old_id: str,
            tgt_node: SkillNode,
            tgt_repl_id: str,
            tgt_repl_data: dict[str, Any],
        ) -> bool:
            old_post = getattr(tgt_node, "postcondition_pattern", None) or {}
            repl_post = tgt_repl_data.get("postcondition_pattern")
            if isinstance(old_post, dict) and old_post:
                if not isinstance(repl_post, dict) or not repl_post:
                    return _reject(
                        f"Replacement skill '{tgt_repl_id}' clears or omits postcondition_pattern "
                        f"required by {tgt_old_id}"
                    )
                for contract_key in ("intent", "domain", "goal"):
                    if contract_key in old_post and old_post[contract_key] not in (None, ""):
                        if (
                            contract_key not in repl_post
                            or repl_post[contract_key] != old_post[contract_key]
                        ):
                            return _reject(
                                f"Replacement skill '{tgt_repl_id}' {contract_key} "
                                f"{repl_post.get(contract_key)!r} conflicts with or omits "
                                f"{tgt_old_id} {old_post[contract_key]!r}"
                            )
            old_req_params = {
                str(p.get("name", ""))
                for p in (getattr(tgt_node, "parameters", None) or [])
                if isinstance(p, dict) and p.get("name") and p.get("required", True)
            }
            repl_param_names = {
                str(p.get("name", ""))
                for p in (tgt_repl_data.get("parameters") or [])
                if isinstance(p, dict) and p.get("name")
            }
            if old_req_params and not old_req_params.issubset(repl_param_names):
                missing = sorted(old_req_params - repl_param_names)
                return _reject(
                    f"Replacement skill '{tgt_repl_id}' drops required parameter(s) "
                    f"{missing} from {tgt_old_id}"
                )
            old_name = str(getattr(tgt_node, "skill_name", "") or "").strip()
            repl_name = str(tgt_repl_data.get("skill_name", "") or "").strip()
            if getattr(tgt_node, "bytecode_stream", None):
                if not tgt_repl_data.get("bytecode_stream"):
                    return _reject(
                        f"Replacement skill '{tgt_repl_id}' drops executable bytecode_stream "
                        f"from '{tgt_old_id}'"
                    )
                if old_name and (not repl_name or old_name != repl_name):
                    return _reject(
                        f"Replacement skill '{tgt_repl_id}' ({repl_name!r}) does not match "
                        f"executable skill '{tgt_old_id}' ({old_name!r})"
                    )
            return True

        supersede_edges: dict[str, str] = {}
        for old_id, node in superseded_targets:
            repl_id: str | None = None
            if isinstance(supersedes, str) and supersedes.strip():
                repl_id = supersedes.strip()
            elif isinstance(supersedes, dict):
                raw_repl = supersedes.get(old_id)
                if isinstance(raw_repl, str) and raw_repl.strip():
                    repl_id = raw_repl.strip()

            if not repl_id:
                is_removal = any(
                    op.op == TransactionOp.REMOVE_NODE and op.node_id == old_id
                    for op in transaction.operations
                )
                # Explicit kernel policy: only kernel-signed system_scope=True grants
                # may perform break-glass non-removal archival without a replacement skill
                # (REMOVE_NODE and any transaction naming `supersedes` still require full checks).
                # Any orphaned callers/dependents are recorded as warnings for audit observability
                # and filtered out during SymbolicRulePlanner.hydrate_from_workspace().
                if supersedes_system_verified and not is_removal:
                    orphans: list[str] = []
                    for oid, odata in post_skills.items():
                        if (
                            oid == old_id
                            or str(odata.get("lifecycle", "")) != NodeLifecycle.ACTIVE.value
                        ):
                            continue
                        odeps = {str(d) for d in (odata.get("dependencies") or [])}
                        oprops = odata.get("properties") or {}
                        if isinstance(oprops, dict):

                            class _OrphanPropsProxy:
                                properties = oprops

                            odeps.update(skill_dependency_ids(_OrphanPropsProxy))
                        oraw = odata.get("bytecode_stream")
                        if isinstance(oraw, dict):
                            for ins in oraw.get("instructions") or []:
                                if (
                                    isinstance(ins, dict)
                                    and str(ins.get("opcode", "")).lower() == "call"
                                    and isinstance(ins.get("params"), dict)
                                    and ins["params"].get("skill_id") == old_id
                                ):
                                    odeps.add(old_id)
                        if old_id in odeps:
                            orphans.append(oid)
                    if orphans:
                        transaction.annotations.append(
                            TransactionAnnotation(
                                author="ConstitutionalVerifier",
                                assertion=(
                                    f"Privileged system archival of {old_id} without replacement "
                                    f"orphaned active skill(s): {sorted(orphans)}"
                                ),
                                severity="warning",
                            )
                        )
                    continue
                return _reject(
                    f"Persistent skill {old_id} may only be removed, overwritten, or deactivated "
                    "via supersedes (replacement SkillNode id in metadata)"
                )
            if repl_id == old_id:
                return _reject(f"Persistent skill {old_id} cannot supersede itself")
            if repl_id in removed_ids:
                return _reject(
                    f"Replacement skill '{repl_id}' for {old_id} was removed in the same transaction"
                )
            repl_data = effective_nodes.get(repl_id)
            if repl_data is None:
                existing_repl = workspace.get_node(repl_id)
                if existing_repl is not None:
                    repl_data = existing_repl.model_dump()
            if repl_data is None:
                return _reject(f"Replacement skill '{repl_id}' for {old_id} does not exist")
            if str(repl_data.get("node_type", "")) != HCIRNodeType.SKILL.value:
                return _reject(f"Replacement node '{repl_id}' for {old_id} is not a SkillNode")
            if str(repl_data.get("lifecycle", "")) != NodeLifecycle.ACTIVE.value:
                return _reject(
                    f"Replacement skill '{repl_id}' for {old_id} must be ACTIVE "
                    f"(got '{repl_data.get('lifecycle', '')}')"
                )

            old_tenant = node.scope.tenant_id
            repl_scope = repl_data.get("scope") or {}
            repl_tenant = (
                repl_scope.get("tenant_id")
                if isinstance(repl_scope, dict)
                else getattr(repl_scope, "tenant_id", None)
            )
            if old_tenant not in (None, "default", "system") and repl_tenant not in (
                None,
                "default",
                "system",
                old_tenant,
            ):
                return _reject(
                    f"Replacement skill '{repl_id}' tenant '{repl_tenant}' does not match '{old_tenant}'"
                )

            # Domain / contract compatibility checks unless cleared by a system grant.
            if not supersedes_system_verified:
                if not _check_contract(old_id, node, repl_id, repl_data):
                    return False

            # Check caller / dependency continuity in remaining ACTIVE persistent skills.
            for other_id, other_data in post_skills.items():
                if (
                    other_id == old_id
                    or str(other_data.get("lifecycle", "")) != NodeLifecycle.ACTIVE.value
                ):
                    continue
                other_props = other_data.get("properties") or {}
                deps = {str(d) for d in (other_data.get("dependencies") or [])}
                if isinstance(other_props, dict):

                    class _PropsProxy:
                        properties = other_props

                    deps.update(skill_dependency_ids(_PropsProxy))
                if old_id in deps:
                    return _reject(
                        f"Persistent skill {old_id} cannot be retired while active skill "
                        f"'{other_id}' still depends on it"
                    )
                raw_stream = other_data.get("bytecode_stream")
                if isinstance(raw_stream, dict):
                    for ins in raw_stream.get("instructions") or []:
                        if (
                            isinstance(ins, dict)
                            and str(ins.get("opcode", "")).lower() == "call"
                            and isinstance(ins.get("params"), dict)
                            and ins["params"].get("skill_id") == old_id
                        ):
                            return _reject(
                                f"Persistent skill {old_id} cannot be retired while active skill "
                                f"'{other_id}' directly CALLs skill_id={old_id!r}"
                            )

            supersede_edges[old_id] = repl_id

        # Reject cyclic or dangling supersedes chains in one transaction.
        for start_id in supersede_edges:
            seen: set[str] = {start_id}
            chain_id = supersede_edges[start_id]
            while chain_id in supersede_edges:
                if chain_id in seen:
                    return _reject(f"Cyclic supersedes chain involving '{chain_id}'")
                seen.add(chain_id)
                chain_id = supersede_edges[chain_id]
            if chain_id in removed_ids or chain_id not in post_skills:
                return _reject(f"Supersedes chain target '{chain_id}' is removed or inactive")

        # Validate in-place UPSERT_NODE / ADD_NODE / MODIFY_NODE contract preservation.
        if not supersedes_system_verified:
            for upd_id, orig_node in in_place_updates.items():
                if upd_id in removed_ids or upd_id in superseded_ids:
                    continue
                eff_data = effective_nodes.get(upd_id)
                if eff_data is not None and not _check_contract(
                    upd_id, orig_node, upd_id, eff_data
                ):
                    return False
        return True


# Backward and architectural compatibility alias
ConstitutionalTransactionVerifier = ConstitutionalVerifier
