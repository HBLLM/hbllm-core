"""HCIR Interpreter — ISA v2 register-unification bytecode virtual machine."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import threading
import time
from collections.abc import Callable, Coroutine, Iterator, Mapping
from dataclasses import replace as dc_replace
from typing import Any, Literal, cast

from hbllm.hcir.abi import ExecutionMetrics, ExecutionResult
from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import CognitiveCategory, HCIRNodeType, NodeLifecycle
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.nodes import (
    compute_executable_skill_closure,
    skill_dependency_ids,
    skill_revision,
)
from hbllm.hcir.query import GraphQuery
from hbllm.hcir.receipt import ExecutionReceiptLookup
from hbllm.hcir.registers import (
    REGISTER_NAMES,
    CallFrame,
    CallStack,
    RegisterFile,
    VMRuntimeError,
    is_register_ref,
    is_symbolic_var,
    normalize_var_name,
    resolve_operands,
)
from hbllm.hcir.snn.associative_index import SpikingAssociativeIndex
from hbllm.hcir.stores import EventType
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionAnnotation,
    TransactionOp,
    TransactionOperation,
)
from hbllm.hcir.unification import (
    has_fuzzy_constraints,
    unify_dicts,
    unify_pattern,
    unify_pattern_graded,
)
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)
SyscallHandler = Callable[
    [Instruction, HCIRWorkspaceState, KernelServices], Coroutine[Any, Any, dict[str, Any]]
]
StepHook = Callable[[int, Instruction, dict[str, Any], CallFrame, HCIRWorkspaceState], bool | None]


class SyscallAllowlist:
    """Enforces Layer-0 hardware/sandboxed boundaries on `Opcode.EXECUTE`."""

    ALLOWED_PREFIXES: tuple[str, ...] = tuple(
        "motor. sensor. math. tool.sandboxed. web.sandboxed. memory. world.".split()
    )
    ALLOWED_EXACT: frozenset[str] = frozenset()
    DEPRECATED_PREFIXES: tuple[str, ...] = tuple(
        "planning. reasoning. learning. simulation. spatial. motor_".split()
    )
    DEPRECATED_EXACT: frozenset[str] = frozenset(
        "causal_analysis content_generation content_modification planning simulation skill_extraction world_prediction".split()
    )

    def __init__(self, *, strict: bool = True, extra_allowed: set[str] | None = None) -> None:
        self.strict = strict
        self.extra_allowed = set(extra_allowed or ())

    def classify(self, capability: str) -> Literal["allowed", "deprecated", "rejected"]:
        """Classify *capability* into allowed Layer-0 syscall, deprecated macro, or rejected."""
        if not capability:
            return "rejected"
        if (
            capability in self.extra_allowed
            or capability in self.ALLOWED_EXACT
            or capability.startswith(self.ALLOWED_PREFIXES)
        ):
            return "allowed"
        if capability in self.DEPRECATED_EXACT or capability.startswith(self.DEPRECATED_PREFIXES):
            return "rejected" if self.strict else "deprecated"
        return "rejected"


class SyscallDispatcher:
    """Maps the 12 ISA v2 opcodes to async syscall handlers."""

    def __init__(self) -> None:
        self._handlers: dict[Opcode, SyscallHandler] = {}
        self._register_defaults()

    def register(self, opcode: Opcode, handler: SyscallHandler) -> None:
        """Register a syscall handler for an opcode."""
        self._handlers[opcode] = handler

    async def dispatch(
        self, instruction: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
    ) -> dict[str, Any]:
        """Dispatch an instruction to its syscall handler."""
        handler = self._handlers.get(instruction.opcode)
        if handler is None:
            raise ValueError(f"No syscall handler for opcode: {instruction.opcode}")
        return await handler(instruction, workspace, services)

    def _register_defaults(self) -> None:
        """Register all 12 ISA v2 opcode handlers."""
        defaults = {
            Opcode.ASSERT: sys_assert,
            Opcode.RETRACT: sys_retract,
            Opcode.QUERY: sys_query,
            Opcode.EXECUTE: sys_execute,
            Opcode.WAIT: sys_wait,
            Opcode.FORK: sys_fork,
            Opcode.MERGE: sys_merge,
            Opcode.ROLLBACK: sys_rollback,
            Opcode.UNIFY: sys_unify,
            Opcode.BRANCH: sys_branch,
            Opcode.CALL: sys_call,
            Opcode.RETURN: sys_return,
        }
        for op, fn in defaults.items():
            self.register(op, fn)


def _commit_with_vm_authority(
    tx: HCIRTransaction,
    workspace: HCIRWorkspaceState,
    services: KernelServices,
    *,
    capability_name: str,
) -> HCIRTransaction:
    """Commit VM transaction with a single-use transaction-bound envelope when registry exists."""
    reg = getattr(services, "commit_authority_registry", None)
    if reg is None:
        tm = services.transaction_manager
        reg = getattr(tm, "_authority_registry", None)
    if reg is None:
        return services.transaction_manager.commit(tx)
    from hbllm.hcir.context import HCIRExecutionContext
    from hbllm.hcir.kernel.transaction_envelope import CognitiveAuthorityChain
    from hbllm.hcir.types import Scope

    eff_tenant = (workspace.tenant_id or tx.tenant_id or "default").strip() or "default"
    actor = str(tx.author or "interpreter").strip() or "interpreter"
    exec_ctx = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id=eff_tenant, user_id=actor),
        metadata={"principal_id": actor},
    )
    chain = CognitiveAuthorityChain(
        requestor=actor,
        tenant=eff_tenant,
        executive="HCIRInterpreter",
        capability=capability_name,
    )
    envelope = reg.issue_envelope(
        exec_ctx,
        authority_chain=chain,
        capability_name=capability_name,
        transaction=tx,
        workspace=workspace,
        authority_scope="transaction",
    )
    return services.transaction_manager.commit(tx, context=envelope)


async def sys_assert(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """ASSERT: inject a node or edge into the workspace."""
    node_data, edge_data = ins.params.get("node_data"), ins.params.get("edge_data")
    author = str(ins.params.get("author", "interpreter"))
    eff_tenant = workspace.tenant_id
    if node_data:
        node_id = node_data.get("id")
        op = (
            TransactionOp.UPSERT_NODE
            if (node_id and workspace.graph.has_node(node_id))
            else TransactionOp.ADD_NODE
        )
        tx = HCIRTransaction(
            author=author,
            tenant_id=eff_tenant,
            operations=[TransactionOperation(op=op, node_id=node_id, node_data=node_data)],
        )
        result = _commit_with_vm_authority(tx, workspace, services, capability_name="vm.assert")
        cid = node_id or (tx.operations[0].node_id if tx.operations else None)
        return {"committed": result.is_committed, "tx_id": result.id, "node_id": cid}
    if edge_data:
        edge_id = edge_data.get("id")
        tx = HCIRTransaction(
            author=author,
            tenant_id=eff_tenant,
            operations=[
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE, edge_id=edge_id, edge_data=edge_data
                )
            ],
        )
        result = _commit_with_vm_authority(tx, workspace, services, capability_name="vm.assert")
        return {"committed": result.is_committed, "tx_id": result.id, "edge_id": edge_id}
    return {"error": "ASSERT requires 'node_data' or 'edge_data'"}


async def sys_retract(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """RETRACT: remove a node or edge from the workspace."""
    node_id, edge_id = ins.params.get("node_id"), ins.params.get("edge_id")
    ops = []
    if node_id:
        ops.append(TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=node_id))
    if edge_id:
        ops.append(TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=edge_id))
    if not ops:
        return {"error": "RETRACT requires 'node_id' or 'edge_id'"}
    eff_tenant = workspace.tenant_id
    tx = HCIRTransaction(
        author=str(ins.params.get("author", "interpreter")),
        tenant_id=eff_tenant,
        operations=ops,
    )
    result = _commit_with_vm_authority(tx, workspace, services, capability_name="vm.retract")
    return {"committed": result.is_committed, "tx_id": result.id}


async def sys_query(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """QUERY: retrieve nodes matching structural constraints."""
    if "edge_projection" in ins.params:
        from hbllm.hcir.edge_projection import project_endpoints

        anchors = ins.params["anchors"]
        matches = project_endpoints(
            workspace.graph,
            [anchors] if isinstance(anchors, str) else anchors,
            ins.params,
            workspace.tenant_id,
        )
        return {"matches": matches, "total": len(matches)}
    query = GraphQuery(
        node_type=HCIRNodeType(ins.params["node_type"]) if ins.params.get("node_type") else None,
        category=CognitiveCategory(ins.params["category"]) if ins.params.get("category") else None,
        lifecycle=NodeLifecycle(ins.params["lifecycle"]) if ins.params.get("lifecycle") else None,
        scope_tenant=(
            # A tenant-bound workspace cannot be queried outside its own scope.
            workspace.tenant_id if workspace.tenant_id else ins.params.get("scope_tenant")
        ),
        text_contains=ins.params.get("text_contains"),
        min_confidence=ins.params.get("min_confidence"),
        limit=ins.params.get("limit", 100),
    )
    res = workspace.query(query)
    return {
        "matches": [n.model_dump() for n in res.nodes],
        "total": res.total_matches,
        "truncated": res.truncated,
    }


async def sys_execute(
    ins: Instruction,
    workspace: HCIRWorkspaceState,
    services: KernelServices,
    *,
    allowlist: SyscallAllowlist | None = None,
) -> dict[str, Any]:
    """EXECUTE: dispatch a capability through CapabilityResolver gated by SyscallAllowlist."""
    capability, exec_params = str(ins.params.get("capability", "")), ins.params.get("params", {})
    policy = allowlist or SyscallAllowlist(strict=True)
    verdict = policy.classify(capability)
    if verdict != "allowed" and policy.strict:
        return {
            "error": f"Capability '{capability}' rejected by SyscallAllowlist",
            "blocked_by_allowlist": True,
        }

    executor = await services.capability_resolver.resolve(capability)
    if executor is None:
        out: dict[str, Any] = {
            "error": (
                f"Capability '{capability}' rejected by SyscallAllowlist"
                if verdict == "rejected"
                else f"No executor for capability: {capability}"
            )
        }
        if verdict == "rejected":
            out["blocked_by_allowlist"] = True
        return out
    if verdict != "allowed":
        logger.warning(
            "Deprecated/non-Layer-0 EXECUTE capability '%s'; migrate to ISA v2 bytecode", capability
        )
    try:
        result = await services.capability_resolver.resolve_and_execute(capability, exec_params)
        if isinstance(result, dict) and "error" in result and "result" not in result:
            return {"error": str(result["error"]), "capability": capability}
        payload: dict[str, Any] = {"result": result, "capability": capability}
        if verdict != "allowed":
            payload["deprecated_capability"] = True
        return payload
    except Exception as exc:
        return {"error": str(exc)}


async def sys_wait(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """WAIT: block execution until a condition resolves or event fires."""
    event_type = ins.params.get("event_type") or ins.params.get("event")
    timeout_ms = ins.params.get("timeout_ms", 1000)
    if event_type and hasattr(services, "event_bus") and services.event_bus is not None:
        try:
            evt = await services.event_bus.wait_for(event_type=event_type, timeout_ms=timeout_ms)
            return {
                "waited": True,
                "event": evt.to_dict() if hasattr(evt, "to_dict") else str(evt),
                "resolved": True,
            }
        except TimeoutError:
            return {"waited": True, "event_type": event_type, "resolved": False, "timeout": True}
        except Exception as exc:
            return {"waited": True, "event_type": event_type, "resolved": False, "error": str(exc)}

    pattern = ins.params.get("pattern")
    if pattern is not None:
        deadline = time.monotonic() + (float(timeout_ms) / 1000.0)
        bus = getattr(services, "event_bus", None)
        while True:
            matches = unify_pattern(workspace.graph, pattern, limit=32)
            matches = _filter_matches_by_tenant(matches, workspace, workspace.graph)
            if matches:
                matches = matches[:1]
                return {
                    "waited": True,
                    "resolved": True,
                    "matches": matches,
                    "bindings": matches[0],
                }
            remaining_ms = int((deadline - time.monotonic()) * 1000)
            if remaining_ms <= 0 or bus is None:
                return {
                    "waited": True,
                    "resolved": False,
                    "timeout": remaining_ms <= 0,
                    "pattern": pattern,
                }
            try:
                await bus.wait_for(event_type="transaction.committed", timeout_ms=remaining_ms)
            except TimeoutError:
                return {"waited": True, "resolved": False, "timeout": True, "pattern": pattern}
            except Exception as exc:
                return {"waited": True, "resolved": False, "error": str(exc), "pattern": pattern}

    condition = ins.params.get("condition", "")
    if condition:
        try:
            node_type = HCIRNodeType(condition)
        except ValueError:
            node_type = None
        if node_type is not None:
            resolved = workspace.query(GraphQuery(node_type=node_type, limit=1)).total_matches > 0
            return {"waited": True, "condition": condition, "resolved": resolved}
    return {
        "waited": False,
        "condition": condition,
        "resolved": False,
        "error": "WAIT requires 'event_type' or a resolvable 'condition'",
    }


async def sys_fork(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """FORK: create a simulation branch."""
    branch_name = ins.params.get("branch_name", "simulation")
    try:
        workspace.fork(branch_name)
        workspace.snapshot_manager.record_kernel_event(
            EventType.SIMULATION_STARTED, {"branch": branch_name}
        )
        return {"forked": True, "branch": branch_name}
    except ValueError as exc:
        return {"error": str(exc)}


async def sys_merge(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """MERGE: commit simulated modifications back to the parent branch transactionally."""
    branch_name = ins.params.get("branch_name", "simulation")
    if workspace.get_branch(branch_name) is None:
        return {"error": f"Branch '{branch_name}' not found"}
    ops = workspace.diff_branch(branch_name)
    author = str(ins.params.get("author", "merge")).strip() or "merge"
    env = None
    reg = getattr(services, "commit_authority_registry", None) or getattr(
        services.transaction_manager, "_authority_registry", None
    )
    if reg is not None and ops:
        from hbllm.hcir.context import HCIRExecutionContext
        from hbllm.hcir.kernel.transaction_envelope import CognitiveAuthorityChain
        from hbllm.hcir.types import Scope

        eff_tenant = (workspace.tenant_id or "default").strip() or "default"
        tx_probe = HCIRTransaction(
            author=author,
            tenant_id=workspace.tenant_id,
            operations=ops,
            metadata={"merge_branch": branch_name},
        )
        env = reg.issue_envelope(
            HCIRExecutionContext(
                tenant_scope=Scope(tenant_id=eff_tenant, user_id=author or "merge"),
                metadata={"principal_id": author or "merge"},
            ),
            authority_chain=CognitiveAuthorityChain(
                requestor=author or "merge",
                tenant=eff_tenant,
                executive="HCIRInterpreter",
                capability="vm.merge",
            ),
            capability_name="vm.merge",
            transaction=tx_probe,
            workspace=workspace,
            authority_scope="transaction",
        )
    merged, tx_id = workspace.merge_branch_with_result(
        branch_name,
        transaction_manager=services.transaction_manager,
        author=author,
        context=env,
    )
    if not merged:
        return {
            "error": f"Merge of branch '{branch_name}' rejected by transaction pipeline",
            "branch": branch_name,
            "merged_count": 0,
            "committed": False,
            "tx_id": tx_id,
        }
    workspace.snapshot_manager.record_kernel_event(
        EventType.SIMULATION_FINISHED, {"branch": branch_name, "merged_count": len(ops)}
    )
    return {
        "merged": True,
        "branch": branch_name,
        "merged_count": len(ops),
        "committed": True,
        "tx_id": tx_id,
    }


async def sys_rollback(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """ROLLBACK: drop a simulation branch or fail-closed restore to a prior snapshot."""
    target_version, branch_name = ins.params.get("target_version"), ins.params.get("branch_name")
    if target_version is None and branch_name:
        if workspace.get_branch(str(branch_name)) is None:
            return {"rolled_back": False, "error": f"Branch '{branch_name}' not found"}
        workspace.drop_branch(str(branch_name))
        return {
            "rolled_back": True,
            "branch_dropped": str(branch_name),
            "state_matches_snapshot": True,
        }
    if target_version is None:
        return {
            "rolled_back": False,
            "error": "ROLLBACK requires 'target_version' or 'branch_name'",
        }
    snapshot = workspace.snapshot_manager.get_snapshot(target_version)
    if snapshot is None:
        return {"rolled_back": False, "error": f"Snapshot version {target_version} not found"}

    reverted = services.transaction_manager.rollback_to_version(
        target_version, reason=ins.params.get("reason", "isa_rollback")
    )
    restored_hash = workspace.graph.content_hash()
    matches_snapshot = restored_hash == snapshot.content_hash
    if not matches_snapshot:
        # Fail closed: revert the restore transaction(s) via their own undo
        # logs so the workspace is left in its pre-rollback state.
        for restore_tx in reverted:
            services.transaction_manager.rollback(
                restore_tx.id, reason="rollback_integrity_failure"
            )
        restored_hash = workspace.graph.content_hash()
        matches_snapshot = restored_hash == snapshot.content_hash
        if not matches_snapshot:
            mark_q = getattr(services.transaction_manager, "mark_quarantined", None)
            if callable(mark_q):
                mark_q(
                    f"Rollback integrity failure at version {target_version}: "
                    f"restored hash {restored_hash} != snapshot hash {snapshot.content_hash}"
                )
    out = {
        "rolled_back": matches_snapshot,
        "target_version": target_version,
        "transactions_reverted": len(reverted),
        "rollback_tx_ids": [tx.id for tx in reverted],
        "state_matches_snapshot": matches_snapshot,
    }
    if not matches_snapshot:
        err = (
            f"Rollback integrity failure at version {target_version}: "
            f"restored hash {restored_hash} != snapshot hash {snapshot.content_hash}"
        )
        logger.error(err)
        out["error"] = err
    return out


def _has_fuzzy_unify(pattern: Any, params: Mapping[str, Any], default_fuzzy: bool = False) -> bool:
    if "fuzzy" in params:
        return bool(params["fuzzy"])
    if (
        default_fuzzy
        or params.get("profile_id") is not None
        or params.get("min_degree") is not None
    ):
        return True
    return isinstance(pattern, Mapping) and has_fuzzy_constraints(pattern)


def _node_visible_for_tenant(node: Any, tenant: str | None) -> bool:
    # Enforce lifecycle tombstones alongside tenant isolation
    lc = getattr(node, "lifecycle", None)
    lc_val = str(getattr(lc, "value", lc) or "").strip().lower()
    if lc_val in ("forgotten", "archived", "superseded"):
        return False
    props = getattr(node, "properties", None)
    if isinstance(props, dict) and (
        props.get("forgotten") or props.get("superseded") or props.get("superseded_by")
    ):
        return False
    if not tenant:
        return True
    scope = getattr(node, "scope", None)
    owner = getattr(scope, "tenant_id", None) or "default"
    sec = getattr(scope, "security_level", None)
    sec_val = str(getattr(sec, "value", sec) or "").lower()
    return sec_val == "system" or owner in (tenant, "default")


def _filter_matches_by_tenant(
    matches: list[dict[str, Any]], workspace: HCIRWorkspaceState, target: Any
) -> list[dict[str, Any]]:
    tenant = workspace.tenant_id
    if not tenant or not hasattr(target, "get_node"):
        return matches
    filtered: list[dict[str, Any]] = []
    for m in matches:
        ok = True
        for val in m.values():
            if isinstance(val, str) and not val.startswith("__"):
                node = target.get_node(val)
                if node is not None and not _node_visible_for_tenant(node, tenant):
                    ok = False
                    break
        if ok:
            filtered.append(m)
    return filtered


async def sys_unify(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """UNIFY: match a GraphPattern against workspace graph or explicit source."""
    pattern = ins.params.get("pattern")
    if pattern is None:
        return {"error": "UNIFY requires 'pattern'"}
    target = workspace.graph if ins.params.get("source") is None else ins.params.get("source")
    limit = int(ins.params.get("limit", 32))
    default_fuzzy = bool(services.extensions.get("enable_fuzzy_reasoning", False))
    if _has_fuzzy_unify(pattern, ins.params, default_fuzzy=default_fuzzy):
        profile_id = str(ins.params.get("profile_id", "product"))
        min_degree = float(ins.params.get("min_degree", 0.0))
        graded = unify_pattern_graded(
            target,
            pattern,
            profile_id=profile_id,
            min_degree=min_degree,
            limit=limit,
        )
        if workspace.tenant_id and hasattr(target, "get_node"):
            graded = [
                m
                for m in graded
                if _filter_matches_by_tenant([dict(m.bindings)], workspace, target)
            ]
        matches = [
            {
                **m.bindings,
                "__semantic_degree__": m.semantic_degree,
                "__profile_id__": m.profile_id.value,
            }
            for m in graded
        ]
        top_deg = graded[0].semantic_degree if graded else 0.0
        return {
            "matched": bool(matches),
            "matches": matches,
            "count": len(matches),
            "bindings": matches[0] if matches else {},
            "semantic_degree": top_deg,
            "profile_id": profile_id,
            "graded_matches": [m.model_dump() for m in graded],
        }
    matches = _filter_matches_by_tenant(
        unify_pattern(target, pattern, limit=limit), workspace, target
    )
    return {
        "matched": bool(matches),
        "matches": matches,
        "count": len(matches),
        "bindings": matches[0] if matches else {},
    }


async def sys_branch(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """BRANCH: control-flow handler for SyscallDispatcher parity."""
    return {
        "branched": False,
        "target_label": ins.params.get("target_label"),
        "target_pc": ins.params.get("target_pc"),
    }


async def sys_call(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """CALL: control-flow handler for SyscallDispatcher parity."""
    return {
        "called": False,
        "skill_id": ins.params.get("skill_id"),
        "goal_pattern": ins.params.get("goal_pattern"),
    }


async def sys_return(
    ins: Instruction, workspace: HCIRWorkspaceState, services: KernelServices
) -> dict[str, Any]:
    """RETURN: control-flow handler for SyscallDispatcher parity."""
    return {"returned": True, "yield": ins.params.get("yield", ins.params.get("value"))}


def _is_empty_val(val: Any) -> bool:
    if val in (None, False, [], {}, ""):
        return True
    if isinstance(val, Mapping) and "matched" in val:
        return not bool(val["matched"])
    return isinstance(val, Mapping) and "total" in val and int(val["total"]) == 0


def _eval_branch_condition(params: Mapping[str, Any], frame: CallFrame, last_result: Any) -> bool:
    cond = str(params.get("condition", "unconditional"))
    if cond == "unconditional":
        return True
    reg, var = params.get("register"), params.get("var")
    if isinstance(reg, str) and reg in REGISTER_NAMES:
        is_bound = frame.registers.is_bound(reg)
        probe = frame.registers.get(reg) if is_bound else None
    elif isinstance(var, str) and var:
        vname = normalize_var_name(var)
        is_bound, probe = vname in frame.bindings, frame.bindings.get(vname)
    else:
        is_bound, probe = last_result is not None, last_result

    if cond == "if_empty":
        return (not is_bound) or _is_empty_val(probe)
    if cond in ("if_not_empty", "if_true"):
        return is_bound and not _is_empty_val(probe)
    if cond == "if_false":
        return (not is_bound) or not bool(probe)
    if cond == "if_equals":
        return probe == params.get("value")
    if cond == "if_not_equals":
        return probe != params.get("value")

    num = probe
    if isinstance(probe, Mapping):
        if cond == "if_confidence_lt":
            num = probe.get("confidence", probe.get("uncertainty", {}).get("confidence"))
        elif cond == "if_surprise_gt":
            num = probe.get("surprise", probe.get("prediction_error"))
        elif cond in ("if_degree_gte", "if_degree_lt"):
            num = probe.get(
                "degree",
                probe.get("semantic_degree", probe.get("__semantic_degree__")),
            )
    threshold = float(params.get("threshold", params.get("value", 0.0)))
    if num is None or isinstance(num, bool):
        return False
    try:
        fval = float(num)
    except (TypeError, ValueError):
        return False
    ops = {
        "if_lt": fval < threshold,
        "if_confidence_lt": fval < threshold,
        "if_lte": fval <= threshold,
        "if_gt": fval > threshold,
        "if_surprise_gt": fval > threshold,
        "if_gte": fval >= threshold,
        "if_degree_gte": fval >= threshold,
        "if_degree_lt": fval < threshold,
    }
    return ops.get(cond, False)


_FAILURE_CAPABILITY_STATUSES: frozenset[str] = frozenset(
    {"failed", "error", "unavailable", "cancelled", "rejected", "timeout", "denied", "unknown"}
)


def _capability_failure_reason(result: Mapping[str, Any] | None) -> str | None:
    """Return a failure reason string if an EXECUTE result payload indicates failure."""
    if result is None:
        return "no capability result returned"
    if "error" in result and result["error"] is not None:
        return str(result["error"])
    inner = result.get("result")
    if isinstance(inner, Mapping):
        if "error" in inner and inner["error"]:
            return str(inner["error"])
        if inner.get("ok") is False:
            return str(inner.get("reason") or inner.get("message") or "ok=False")
        raw_status = str(inner.get("status", "") or "").strip().lower()
        if raw_status in _FAILURE_CAPABILITY_STATUSES:
            return str(inner.get("reason") or f"status={raw_status}")
    return None


def _bind_output(frame: CallFrame, bind_spec: Any, value: Any) -> None:
    if not bind_spec:
        return
    if isinstance(bind_spec, str):
        if bind_spec in REGISTER_NAMES:
            frame.registers.set(bind_spec, value)
        elif is_symbolic_var(bind_spec):
            frame.bindings[normalize_var_name(bind_spec)] = value
    elif isinstance(bind_spec, Mapping) and isinstance(value, Mapping):
        for src_key, dst_slot in bind_spec.items():
            if src_key in value and isinstance(dst_slot, str) and dst_slot in REGISTER_NAMES:
                frame.registers.set(dst_slot, value[src_key])


class _ExecutionCommitFence:
    """Commit-authority fence that cancels before commit and records own TX IDs at commit boundary."""

    def __init__(
        self,
        delegate: TransactionManager,
        own_committed_tx_ids: list[str],
        cancel_event: threading.Event | None,
    ) -> None:
        self._delegate = delegate
        self._own_committed_tx_ids = own_committed_tx_ids
        self._cancel_event = cancel_event

    def commit(
        self,
        transaction: HCIRTransaction,
        context: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> HCIRTransaction:
        if self._cancel_event is not None and self._cancel_event.is_set():
            raise VMRuntimeError("VM execution fenced by cancellation token before commit")
        res = self._delegate.commit(transaction, context=context, *args, **kwargs)
        if getattr(res, "is_committed", False) and res.id not in self._own_committed_tx_ids:
            self._own_committed_tx_ids.append(res.id)
        return res

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)


class HCIRInterpreter:
    """Register-unification virtual machine for HCIR ISA v2 instruction streams."""

    def __init__(
        self,
        workspace: HCIRWorkspaceState,
        services: KernelServices,
        dispatcher: SyscallDispatcher | None = None,
        *,
        max_call_depth: int = 16,
        max_fuel: int = 1024,
        syscall_allowlist: SyscallAllowlist | None = None,
        enable_fuzzy_reasoning: bool | None = None,
    ) -> None:
        self._workspace = workspace
        self._services = services
        self._dispatcher = dispatcher or SyscallDispatcher()
        self._max_call_depth = max_call_depth
        self._max_fuel = max_fuel
        self._allowlist = syscall_allowlist or SyscallAllowlist(strict=True)
        self._enable_fuzzy_reasoning = (
            bool(services.extensions.get("enable_fuzzy_reasoning", False))
            if enable_fuzzy_reasoning is None
            else bool(enable_fuzzy_reasoning)
        )
        self._branch_tx_managers: dict[str, TransactionManager] = {}
        # B7: per-workspace executable-node index, invalidated by workspace version.
        self._exec_node_index: dict[int, tuple[int, list[Any]]] = {}
        self._callable_closure_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._receipt_ledger = services.receipt_ledger
        self._skill_assoc_index: dict[tuple[Any, ...], SpikingAssociativeIndex] = {}

    @property
    def receipt_lookup(self) -> ExecutionReceiptLookup:
        """Read-only authority view of kernel-issued execution receipts."""
        return self._receipt_ledger.as_read_only()

    @property
    def issued_receipt_digests(self) -> Mapping[str, str]:
        """Read-only digest mapping view of kernel-issued receipts."""
        return self._receipt_ledger.digests_view

    def _target_context(
        self, ins: Instruction, frame: CallFrame
    ) -> tuple[HCIRWorkspaceState, KernelServices, str | None]:
        if ins.opcode in (Opcode.FORK, Opcode.MERGE, Opcode.ROLLBACK):
            return self._workspace, self._services, None
        branch_name = ins.params.get("branch_name") or frame.branch_name
        if not branch_name:
            return self._workspace, self._services, None
        branch_ws = self._workspace.get_branch(str(branch_name))
        if branch_ws is None:
            return self._workspace, self._services, f"Branch '{branch_name}' not found"
        key = str(branch_name)
        tx_mgr = self._branch_tx_managers.get(key)
        if tx_mgr is None or tx_mgr.workspace is not branch_ws:
            # Rebuilt branches (merge/rollback + re-fork) get a fresh manager
            # spawned from the workspace's commit authority.
            tx_mgr = branch_ws.transaction_manager
        self._branch_tx_managers[key] = tx_mgr
        return (
            branch_ws,
            dc_replace(self._services, workspace=branch_ws, transaction_manager=tx_mgr),
            None,
        )

    def _candidate_workspaces(self, active_ws: HCIRWorkspaceState) -> list[HCIRWorkspaceState]:
        candidates: list[HCIRWorkspaceState] = [active_ws]
        tiered = self._services.tiered_workspace
        if tiered is not None:
            candidates.append(tiered.working_state)
            candidates.extend(frame.workspace for frame in tiered.working.active_frames)
            candidates.extend([tiered.brain, tiered.persistent, tiered.meta])
        seen: set[int] = set()
        ordered: list[HCIRWorkspaceState] = []
        for ws in candidates:
            if id(ws) not in seen:
                seen.add(id(ws))
                ordered.append(ws)
        return ordered

    def _executable_nodes(self, ws: HCIRWorkspaceState) -> list[Any]:
        """Cached executable-node index per workspace, keyed by graph version."""
        ver = ws.current_version
        cached = self._exec_node_index.get(id(ws))
        if cached is not None and cached[0] == ver:
            return cached[1]
        tenant = ws.tenant_id
        nodes: list[Any] = []
        for node in ws.graph.nodes.values():
            if getattr(node, "bytecode_stream", None) is None:
                continue
            if tenant:
                scope = getattr(node, "scope", None)
                owner = getattr(scope, "tenant_id", None) or "default"
                is_system = str(getattr(scope, "security_level", "")) == "system"
                if not is_system and owner not in (tenant, "default"):
                    continue
            nodes.append(node)
        self._exec_node_index[id(ws)] = (ver, nodes)
        return nodes

    def _iter_executable_nodes(self, workspaces: list[HCIRWorkspaceState]) -> Iterator[Any]:
        for ws in workspaces:
            yield from self._executable_nodes(ws)

    @staticmethod
    def _skill_rank_key(node: Any) -> tuple[float, int, str]:
        return (
            -float(getattr(node, "reliability_mean", 0.5)),
            -int(getattr(node, "invocation_count", 0)),
            str(node.id),
        )

    def _resolved_callable_map(
        self, workspaces: list[HCIRWorkspaceState], tenant: str | None
    ) -> dict[str, Any]:
        """Compute dependency-closed executable callables across workspace tiers."""
        cache_key = (tenant, tuple((id(ws), ws.current_version) for ws in workspaces))
        cached = self._callable_closure_cache.get(cache_key)
        if cached is not None:
            return cached
        winners: dict[str, tuple[tuple[float, int, int], Any]] = {}
        for ws_rank, ws in enumerate(workspaces):
            for node in ws.graph.nodes.values():
                if not _node_visible_for_tenant(node, tenant):
                    continue
                prov = getattr(node, "provenance", None)
                ts = float(getattr(prov, "timestamp", 0.0) or 0.0)
                prec = (ts, skill_revision(node), -ws_rank)
                prev = winners.get(node.id)
                if prev is None or prec >= prev[0]:
                    winners[node.id] = (prec, node)

        archived_ids: set[str] = set()
        exec_candidates: dict[str, Any] = {}
        for nid, (_, node) in winners.items():
            lc = getattr(node, "lifecycle", None)
            if lc in (NodeLifecycle.ARCHIVED, NodeLifecycle.FORGOTTEN, NodeLifecycle.OBSERVED):
                archived_ids.add(nid)
                continue
            if getattr(node, "bytecode_stream", None) is not None:
                exec_candidates[nid] = node

        builtin_l1_ids = {
            dep
            for node in exec_candidates.values()
            for dep in skill_dependency_ids(node)
            if dep.startswith("skill_plan_l1_") and dep not in archived_ids
        }
        closed, _ = compute_executable_skill_closure(
            exec_candidates,
            builtin_ids=builtin_l1_ids,
            archived_ids=archived_ids,
        )
        if len(self._callable_closure_cache) >= 64:
            self._callable_closure_cache.clear()
        self._callable_closure_cache[cache_key] = closed
        return closed

    def _resolve_callable(
        self, params: Mapping[str, Any], active_ws: HCIRWorkspaceState, frame: CallFrame
    ) -> tuple[Any | None, dict[str, Any]]:
        workspaces = self._candidate_workspaces(active_ws)
        valid_callables = self._resolved_callable_map(workspaces, active_ws.tenant_id)
        if skill_id := params.get("skill_id"):
            node = valid_callables.get(str(skill_id))
            return (node, {}) if node is not None else (None, {})
        if skill_name := params.get("skill_name"):
            target_name = str(skill_name)
            matches = [
                n
                for n in valid_callables.values()
                if target_name
                in {
                    getattr(n, "name", ""),
                    getattr(n, "skill_name", ""),
                    getattr(n, "procedure_name", ""),
                }
            ]
            if matches:
                matches.sort(key=self._skill_rank_key)
                return matches[0], {}
            return None, {}
        goal_pattern = params.get("goal_pattern")
        if isinstance(goal_pattern, Mapping):
            use_fuzzy = bool(params.get("fuzzy", self._enable_fuzzy_reasoning))
            profile_id = str(params.get("profile_id", "product"))
            min_deg = float(params.get("min_degree", 0.01))
            exec_nodes = list(valid_callables.values())
            candidate_nodes: list[Any] = exec_nodes
            fallback_nodes: list[Any] = []
            if len(exec_nodes) >= 24:
                cache_key: tuple[Any, ...] = (
                    id(active_ws),
                    active_ws.tenant_id,
                    tuple((id(ws), ws.current_version) for ws in workspaces),
                )
                assoc = self._skill_assoc_index.get(cache_key)
                if assoc is None or assoc.size != len(exec_nodes):
                    assoc = SpikingAssociativeIndex()
                    assoc.build(exec_nodes)
                    if len(self._skill_assoc_index) >= 32:
                        self._skill_assoc_index.clear()
                    self._skill_assoc_index[cache_key] = assoc
                top_k = max(24, int(params.get("assoc_top_k", 32)))
                pre_ids = {nid for nid, _ in assoc.retrieve(goal_pattern, top_k=top_k)}
                if pre_ids:
                    candidate_nodes = [n for n in exec_nodes if str(n.id) in pre_ids]
                    fallback_nodes = [n for n in exec_nodes if str(n.id) not in pre_ids]

            def _rank_candidates(
                nodes_pool: list[Any],
            ) -> list[tuple[tuple[float, float, int, str], Any, dict[str, Any]]]:
                ranked_local: list[tuple[tuple[float, float, int, str], Any, dict[str, Any]]] = []
                for node in nodes_pool:
                    post = getattr(node, "postcondition_pattern", None)
                    if not isinstance(post, Mapping):
                        continue
                    goal_b = unify_dicts(post, goal_pattern, registers=frame.registers)
                    if goal_b is None:
                        continue
                    sem_deg = 1.0
                    if isinstance(pre := getattr(node, "precondition_pattern", None), Mapping):
                        if pre and not (
                            set(pre.keys()) <= {"symbolic_expr", "capabilities", "signature"}
                        ):
                            if use_fuzzy or has_fuzzy_constraints(pre):
                                pre_graded = unify_pattern_graded(
                                    active_ws.graph,
                                    pre,
                                    initial_bindings=goal_b,
                                    registers=frame.registers,
                                    profile_id=profile_id,
                                    min_degree=min_deg,
                                    limit=1,
                                )
                                if not pre_graded:
                                    continue
                                sem_deg = float(pre_graded[0].semantic_degree)
                                goal_b = pre_graded[0].bindings
                            else:
                                pre_matches = unify_pattern(
                                    active_ws.graph,
                                    pre,
                                    initial_bindings=goal_b,
                                    registers=frame.registers,
                                    limit=1,
                                )
                                if not pre_matches:
                                    continue
                                goal_b = pre_matches[0]
                        elif (
                            use_fuzzy
                            and "symbolic_expr" in pre
                            and (eval_ctx := params.get("eval_context")) is not None
                        ):
                            from hbllm.hcir.skills.declarative import SymbolicExpr

                            expr_deg = SymbolicExpr.from_dict(pre["symbolic_expr"]).evaluate_degree(
                                eval_ctx, profile_id=profile_id
                            )
                            if expr_deg < min_deg:
                                continue
                            sem_deg = expr_deg
                    if use_fuzzy and "symbolic_expr" not in (
                        getattr(node, "precondition_pattern", None) or {}
                    ):
                        node_props = getattr(node, "properties", None)
                        if isinstance(node_props, Mapping) and isinstance(
                            node_props.get("semantic_degree"), (int, float)
                        ):
                            sem_deg = min(
                                sem_deg,
                                max(0.0, min(1.0, float(node_props["semantic_degree"]))),
                            )
                    ranked_local.append(((-sem_deg, *self._skill_rank_key(node)), node, goal_b))
                return ranked_local

            ranked = _rank_candidates(candidate_nodes)
            if not ranked and fallback_nodes:
                ranked = _rank_candidates(fallback_nodes)
            if ranked:
                ranked.sort(key=lambda item: item[0])
                return ranked[0][1], ranked[0][2]
        return None, {}

    def _build_child_frame(
        self,
        node: Any,
        params: Mapping[str, Any],
        goal_bindings: Mapping[str, Any],
        caller_branch: str | None,
        active_ws: HCIRWorkspaceState,
    ) -> CallFrame:
        child_regs, child_bindings, args = RegisterFile(), dict(goal_bindings), params.get("args")
        if isinstance(args, Mapping):
            for k, v in args.items():
                ks = str(k)
                if ks in REGISTER_NAMES:
                    child_regs.set(ks, v)
                else:
                    child_bindings[normalize_var_name(ks)] = v
        elif isinstance(args, list):
            for idx, val in enumerate(args[:8]):
                child_regs.set(f"$r{idx}", val)
        for idx, pspec in enumerate(list(getattr(node, "parameters", []) or [])[:8]):
            if isinstance(pspec, Mapping) and "name" in pspec:
                vname = normalize_var_name(str(pspec["name"]))
                val = child_bindings.get(vname, pspec.get("default"))
                if val is not None or vname in child_bindings:
                    child_bindings[vname] = val
                    if not child_regs.is_bound(f"$r{idx}"):
                        child_regs.set(f"$r{idx}", val)
        sig = json.dumps(
            {"args": child_bindings, "regs": child_regs.snapshot()}, sort_keys=True, default=str
        )
        return CallFrame(
            callee_id=str(node.id),
            stream=InstructionStream.model_validate(node.bytecode_stream),
            registers=child_regs,
            bindings=child_bindings,
            return_bind=params.get("bind"),
            branch_name=params.get("branch_name") or caller_branch,
            call_signature=(str(node.id), sig, active_ws.current_version),
        )

    @staticmethod
    def _fail_result(
        error: str,
        start_time: float,
        total_tokens: int,
        annotations: list[TransactionAnnotation],
        events: list[dict[str, Any]] | None = None,
    ) -> ExecutionResult:
        return ExecutionResult(
            success=False,
            error=error,
            errors=[error] + [a.assertion for a in annotations if a.severity == "error"],
            annotations=annotations,
            events=events or [],
            metrics=ExecutionMetrics(
                elapsed_ms=int((time.monotonic() - start_time) * 1000), tokens_consumed=total_tokens
            ),
        )

    def _rollback_own_commits(
        self, tx_ids: list[str]
    ) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
        """Atomic-stream cleanup: revert this execution's main-manager commits newest-first.

        Returns ``(compensation_records, failed_compensations)`` recording only
        verified committed compensations as successful.
        """
        tm = self._services.transaction_manager
        compensation_records: list[dict[str, str]] = []
        failed_compensations: list[dict[str, str]] = []
        for tx_id in reversed(tx_ids):
            try:
                rb_res = tm.rollback(tx_id, reason="stream_atomic_rollback")
                if rb_res is not None and getattr(rb_res, "is_committed", False) is True:
                    compensation_records.append(
                        {"original_tx_id": tx_id, "compensation_tx_id": str(rb_res.id)}
                    )
                else:
                    status_str = str(getattr(rb_res, "status", "none"))
                    reason_msg = f"rollback of tx {tx_id} did not commit (status={status_str})"
                    failed_compensations.append({"original_tx_id": tx_id, "reason": reason_msg})
                    logger.error("atomic %s", reason_msg)
                    mark_q = getattr(tm, "mark_quarantined", None)
                    if callable(mark_q):
                        mark_q(reason_msg)
            except Exception as exc:
                reason_msg = f"atomic rollback of tx {tx_id} raised: {exc}"
                failed_compensations.append({"original_tx_id": tx_id, "reason": reason_msg})
                logger.warning("atomic rollback of tx %s failed: %s", tx_id, exc)
                mark_q = getattr(tm, "mark_quarantined", None)
                if callable(mark_q):
                    mark_q(reason_msg)
        return compensation_records, failed_compensations

    async def execute(
        self,
        stream: InstructionStream,
        *,
        initial_registers: Mapping[str, Any] | None = None,
        initial_bindings: Mapping[str, Any] | None = None,
        step_hook: StepHook | None = None,
        atomic: bool = True,
        deadline_monotonic: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExecutionResult:
        """Execute an entire ISA v2 instruction stream cleanly within fuel and depth bounds.

        When ``atomic`` is true (the default), any transaction this stream
        committed on the main (non-branch) transaction manager is rolled back
        newest-first if the stream fails.
        """
        start_time, total_tokens, step_counter = time.monotonic(), 0, 0
        results, annotations, executed_capabilities = [], [], []
        attempted_capabilities: list[str] = []
        failed_capabilities: list[str] = []
        capability_calls: list[dict[str, Any]] = []
        own_committed_tx_ids: list[str] = []
        own_rejected_txs: list[dict[str, Any]] = []
        fenced_main_services = dc_replace(
            self._services,
            transaction_manager=cast(
                Any,
                _ExecutionCommitFence(
                    self._services.transaction_manager,
                    own_committed_tx_ids,
                    cancel_event,
                ),
            ),
        )
        stack = CallStack(max_depth=self._max_call_depth, max_fuel=self._max_fuel)
        root_frame = CallFrame(
            callee_id=stream.id,
            stream=stream,
            registers=RegisterFile(initial_registers),
            bindings=dict(initial_bindings or {}),
        )
        stack.push(root_frame)
        last_result: Any = None
        return_value: Any = None
        compensated_tx_ids: list[str] = []
        compensation_records: list[dict[str, str]] = []
        failed_compensations: list[dict[str, str]] = []

        def _apply_rollback() -> None:
            nonlocal compensated_tx_ids, compensation_records, failed_compensations
            comp_recs, failed_recs = self._rollback_own_commits(own_committed_tx_ids)
            compensation_records = comp_recs
            compensated_tx_ids = [r["original_tx_id"] for r in comp_recs]
            failed_compensations = failed_recs
            for fc in failed_recs:
                annotations.append(
                    TransactionAnnotation(
                        author="interpreter",
                        assertion=f"Compensation failure: {fc['reason']}",
                        severity="error",
                    )
                )

        def _terminal_event(event_type: str) -> dict[str, Any]:
            return {
                "type": event_type,
                "atomic": bool(atomic),
                "results": results,
                "return_value": return_value,
                "registers": root_frame.registers.snapshot(),
                "capabilities_used": list(executed_capabilities),
                "capabilities_attempted": list(attempted_capabilities),
                "capabilities_failed": list(failed_capabilities),
                "capability_calls": copy.deepcopy(capability_calls),
                "committed_tx_ids": list(own_committed_tx_ids),
                "rejected_txs": list(own_rejected_txs),
                "compensated_tx_ids": list(compensated_tx_ids),
                "compensation_records": copy.deepcopy(compensation_records),
                "failed_compensations": copy.deepcopy(failed_compensations),
                "reconciliation_required": bool(failed_compensations),
            }

        try:
            while not stack.is_empty:
                if cancel_event is not None and cancel_event.is_set():
                    raise VMRuntimeError("VM execution fenced by cancellation token")
                if deadline_monotonic is not None and time.monotonic() > deadline_monotonic:
                    raise VMRuntimeError("VM execution deadline exceeded")
                frame = stack.current
                if frame.pc >= len(frame.stream.instructions):
                    stack.pop()
                    continue
                raw_ins = frame.stream.instructions[frame.pc]
                stack.consume_fuel(1)
                resolved_params = resolve_operands(
                    raw_ins.params,
                    frame.registers,
                    frame.bindings,
                    preserve_unbound_vars=raw_ins.opcode in (Opcode.UNIFY, Opcode.CALL),
                    resolve_bound_var_dicts=raw_ins.opcode == Opcode.EXECUTE,
                    strict_registers=True,
                )
                eff_ins = raw_ins.model_copy(update={"params": resolved_params})
                if eff_ins.opcode in (Opcode.ASSERT, Opcode.RETRACT, Opcode.MERGE):
                    # Bytecode may not choose its transaction author; the
                    # executing stream's author is stamped by the kernel.
                    eff_ins.params["author"] = frame.stream.author or "interpreter"
                active_ws, active_services, branch_err = self._target_context(eff_ins, frame)
                if branch_err is not None:
                    result: dict[str, Any] = {"error": branch_err}
                    frame.pc += 1
                elif eff_ins.opcode == Opcode.UNIFY:
                    pattern = eff_ins.params.get("pattern")
                    if pattern is None:
                        result = {"error": "UNIFY requires 'pattern'"}
                    else:
                        target = (
                            active_ws.graph
                            if eff_ins.params.get("source") is None
                            else eff_ins.params.get("source")
                        )
                        limit = int(eff_ins.params.get("limit", 32))
                        use_fuzzy = _has_fuzzy_unify(
                            pattern,
                            eff_ins.params,
                            default_fuzzy=self._enable_fuzzy_reasoning,
                        )
                        graded_list = None
                        if use_fuzzy:
                            profile_id = str(eff_ins.params.get("profile_id", "product"))
                            min_degree = float(eff_ins.params.get("min_degree", 0.0))
                            graded_list = unify_pattern_graded(
                                target,
                                pattern,
                                initial_bindings=frame.bindings,
                                registers=frame.registers,
                                profile_id=profile_id,
                                min_degree=min_degree,
                                limit=limit,
                            )
                            if active_ws.tenant_id and hasattr(target, "get_node"):
                                graded_list = [
                                    m
                                    for m in graded_list
                                    if _filter_matches_by_tenant(
                                        [dict(m.bindings)], active_ws, target
                                    )
                                ]
                            matches = [
                                {
                                    **m.bindings,
                                    "__semantic_degree__": m.semantic_degree,
                                    "__profile_id__": m.profile_id.value,
                                }
                                for m in graded_list
                            ]
                        else:
                            matches = _filter_matches_by_tenant(
                                unify_pattern(
                                    target,
                                    pattern,
                                    initial_bindings=frame.bindings,
                                    registers=frame.registers,
                                    limit=limit,
                                ),
                                active_ws,
                                target,
                            )
                        first = matches[0] if matches else {}
                        top_deg = (
                            graded_list[0].semantic_degree
                            if graded_list
                            else (float(first.get("__semantic_degree__", 0.0)) if first else 0.0)
                        )
                        if matches:
                            frame.bindings.update(
                                {bk: bv for bk, bv in first.items() if bk.startswith("?")}
                            )
                            if "bind" in eff_ins.params:
                                bspec = eff_ins.params["bind"]
                                bind_map = (
                                    first
                                    if not isinstance(bspec, Mapping)
                                    else {
                                        **first,
                                        "semantic_degree": top_deg,
                                        "degree": top_deg,
                                    }
                                )
                                _bind_output(
                                    frame,
                                    bspec,
                                    first.get("__primary_id__", first)
                                    if isinstance(bspec, str)
                                    else bind_map,
                                )
                        elif (
                            isinstance(eff_ins.params.get("bind"), str)
                            and eff_ins.params["bind"] in REGISTER_NAMES
                        ):
                            frame.registers.unset(eff_ins.params["bind"])
                        if (
                            isinstance(eff_ins.params.get("bind_all"), str)
                            and eff_ins.params["bind_all"] in REGISTER_NAMES
                        ):
                            frame.registers.set(eff_ins.params["bind_all"], matches)
                        result = {
                            "matched": bool(matches),
                            "matches": matches,
                            "count": len(matches),
                            "bindings": first,
                        }
                        if use_fuzzy:
                            result["semantic_degree"] = top_deg
                            result["profile_id"] = str(eff_ins.params.get("profile_id", "product"))
                            if graded_list is not None:
                                result["graded_matches"] = [m.model_dump() for m in graded_list]
                    frame.pc += 1
                elif eff_ins.opcode == Opcode.BRANCH:
                    taken, tlabel, tpc = (
                        _eval_branch_condition(eff_ins.params, frame, last_result),
                        eff_ins.params.get("target_label"),
                        eff_ins.params.get("target_pc"),
                    )
                    if not taken:
                        frame.pc += 1
                        result = {"branched": False, "target_label": tlabel, "target_pc": tpc}
                    elif tlabel is not None:
                        if isinstance(tlabel, str) and tlabel in frame.label_index:
                            frame.pc = frame.label_index[tlabel]
                            result = {
                                "branched": True,
                                "target_label": tlabel,
                                "target_pc": frame.pc,
                            }
                        else:
                            result = {
                                "error": f"Invalid BRANCH target (label={tlabel!r}, pc={tpc!r})"
                            }
                            frame.pc += 1
                    elif (
                        tpc is not None
                        and not isinstance(tpc, bool)
                        and isinstance(tpc, int)
                        and 0 <= tpc <= len(frame.stream.instructions)
                    ):
                        frame.pc = tpc
                        result = {"branched": True, "target_pc": frame.pc}
                    else:
                        result = {"error": f"Invalid BRANCH target (label={tlabel!r}, pc={tpc!r})"}
                        frame.pc += 1
                elif eff_ins.opcode == Opcode.CALL:
                    callee_node, goal_b = self._resolve_callable(eff_ins.params, active_ws, frame)
                    if callee_node is None:
                        result = {"error": "CALL could not resolve target SkillNode/ProcedureNode"}
                        frame.pc += 1
                    else:
                        child = self._build_child_frame(
                            callee_node, eff_ins.params, goal_b, frame.branch_name, active_ws
                        )
                        frame.pc += 1
                        stack.push(child)
                        result = {
                            "called": True,
                            "callee_id": str(callee_node.id),
                            "depth": stack.depth,
                        }
                elif eff_ins.opcode == Opcode.RETURN:
                    orig_yield = raw_ins.params.get("yield", raw_ins.params.get("value"))
                    yield_items = (
                        orig_yield if isinstance(orig_yield, (list, tuple)) else [orig_yield]
                    )
                    for item in yield_items:
                        if (
                            isinstance(item, str)
                            and is_register_ref(item)
                            and not frame.registers.is_bound(item)
                        ):
                            raise VMRuntimeError(
                                f"RETURN yields unbound register reference: {item}"
                            )
                    raw_yield = eff_ins.params.get("yield", eff_ins.params.get("value"))
                    yield_val = (
                        raw_yield[0]
                        if isinstance(raw_yield, list)
                        and len(raw_yield) == 1
                        and (isinstance(frame.return_bind, str) or frame.return_bind is None)
                        else raw_yield
                    )
                    popped = stack.pop()
                    return_value = yield_val
                    if not stack.is_empty and popped.return_bind:
                        _bind_output(stack.current, popped.return_bind, yield_val)
                    result = {"returned": True, "yield": raw_yield, "value": yield_val}
                else:
                    if cancel_event is not None and cancel_event.is_set():
                        raise VMRuntimeError("VM execution fenced by cancellation token")
                    is_main_target = (
                        active_services.transaction_manager is self._services.transaction_manager
                    )
                    dispatch_services = (
                        fenced_main_services
                        if (is_main_target or eff_ins.opcode == Opcode.MERGE)
                        else active_services
                    )
                    exec_cap_name: str | None = (
                        str(eff_ins.params["capability"])
                        if eff_ins.opcode == Opcode.EXECUTE and "capability" in eff_ins.params
                        else None
                    )
                    exec_result: dict[str, Any] | None = None
                    exec_exc_err: str | None = None
                    try:
                        if (
                            eff_ins.opcode == Opcode.EXECUTE
                            and self._dispatcher._handlers.get(Opcode.EXECUTE) is sys_execute
                        ):
                            exec_result = await sys_execute(
                                eff_ins, active_ws, dispatch_services, allowlist=self._allowlist
                            )
                        else:
                            exec_result = await self._dispatcher.dispatch(
                                eff_ins, active_ws, dispatch_services
                            )
                        result = exec_result
                        # Record commit ownership directly from the result / commit boundary
                        # BEFORE raising on cancellation so atomic cleanup never misses an
                        # in-flight committed transaction.
                        if is_main_target or eff_ins.opcode == Opcode.MERGE:
                            res_tx_id = result.get("tx_id")
                            if (
                                isinstance(res_tx_id, str)
                                and res_tx_id
                                and result.get("committed") is True
                                and res_tx_id not in own_committed_tx_ids
                            ):
                                own_committed_tx_ids.append(res_tx_id)
                        if cancel_event is not None and cancel_event.is_set():
                            exec_exc_err = "VM execution fenced by cancellation token"
                            raise VMRuntimeError(exec_exc_err)
                    except BaseException as exc:
                        if exec_exc_err is None:
                            exec_exc_err = (
                                f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                            )
                        raise
                    finally:
                        if exec_cap_name is not None:
                            attempted_capabilities.append(exec_cap_name)
                            fail_reason = exec_exc_err or _capability_failure_reason(exec_result)
                            if fail_reason is not None:
                                failed_capabilities.append(exec_cap_name)
                                outcome_payload: Any = {"error": fail_reason}
                            else:
                                executed_capabilities.append(exec_cap_name)
                                outcome_payload = copy.deepcopy(
                                    exec_result.get("result") if exec_result is not None else None
                                )
                            capability_calls.append(
                                {
                                    "capability": exec_cap_name,
                                    "params": copy.deepcopy(eff_ins.params.get("params") or {}),
                                    "outcome": outcome_payload,
                                }
                            )
                    if eff_ins.opcode in (Opcode.MERGE, Opcode.ROLLBACK) and (
                        result.get("merged") or result.get("branch_dropped")
                    ):
                        self._branch_tx_managers.pop(
                            str(eff_ins.params.get("branch_name", "simulation")), None
                        )
                    if (
                        eff_ins.opcode in (Opcode.ASSERT, Opcode.RETRACT, Opcode.MERGE)
                        and is_main_target
                        and result.get("committed") is False
                    ):
                        err_msg = str(
                            result.get(
                                "error",
                                f"Instruction {step_counter} ({raw_ins.opcode}) transaction rejected by pipeline",
                            )
                        )
                        own_rejected_txs.append(
                            {
                                "id": result.get("tx_id"),
                                "reason": err_msg,
                            }
                        )
                        annotations.append(
                            TransactionAnnotation(
                                author="interpreter",
                                assertion=err_msg,
                                severity="error",
                            )
                        )
                        results.append(result)
                        if atomic:
                            _apply_rollback()
                            return self._fail_result(
                                err_msg,
                                start_time,
                                total_tokens,
                                annotations,
                                [_terminal_event("stream_aborted")],
                            )
                        frame.pc += 1
                        last_result = result
                        total_tokens += raw_ins.cost_estimate
                        continue
                    if (
                        "error" not in result
                        and result.get("committed") is not False
                        and "bind" in eff_ins.params
                    ):
                        bind_val = (
                            result.get("matches")
                            if eff_ins.opcode == Opcode.QUERY
                            else result.get("result")
                            if eff_ins.opcode == Opcode.EXECUTE
                            else (result.get("node_id") or result.get("edge_id") or result)
                            if eff_ins.opcode == Opcode.ASSERT
                            else result
                        )
                        _bind_output(frame, eff_ins.params["bind"], bind_val)
                    frame.pc += 1

                results.append(result)
                last_result = result
                total_tokens += raw_ins.cost_estimate
                if result.get("deprecated_capability"):
                    annotations.append(
                        TransactionAnnotation(
                            author="interpreter",
                            assertion=f"Instruction {step_counter} executed deprecated non-Layer-0 capability '{result.get('capability', '')}'",
                            severity="warning",
                        )
                    )
                if "error" in result:
                    annotations.append(
                        TransactionAnnotation(
                            author="interpreter",
                            assertion=f"Instruction {step_counter} ({raw_ins.opcode}) error: {result['error']}",
                            severity="error",
                        )
                    )
                if (
                    eff_ins.opcode == Opcode.ROLLBACK
                    and result.get("state_matches_snapshot") is False
                ):
                    if atomic:
                        _apply_rollback()
                    return self._fail_result(
                        str(result.get("error", "Rollback hash mismatch")),
                        start_time,
                        total_tokens,
                        annotations,
                        [_terminal_event("stream_aborted")],
                    )
                if (
                    step_hook is not None
                    and step_hook(step_counter, eff_ins, result, frame, active_ws) is False
                ):
                    break
                step_counter += 1
        except asyncio.CancelledError:
            if atomic:
                _apply_rollback()
            raise
        except (VMRuntimeError, Exception) as exc:
            logger.error("VM step %d failed: %s", step_counter, exc)
            annotations.append(
                TransactionAnnotation(
                    author="interpreter",
                    assertion=f"Instruction {step_counter} exception: {exc}",
                    severity="error",
                )
            )
            if atomic:
                _apply_rollback()
            return self._fail_result(
                str(exc),
                start_time,
                total_tokens,
                annotations,
                [_terminal_event("stream_aborted")],
            )

        errors = [a.assertion for a in annotations if a.severity == "error"]
        if errors and atomic:
            _apply_rollback()
            errors = [a.assertion for a in annotations if a.severity == "error"]
        return ExecutionResult(
            success=not errors,
            error=errors[0] if errors else None,
            errors=errors,
            annotations=annotations,
            events=[_terminal_event("stream_completed")],
            metrics=ExecutionMetrics(
                elapsed_ms=int((time.monotonic() - start_time) * 1000), tokens_consumed=total_tokens
            ),
        )

    async def execute_with_receipt(
        self,
        stream: InstructionStream,
        process_id: str = "",
        thread_id: str = "",
        *,
        scope_key: str | None = None,
        atomic: bool = True,
    ) -> tuple[ExecutionResult, Any]:
        """Execute an instruction stream and return an ExecutionReceipt."""
        from hbllm.hcir.receipt import (
            ExecutionReceipt,
            collect_tx_digests,
            summarize_verification_results,
        )

        input_ver = self._workspace.snapshot_manager.current_version
        input_state_hash = self._workspace.graph.content_hash()
        res = await self.execute(stream, atomic=atomic)
        evt0 = res.events[0] if res.events else {}
        tx_committed_ids = list(evt0.get("committed_tx_ids", []))
        rejected_txs = list(evt0.get("rejected_txs", []))
        compensated_tx_ids = list(evt0.get("compensated_tx_ids", []))
        comp_records = list(evt0.get("compensation_records", []))
        failed_comp = list(evt0.get("failed_compensations", []))
        caps = list(evt0.get("capabilities_used", []))
        caps_attempted = list(evt0.get("capabilities_attempted", []))
        caps_failed = list(evt0.get("capabilities_failed", []))
        cap_calls = list(evt0.get("capability_calls", []))
        committed_digests, comp_digests = collect_tx_digests(
            self._services.transaction_manager, tx_committed_ids, comp_records
        )
        verification_results = summarize_verification_results(
            self._services.transaction_manager, tx_committed_ids, rejected_txs
        )
        resolved_tenant = (self._workspace.tenant_id or "default").strip() or "default"
        resolved_scope = (
            scope_key.strip()
            if isinstance(scope_key, str) and scope_key.strip()
            else str(evt0.get("scope_key", "") or "").strip()
        ) or f"{resolved_tenant}:{self._workspace.branch_name}"
        outputs_payload: dict[str, Any] = (
            {
                "results": evt0.get("results", []),
                "return_value": evt0.get("return_value"),
                "registers": evt0.get("registers", {}),
                "branch_mode": str(self._workspace.branch_mode.value),
                "tenant_id": resolved_tenant,
                "scope_key": resolved_scope,
            }
            if evt0
            else {
                "branch_mode": str(self._workspace.branch_mode.value),
                "tenant_id": resolved_tenant,
                "scope_key": resolved_scope,
            }
        )
        receipt = ExecutionReceipt(
            process_id=process_id,
            thread_id=thread_id,
            author=stream.author,
            instruction_stream_hash=stream.compute_hash(),
            instruction_stream_full_hash=stream.compute_full_hash(),
            semantic_stream_hash=stream.compute_semantic_full_hash(),
            input_snapshot_version=input_ver,
            final_snapshot_version=self._workspace.snapshot_manager.current_version,
            input_state_hash=input_state_hash,
            final_state_hash=self._workspace.graph.content_hash(),
            transactions_committed=tx_committed_ids,
            committed_tx_digests=committed_digests,
            transactions_rejected=rejected_txs,
            compensated_transactions=compensated_tx_ids,
            compensation_records=comp_records,
            compensation_digests=comp_digests,
            failed_compensations=failed_comp,
            capabilities_used=caps,
            capabilities_attempted=caps_attempted,
            capabilities_failed=caps_failed,
            capability_calls=cap_calls,
            metrics=res.metrics,
            verification_results=verification_results,
            outputs=outputs_payload,
            atomic=bool(evt0.get("atomic", atomic)),
            success=res.success,
            error=res.error,
        )
        digest = receipt.seal()
        self._receipt_ledger.record_issued(
            receipt,
            digest=digest,
            tenant_id=resolved_tenant,
            scope_key=resolved_scope,
        )
        return res, receipt
