"""
Replay Debugger — deterministic execution replay & step-by-step verification.

Replays historical ``ExecutionReceipt`` certificates or event logs in an
isolated ``BranchMode.REPLAY`` workspace branch to verify reasoning steps,
diagnose failures, and audit state transitions.

Features:
    - Step-by-step instruction stream stepping
    - Workspace state inspection at each step
    - Deterministic replay verification against original ExecutionReceipt
"""

from __future__ import annotations

import asyncio
import copy
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, _strict_json_dumps
from hbllm.hcir.capabilities.math_capabilities import (
    PURE_MATH_CAPABILITIES,
    MathCapabilityExecutor,
)
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import BranchModeVerifier
from hbllm.hcir.receipt import (
    ExecutionReceipt,
    collect_tx_digests,
    summarize_verification_results,
)
from hbllm.hcir.registers import CallFrame
from hbllm.hcir.types import BranchMode
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)


class ReplayStatus(StrEnum):
    """Structured replay verification outcome."""

    MATCHED = "matched"
    DIVERGED = "diverged"
    PAUSED = "paused"
    UNVERIFIABLE = "unverifiable"


_SIDE_EFFECT_PERMISSIONS: frozenset[str] = frozenset(
    {
        "filesystem",
        "fs",
        "fs_read",
        "fs_write",
        "network",
        "subprocess",
        "process",
        "shell",
        "db_write",
        "memory_write",
        "state_mutation",
    }
)
_UNSAFE_CAPABILITY_TAGS: frozenset[str] = frozenset(
    {"side_effect", "mutating", "filesystem", "network", "subprocess", "write", "external"}
)
_TRUSTED_PURE_MATH_CAPABILITIES: frozenset[str] = frozenset(PURE_MATH_CAPABILITIES)


class _ReplayCapabilityResolver:
    """Isolated capability resolver serving strictly recorded call outcomes (or opted-in math ALUs)."""

    def __init__(
        self,
        delegate: Any = None,
        recorded_outcomes: Mapping[str, Sequence[Any] | Any] | None = None,
        *,
        recorded_calls: Sequence[Mapping[str, Any]] | None = None,
        allow_live_math_alu: bool = False,
    ) -> None:
        self._delegate = delegate
        self._allow_live_math_alu = allow_live_math_alu
        self._recorded_calls: list[dict[str, Any]] = [dict(c) for c in (recorded_calls or [])]
        self._recorded: dict[str, list[Any]] = {}
        if recorded_outcomes:
            for cap, val in recorded_outcomes.items():
                if isinstance(val, (list, tuple)):
                    self._recorded[cap] = list(val)
                else:
                    self._recorded[cap] = [val]

    def unconsumed_recorded_calls(self) -> list[dict[str, Any]]:
        """Return expected recorded capability calls not yet consumed during replay."""
        return [copy.deepcopy(c) for c in self._recorded_calls]

    @staticmethod
    def _is_pure_math_alu(capability: str) -> bool:
        return capability in _TRUSTED_PURE_MATH_CAPABILITIES

    def _validate_pure_math_manifest(self, capability: str) -> tuple[Any, Any] | None:
        """Verify positive pure-math allowlist, empty permissions, safe tags, and explicit sandbox policy."""
        if not self._is_pure_math_alu(capability) or self._delegate is None:
            return None
        resolve_impl_fn = getattr(self._delegate, "resolve_implementation", None)
        if not callable(resolve_impl_fn):
            return None
        resolved_impl = resolve_impl_fn(capability)
        if resolved_impl is None:
            return None
        impl_perms = list(getattr(resolved_impl, "required_permissions", ()) or ())
        if impl_perms:
            return None
        tags = {str(t).lower() for t in (getattr(resolved_impl, "tags", ()) or ())}
        if tags & _UNSAFE_CAPABILITY_TAGS:
            return None

        policies: list[Any] = []
        sb_mgr = getattr(self._delegate, "sandbox_manager", None)
        if sb_mgr is not None:
            impl_id = getattr(resolved_impl, "implementation_id", None)
            if impl_id and hasattr(sb_mgr, "get_policy"):
                pol = sb_mgr.get_policy(capability, impl_id)
                if pol is not None:
                    policies.append(pol)
            for pol in getattr(sb_mgr, "_policies", {}).values():
                if getattr(pol, "capability_name", None) == capability:
                    policies.append(pol)
        get_policy = getattr(self._delegate, "get_policy", None)
        if callable(get_policy):
            pol = get_policy(capability)
            if pol is not None:
                policies.append(pol)
        pol = getattr(resolved_impl, "policy", None)
        if pol is not None:
            policies.append(pol)

        if not policies:
            return None

        from hbllm.hcir.kernel.capability_sandboxing import TrustLevel

        allowed_trust = {TrustLevel.SYSTEM, TrustLevel.VERIFIED, "system", "verified"}
        for policy in policies:
            if getattr(policy, "trust_level", None) not in allowed_trust:
                return None
            if list(getattr(policy, "required_permissions", ()) or ()):
                return None
            perms_obj = getattr(policy, "permissions", None)
            if perms_obj is None or any(
                bool(getattr(perms_obj, attr, False))
                for attr in (
                    "allow_filesystem",
                    "allow_network",
                    "allow_subprocess",
                    "allow_db_write",
                )
            ):
                return None
        return resolved_impl, policies[0]

    async def resolve(self, capability: str) -> Any:
        if any(str(c.get("capability")) == capability for c in self._recorded_calls):
            return self
        if capability in self._recorded and self._recorded[capability]:
            return self
        if (
            self._allow_live_math_alu
            and self._is_pure_math_alu(capability)
            and self._delegate is not None
        ):
            validated = self._validate_pure_math_manifest(capability)
            return validated[0] if validated is not None else None
        return None

    async def resolve_and_execute(
        self, capability: str, params: dict[str, Any] | None = None
    ) -> Any:
        if self._recorded_calls:
            expected = self._recorded_calls[0]
            exp_cap = str(expected.get("capability", ""))
            try:
                exp_args = _strict_json_dumps(expected.get("params") or {})
                got_args = _strict_json_dumps(params or {})
            except (TypeError, ValueError):
                exp_args = ""
                got_args = "__invalid__"
            if exp_cap != capability or exp_args != got_args:
                return {
                    "error": (
                        f"Replay capability call mismatch: expected {exp_cap} with canonical "
                        f"args {exp_args}, got {capability} with {got_args}"
                    )
                }
            self._recorded_calls.pop(0)
            return copy.deepcopy(expected.get("outcome"))
        queue = self._recorded.get(capability)
        if queue:
            outcome = queue.pop(0)
            if isinstance(outcome, dict):
                return dict(outcome)
            return {"result": outcome}
        if (
            self._allow_live_math_alu
            and self._is_pure_math_alu(capability)
            and self._delegate is not None
        ):
            validated = self._validate_pure_math_manifest(capability)
            if validated is not None:
                impl, policy = validated
                executor = getattr(impl, "executor", None)
                if executor is not None and callable(getattr(executor, "execute", None)):
                    from hbllm.hcir.kernel.capability_sandboxing import (
                        CapabilityPermissions,
                        CapabilityResourceLimits,
                        SandboxedExecutor,
                        TrustLevel,
                    )

                    limits = getattr(policy, "resource_limits", None)
                    timeout = float(getattr(limits, "timeout_seconds", 0.0) or 0.0) or 5.0
                    is_builtin_sys = isinstance(executor, MathCapabilityExecutor) and getattr(
                        policy, "trust_level", None
                    ) in (TrustLevel.SYSTEM, "system")
                    try:
                        if is_builtin_sys:
                            return await asyncio.wait_for(
                                executor.execute(dict(params or {})), timeout=timeout
                            )
                        sandbox_exec = SandboxedExecutor(
                            inner_executor=executor,
                            permissions=getattr(policy, "permissions", None)
                            or CapabilityPermissions(),
                            resource_limits=limits
                            or CapabilityResourceLimits(timeout_seconds=timeout),
                        )
                        return await asyncio.wait_for(
                            sandbox_exec.execute(dict(params or {})), timeout=timeout
                        )
                    except (TimeoutError, asyncio.TimeoutError):
                        return {
                            "error": f"Replay math capability '{capability}' timed out after {timeout}s"
                        }
                    except Exception as exc:
                        return {"error": f"Execution failed: {exc}"}
            return {
                "error": (
                    f"Replay mode blocks math capability '{capability}' without verified "
                    "pure-math manifest and zero-permission sandbox policy"
                )
            }
        return {"error": f"Replay mode blocks unrecorded live capability '{capability}'"}


@dataclass
class CognitiveBreakpoint:
    """A cognitive breakpoint for pausing or inspecting replay streams."""

    opcode: str | None = None
    node_type: str | None = None
    min_cost: int | None = None
    hit_count: int = 0

    def matches(self, instruction: Instruction) -> bool:
        if self.opcode and instruction.opcode.value != self.opcode:
            return False
        if self.min_cost and instruction.cost_estimate < self.min_cost:
            return False
        if self.node_type and instruction.params.get("node_type") != self.node_type:
            return False
        return True


@dataclass
class ReplayStepResult:
    """Diagnostic state at a single step in execution replay."""

    step_index: int
    instruction: Instruction
    syscall_result: dict[str, Any]
    snapshot_version: int
    node_count: int
    hit_breakpoints: list[CognitiveBreakpoint] = field(default_factory=list)
    call_depth: int = 0
    registers: dict[str, Any] = field(default_factory=dict)


class ReplayStepSequence(list[ReplayStepResult]):
    """List of replay steps carrying structured replay verification metadata."""

    def __init__(
        self,
        steps: Sequence[ReplayStepResult] = (),
        *,
        status: ReplayStatus = ReplayStatus.MATCHED,
        mismatches: list[str] | None = None,
        actual_receipt: ExecutionReceipt | None = None,
        expected_receipt: ExecutionReceipt | None = None,
    ) -> None:
        super().__init__(steps)
        self.status = status
        self.mismatches = list(mismatches or [])
        self.actual_receipt = actual_receipt
        self.expected_receipt = expected_receipt

    @property
    def matched(self) -> bool:
        return self.status == ReplayStatus.MATCHED


@dataclass
class ReplayReport:
    """Structured result of deterministic replay verification."""

    status: ReplayStatus
    steps: list[ReplayStepResult]
    mismatches: list[str] = field(default_factory=list)
    actual_receipt: ExecutionReceipt | None = None
    expected_receipt: ExecutionReceipt | None = None


class ReplayDebugger:
    """Deterministic step-by-step debugger for HCIR instruction streams.

    Executes inside a disposable isolated ``BranchMode.REPLAY`` branch with a
    replay-only capability resolver, dedicated scheduler, and no live tier access.
    """

    def __init__(self, services: KernelServices) -> None:
        self._services = services
        self._breakpoints: list[CognitiveBreakpoint] = []
        self.last_report: ReplayReport | None = None

    def add_breakpoint(self, bp: CognitiveBreakpoint) -> None:
        """Register a cognitive breakpoint."""
        self._breakpoints.append(bp)

    def _build_replay_transaction_manager(
        self, replay_ws: HCIRWorkspaceState
    ) -> TransactionManager:
        parent_tm = self._services.transaction_manager
        stages = [
            BranchModeVerifier(allow_isolated_replay=True)
            if isinstance(s, BranchModeVerifier)
            else s
            for s in parent_tm.verification_stages
        ]
        if not stages and not parent_tm.unverified:
            stages = [BranchModeVerifier(allow_isolated_replay=True)]
        return parent_tm.spawn_for(
            replay_ws,
            verification_stages=stages,
            suppress_events=True,
        )

    @staticmethod
    def _compare_receipts(
        expected: ExecutionReceipt,
        actual: ExecutionReceipt,
        initial_ver: int,
        *,
        strict: bool = True,
    ) -> tuple[ReplayStatus, list[str]]:
        mismatches: list[str] = []
        if expected._sealed_hash and not expected.verify_certificate_hash():
            return ReplayStatus.DIVERGED, [
                "Expected receipt failed sealed certificate integrity check"
            ]

        if strict and (
            expected.receipt_version in ("1", "2", "3")
            or not expected.instruction_stream_full_hash
            or not expected.input_state_hash
            or not expected.final_state_hash
        ):
            return ReplayStatus.UNVERIFIABLE, [
                f"Receipt version {expected.receipt_version!r} or missing state/stream hashes "
                "cannot satisfy strict v4 replay verification (lacks semantic tx/compensation digests and atomic provenance)"
            ]

        if expected.input_snapshot_version != 0 and initial_ver != expected.input_snapshot_version:
            mismatches.append(
                f"Input snapshot mismatch: expected v{expected.input_snapshot_version}, "
                f"replay started at v{initial_ver}"
            )
            return ReplayStatus.UNVERIFIABLE, mismatches
        if expected.input_state_hash and actual.input_state_hash != expected.input_state_hash:
            mismatches.append(
                f"Input state hash mismatch: expected {expected.input_state_hash}, "
                f"got {actual.input_state_hash}"
            )
            return ReplayStatus.UNVERIFIABLE, mismatches

        if (
            expected.instruction_stream_full_hash
            and actual.instruction_stream_full_hash != expected.instruction_stream_full_hash
        ):
            mismatches.append(
                f"Full stream hash mismatch: expected {expected.instruction_stream_full_hash}, "
                f"got {actual.instruction_stream_full_hash}"
            )
        elif (
            expected.instruction_stream_hash
            and actual.instruction_stream_hash != expected.instruction_stream_hash
        ):
            mismatches.append(
                f"Stream hash mismatch: expected {expected.instruction_stream_hash}, "
                f"got {actual.instruction_stream_hash}"
            )
        if actual.success != expected.success:
            mismatches.append(
                f"Success mismatch: expected {expected.success}, got {actual.success}"
            )
        if expected.final_state_hash and actual.final_state_hash != expected.final_state_hash:
            mismatches.append(
                f"Final state hash mismatch: expected {expected.final_state_hash}, "
                f"got {actual.final_state_hash}"
            )
        if actual.capabilities_used != expected.capabilities_used:
            mismatches.append(
                f"Capabilities used mismatch: expected {expected.capabilities_used}, "
                f"got {actual.capabilities_used}"
            )
        if actual.capabilities_attempted != expected.capabilities_attempted:
            mismatches.append(
                f"Capabilities attempted mismatch: expected {expected.capabilities_attempted}, "
                f"got {actual.capabilities_attempted}"
            )
        if actual.capabilities_failed != expected.capabilities_failed:
            mismatches.append(
                f"Capabilities failed mismatch: expected {expected.capabilities_failed}, "
                f"got {actual.capabilities_failed}"
            )
        if _strict_json_dumps(actual.capability_calls) != _strict_json_dumps(
            expected.capability_calls
        ):
            mismatches.append("Capability call trace diverged from expected receipt")
        check_v4_provenance = expected.receipt_version not in ("1", "2", "3")
        if check_v4_provenance and bool(actual.atomic) != bool(expected.atomic):
            mismatches.append(
                f"Execution atomic mode mismatch: expected {expected.atomic}, got {actual.atomic}"
            )
        if len(actual.transactions_committed) != len(expected.transactions_committed):
            mismatches.append(
                f"Committed transaction count mismatch: expected "
                f"{len(expected.transactions_committed)}, got {len(actual.transactions_committed)}"
            )
        elif check_v4_provenance and actual.committed_tx_digests != expected.committed_tx_digests:
            mismatches.append("Committed transaction semantics diverged from expected receipt")
        norm_act_rej = [
            {k: v for k, v in r.items() if k != "id"} if isinstance(r, Mapping) else r
            for r in actual.transactions_rejected
        ]
        norm_exp_rej = [
            {k: v for k, v in r.items() if k != "id"} if isinstance(r, Mapping) else r
            for r in expected.transactions_rejected
        ]
        if _strict_json_dumps(norm_act_rej) != _strict_json_dumps(norm_exp_rej):
            mismatches.append("Rejected transaction semantics diverged from expected receipt")

        def _norm_tx_seq(rcpt: ExecutionReceipt, tx_ids: Sequence[str]) -> list[tuple[str, Any]]:
            tx_idx = {tid: idx for idx, tid in enumerate(rcpt.transactions_committed)}
            return [("idx", tx_idx[tid]) if tid in tx_idx else ("raw", tid) for tid in tx_ids]

        def _norm_comp_records(rcpt: ExecutionReceipt) -> list[tuple[Any, int]]:
            tx_idx = {tid: idx for idx, tid in enumerate(rcpt.transactions_committed)}
            out: list[tuple[Any, int]] = []
            for pos, rec in enumerate(rcpt.compensation_records):
                oid = str(rec.get("original_tx_id", ""))
                ref: Any = ("idx", tx_idx[oid]) if oid in tx_idx else ("raw", oid)
                out.append((ref, pos))
            return out

        if len(actual.compensated_transactions) != len(expected.compensated_transactions):
            mismatches.append(
                f"Compensated transaction count mismatch: expected "
                f"{len(expected.compensated_transactions)}, got {len(actual.compensated_transactions)}"
            )
        elif _norm_tx_seq(actual, actual.compensated_transactions) != _norm_tx_seq(
            expected, expected.compensated_transactions
        ):
            mismatches.append("Compensated transaction order/target diverged from expected receipt")
        if len(actual.compensation_records) != len(expected.compensation_records):
            mismatches.append("Compensation record count diverged from expected receipt")
        elif _norm_comp_records(actual) != _norm_comp_records(expected):
            mismatches.append("Compensation record mapping diverged from expected receipt")
        elif check_v4_provenance and actual.compensation_digests != expected.compensation_digests:
            mismatches.append("Compensation transaction semantics diverged from expected receipt")
        if len(actual.failed_compensations) != len(expected.failed_compensations):
            mismatches.append("Failed compensation count diverged from expected receipt")
        elif actual.failed_compensations:
            act_fc = [str(r.get("reason", "")) for r in actual.failed_compensations]
            exp_fc = [str(r.get("reason", "")) for r in expected.failed_compensations]
            if _strict_json_dumps(act_fc) != _strict_json_dumps(exp_fc):
                mismatches.append("Failed compensation reasons diverged from expected receipt")
        if (actual.error or "") != (expected.error or ""):
            mismatches.append(
                f"Execution error mismatch: expected {expected.error!r}, got {actual.error!r}"
            )

        def _serialize_verif(items: Sequence[Any]) -> list[dict[str, Any]]:
            return [
                {
                    "stage": str(getattr(v, "stage_name", "")),
                    "passed": bool(getattr(v, "passed", False)),
                    "annotations": list(getattr(v, "annotations", ()) or ()),
                }
                for v in items
            ]

        if _strict_json_dumps(_serialize_verif(actual.verification_results)) != _strict_json_dumps(
            _serialize_verif(expected.verification_results)
        ):
            mismatches.append("Verification results diverged from expected receipt")

        exp_raw = dict(expected.outputs or {})
        act_raw = dict(actual.outputs or {})
        if "branch_mode" in exp_raw:
            exp_bm = str(exp_raw["branch_mode"])
            if exp_bm not in {m.value for m in BranchMode}:
                mismatches.append(f"Invalid expected branch_mode provenance: {exp_bm!r}")
        for prov_key in ("tenant_id", "scope_key"):
            if prov_key in exp_raw and _strict_json_dumps(
                act_raw.get(prov_key)
            ) != _strict_json_dumps(exp_raw.get(prov_key)):
                mismatches.append(
                    f"Output provenance {prov_key!r} mismatch: "
                    f"expected {exp_raw.get(prov_key)!r}, got {act_raw.get(prov_key)!r}"
                )
        ignore_keys = {"branch_mode"}
        for prov_key in ("tenant_id", "scope_key"):
            if prov_key not in exp_raw:
                ignore_keys.add(prov_key)

        def _norm_outputs(rcpt: ExecutionReceipt, raw: Mapping[str, Any]) -> dict[str, Any]:
            out = copy.deepcopy(dict(raw))
            results_list = out.get("results")
            if isinstance(results_list, list):
                tx_idx = {tid: idx for idx, tid in enumerate(rcpt.transactions_committed)}
                rej_idx = {
                    str(r.get("id")): idx
                    for idx, r in enumerate(rcpt.transactions_rejected)
                    if isinstance(r, Mapping) and r.get("id")
                }
                for entry in results_list:
                    if isinstance(entry, dict) and "tx_id" in entry:
                        tid = str(entry["tx_id"])
                        if tid in tx_idx:
                            entry["tx_id"] = f"__committed_tx_{tx_idx[tid]}__"
                        elif tid in rej_idx:
                            entry["tx_id"] = f"__rejected_tx_{rej_idx[tid]}__"
                        elif tid:
                            entry["tx_id"] = "__volatile_tx_id__"
            return out

        exp_cmp = _norm_outputs(
            expected, {k: v for k, v in exp_raw.items() if k not in ignore_keys}
        )
        act_cmp = _norm_outputs(actual, {k: v for k, v in act_raw.items() if k not in ignore_keys})
        if _strict_json_dumps(act_cmp) != _strict_json_dumps(exp_cmp):
            mismatches.append("Outputs diverged from expected receipt")
        if mismatches:
            return ReplayStatus.DIVERGED, mismatches
        return ReplayStatus.MATCHED, []

    async def replay_stream(
        self,
        stream: InstructionStream,
        expected_receipt: ExecutionReceipt | None = None,
        branch_name: str = "replay_session",
        stop_on_breakpoint: bool = False,
        recorded_outcomes: Mapping[str, Sequence[Any] | Any] | None = None,
        initial_workspace: HCIRWorkspaceState | None = None,
        *,
        allow_live_math_alu: bool = False,
        allow_recorded_override: bool = False,
        strict: bool = True,
    ) -> ReplayStepSequence:
        """Replay an instruction stream step-by-step in an isolated REPLAY branch."""
        base_ws = initial_workspace or self._services.workspace
        initial_ver = base_ws.snapshot_manager.current_version
        input_state_hash = base_ws.graph.content_hash()
        replay_ws = base_ws.fork(branch_name, mode=BranchMode.REPLAY)
        replay_tx_mgr = self._build_replay_transaction_manager(replay_ws)
        override_rejected = (
            recorded_outcomes is not None
            and expected_receipt is not None
            and bool(expected_receipt.capability_calls)
            and not allow_recorded_override
        )
        recorded_calls = (
            list(expected_receipt.capability_calls)
            if (
                expected_receipt is not None
                and expected_receipt.capability_calls
                and (recorded_outcomes is None or not allow_recorded_override)
            )
            else None
        )
        replay_resolver = _ReplayCapabilityResolver(
            self._services.capability_resolver,
            None if override_rejected else recorded_outcomes,
            recorded_calls=recorded_calls,
            allow_live_math_alu=allow_live_math_alu,
        )
        replay_services = KernelServices(
            workspace=replay_ws,
            transaction_manager=replay_tx_mgr,
            capability_resolver=replay_resolver,  # type: ignore[arg-type]
            scheduler=KernelInstructionScheduler(),
            tiered_workspace=None,
            commit_authority_registry=(
                getattr(self._services, "commit_authority_registry", None)
                or getattr(replay_tx_mgr, "_authority_registry", None)
            ),
        )
        interpreter = HCIRInterpreter(replay_ws, replay_services)
        steps: list[ReplayStepResult] = []
        paused_on_bp = False

        def _on_step(
            step_idx: int,
            ins: Instruction,
            res: dict[str, Any],
            frame: CallFrame,
            active_ws: HCIRWorkspaceState,
        ) -> bool | None:
            nonlocal paused_on_bp
            matched_bps: list[CognitiveBreakpoint] = []
            for bp in self._breakpoints:
                if bp.matches(ins):
                    bp.hit_count += 1
                    matched_bps.append(bp)

            step_res = ReplayStepResult(
                step_index=step_idx,
                instruction=ins,
                syscall_result=res,
                snapshot_version=active_ws.snapshot_manager.current_version,
                node_count=active_ws.graph.node_count,
                hit_breakpoints=matched_bps,
                registers=frame.registers.snapshot(),
            )
            steps.append(step_res)
            logger.debug(
                "Replay step %d (%s) -> version %d (breakpoints=%d)",
                step_idx,
                ins.opcode,
                step_res.snapshot_version,
                len(matched_bps),
            )
            if stop_on_breakpoint and matched_bps:
                paused_on_bp = True
                logger.info("Paused replay on breakpoint at step %d (%s)", step_idx, ins.opcode)
                return False
            return True

        actual_receipt: ExecutionReceipt | None = None
        use_atomic = not stop_on_breakpoint and (
            expected_receipt.atomic if expected_receipt is not None else True
        )
        resolved_tenant = (replay_ws.tenant_id or "default").strip() or "default"
        resolved_scope = f"{resolved_tenant}:{base_ws.branch_name}"
        try:
            res = await interpreter.execute(stream, step_hook=_on_step, atomic=use_atomic)
            evt0 = res.events[0] if res.events else {}
            tx_committed_ids = list(evt0.get("committed_tx_ids", [])) or [
                tx.id for tx in replay_tx_mgr.committed_log
            ]
            rejected_txs = list(evt0.get("rejected_txs", []))
            comp_records = list(evt0.get("compensation_records", []))
            committed_digests, comp_digests = collect_tx_digests(
                replay_tx_mgr, tx_committed_ids, comp_records
            )
            verification_results = summarize_verification_results(
                replay_tx_mgr, tx_committed_ids, rejected_txs
            )
            actual_receipt = ExecutionReceipt(
                author=stream.author,
                instruction_stream_hash=stream.compute_hash(),
                instruction_stream_full_hash=stream.compute_full_hash(),
                semantic_stream_hash=stream.compute_semantic_full_hash(),
                input_snapshot_version=initial_ver,
                final_snapshot_version=replay_ws.snapshot_manager.current_version,
                input_state_hash=input_state_hash,
                final_state_hash=replay_ws.graph.content_hash(),
                transactions_committed=tx_committed_ids,
                committed_tx_digests=committed_digests,
                transactions_rejected=rejected_txs,
                compensated_transactions=list(evt0.get("compensated_tx_ids", [])),
                compensation_records=comp_records,
                compensation_digests=comp_digests,
                failed_compensations=list(evt0.get("failed_compensations", [])),
                capabilities_used=list(evt0.get("capabilities_used", [])),
                capabilities_attempted=list(evt0.get("capabilities_attempted", [])),
                capabilities_failed=list(evt0.get("capabilities_failed", [])),
                capability_calls=list(evt0.get("capability_calls", [])),
                metrics=res.metrics,
                verification_results=verification_results,
                outputs={
                    "results": evt0.get("results", []),
                    "return_value": evt0.get("return_value"),
                    "registers": evt0.get("registers", {}),
                    "branch_mode": str(replay_ws.branch_mode.value),
                    "tenant_id": resolved_tenant,
                    "scope_key": resolved_scope,
                }
                if evt0
                else {
                    "branch_mode": str(replay_ws.branch_mode.value),
                    "tenant_id": resolved_tenant,
                    "scope_key": resolved_scope,
                },
                atomic=bool(evt0.get("atomic", use_atomic)),
                success=res.success,
                error=res.error,
            )
        finally:
            base_ws.drop_branch(branch_name)

        status = ReplayStatus.UNVERIFIABLE
        mismatches: list[str] = []
        if paused_on_bp:
            status = ReplayStatus.PAUSED
        elif expected_receipt is not None and actual_receipt is not None:
            status, mismatches = self._compare_receipts(
                expected_receipt, actual_receipt, initial_ver, strict=strict
            )
            if override_rejected:
                mismatches.append(
                    "recorded_outcomes cannot override expected_receipt.capability_calls "
                    "without allow_recorded_override=True"
                )
                status = ReplayStatus.DIVERGED
            unconsumed = replay_resolver.unconsumed_recorded_calls()
            if unconsumed:
                mismatches.append(
                    f"{len(unconsumed)} expected recorded capability call(s) were not replayed"
                )
                status = ReplayStatus.DIVERGED
            if status == ReplayStatus.MATCHED:
                logger.info("Replay verified match for receipt %s", expected_receipt.execution_id)
            else:
                logger.warning(
                    "Replay %s for receipt %s: %s",
                    status.value,
                    expected_receipt.execution_id,
                    "; ".join(mismatches),
                )

        self.last_report = ReplayReport(
            status=status,
            steps=steps,
            mismatches=mismatches,
            actual_receipt=actual_receipt,
            expected_receipt=expected_receipt,
        )
        return ReplayStepSequence(
            steps,
            status=status,
            mismatches=mismatches,
            actual_receipt=actual_receipt,
            expected_receipt=expected_receipt,
        )

    async def verify_replay(
        self,
        stream: InstructionStream,
        expected_receipt: ExecutionReceipt | None = None,
        branch_name: str = "replay_session",
        stop_on_breakpoint: bool = False,
        recorded_outcomes: Mapping[str, Sequence[Any] | Any] | None = None,
        initial_workspace: HCIRWorkspaceState | None = None,
    ) -> ReplayReport:
        """Execute replay and return the structured :class:`ReplayReport`."""
        seq = await self.replay_stream(
            stream,
            expected_receipt=expected_receipt,
            branch_name=branch_name,
            stop_on_breakpoint=stop_on_breakpoint,
            recorded_outcomes=recorded_outcomes,
            initial_workspace=initial_workspace,
        )
        return ReplayReport(
            status=seq.status,
            steps=list(seq),
            mismatches=seq.mismatches,
            actual_receipt=seq.actual_receipt,
            expected_receipt=seq.expected_receipt,
        )
