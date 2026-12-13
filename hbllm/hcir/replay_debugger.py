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

import copy
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, _strict_json_dumps
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import BranchModeVerifier
from hbllm.hcir.receipt import ExecutionReceipt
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

    @staticmethod
    def _is_pure_math_alu(capability: str) -> bool:
        return capability.startswith("math.")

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
            return await self._delegate.resolve(capability)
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
            return await self._delegate.resolve_and_execute(capability, params)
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
            expected.receipt_version in ("1", "2")
            or not expected.instruction_stream_full_hash
            or not expected.input_state_hash
            or not expected.final_state_hash
        ):
            return ReplayStatus.UNVERIFIABLE, [
                "Incomplete or legacy receipt cannot satisfy strict v3 replay verification"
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
        if len(actual.transactions_committed) != len(expected.transactions_committed):
            mismatches.append(
                f"Committed transaction count mismatch: expected "
                f"{len(expected.transactions_committed)}, got {len(actual.transactions_committed)}"
            )
        if _strict_json_dumps(actual.transactions_rejected) != _strict_json_dumps(
            expected.transactions_rejected
        ):
            mismatches.append("Rejected transaction semantics diverged from expected receipt")
        if len(actual.compensated_transactions) != len(expected.compensated_transactions):
            mismatches.append(
                f"Compensated transaction count mismatch: expected "
                f"{len(expected.compensated_transactions)}, got {len(actual.compensated_transactions)}"
            )
        if len(actual.failed_compensations) != len(expected.failed_compensations):
            mismatches.append("Failed compensation count diverged from expected receipt")
        if actual.outputs != expected.outputs:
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
    ) -> ReplayStepSequence:
        """Replay an instruction stream step-by-step in an isolated REPLAY branch."""
        base_ws = initial_workspace or self._services.workspace
        initial_ver = base_ws.snapshot_manager.current_version
        input_state_hash = base_ws.graph.content_hash()
        replay_ws = base_ws.fork(branch_name, mode=BranchMode.REPLAY)
        replay_tx_mgr = self._build_replay_transaction_manager(replay_ws)
        recorded_calls = (
            list(expected_receipt.capability_calls)
            if (
                recorded_outcomes is None
                and expected_receipt is not None
                and expected_receipt.capability_calls
            )
            else None
        )
        replay_services = KernelServices(
            workspace=replay_ws,
            transaction_manager=replay_tx_mgr,
            capability_resolver=_ReplayCapabilityResolver(
                self._services.capability_resolver,
                recorded_outcomes,
                recorded_calls=recorded_calls,
                allow_live_math_alu=allow_live_math_alu,
            ),  # type: ignore[arg-type]
            scheduler=KernelInstructionScheduler(),
            tiered_workspace=None,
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
        try:
            res = await interpreter.execute(stream, step_hook=_on_step, atomic=False)
            evt0 = res.events[0] if res.events else {}
            actual_receipt = ExecutionReceipt(
                author=stream.author,
                instruction_stream_hash=stream.compute_hash(),
                instruction_stream_full_hash=stream.compute_full_hash(),
                semantic_stream_hash=stream.compute_semantic_full_hash(),
                input_snapshot_version=initial_ver,
                final_snapshot_version=replay_ws.snapshot_manager.current_version,
                input_state_hash=input_state_hash,
                final_state_hash=replay_ws.graph.content_hash(),
                transactions_committed=list(evt0.get("committed_tx_ids", []))
                or [tx.id for tx in replay_tx_mgr.committed_log],
                transactions_rejected=list(evt0.get("rejected_txs", [])),
                compensated_transactions=list(evt0.get("compensated_tx_ids", [])),
                compensation_records=list(evt0.get("compensation_records", [])),
                failed_compensations=list(evt0.get("failed_compensations", [])),
                capabilities_used=list(evt0.get("capabilities_used", [])),
                capabilities_attempted=list(evt0.get("capabilities_attempted", [])),
                capabilities_failed=list(evt0.get("capabilities_failed", [])),
                capability_calls=list(evt0.get("capability_calls", [])),
                metrics=res.metrics,
                outputs={
                    "results": evt0.get("results", []),
                    "return_value": evt0.get("return_value"),
                    "registers": evt0.get("registers", {}),
                }
                if evt0
                else {},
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
                expected_receipt, actual_receipt, initial_ver
            )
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
