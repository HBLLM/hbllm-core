"""HCIR Learning Loop — Experience -> Reflection -> Homoiconic Skill Extraction."""

from __future__ import annotations

import logging
import math
import uuid
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.receipt import ExecutionReceipt, ExecutionReceiptLookup
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ExperienceAdmissionOutcome:
    """Canonical admission decision for an execution receipt entering learning."""

    admitted: bool
    reason: str
    receipt_issued: bool = False
    goal_verified: bool | None = None
    execution_status: str = "unknown"
    tenant_id: str = ""
    principal_id: str = ""
    world_id: str = ""


def verify_experience_admission(
    receipt: ExecutionReceipt,
    *,
    receipt_lookup: ExecutionReceiptLookup | None = None,
    tenant_id: str = "",
    principal_id: str = "",
    world_id: str = "",
    goal_verified: bool | None = None,
    require_verified_goal: bool = False,
    require_issued_receipt: bool = False,
) -> ExperienceAdmissionOutcome:
    """Validate receipt issuance, scope binding, and goal verification uniformly (ADLI-001/002)."""
    if not isinstance(receipt, ExecutionReceipt):
        return ExperienceAdmissionOutcome(admitted=False, reason="invalid_receipt_type")
    exec_status = "completed" if receipt.success and receipt.error is None else "failed"
    if not receipt.execution_id or not receipt.execution_id.strip():
        return ExperienceAdmissionOutcome(
            admitted=False,
            reason="missing_execution_id",
            execution_status=exec_status,
            goal_verified=goal_verified,
            tenant_id=tenant_id,
            principal_id=principal_id,
            world_id=world_id,
        )

    issued = False
    if receipt_lookup is not None:
        if not isinstance(receipt_lookup, ExecutionReceiptLookup):
            return ExperienceAdmissionOutcome(
                admitted=False,
                reason="invalid_receipt_lookup",
                execution_status=exec_status,
                goal_verified=goal_verified,
            )
        if not receipt_lookup.verify_issued(receipt):
            return ExperienceAdmissionOutcome(
                admitted=False,
                reason="unissued_or_tampered_receipt",
                receipt_issued=False,
                execution_status=exec_status,
                goal_verified=goal_verified,
                tenant_id=tenant_id,
                principal_id=principal_id,
                world_id=world_id,
            )
        rec = receipt_lookup.get_issued_record(receipt.execution_id)
        if rec is None:
            return ExperienceAdmissionOutcome(
                admitted=False,
                reason="receipt_record_missing",
                receipt_issued=False,
                execution_status=exec_status,
                goal_verified=goal_verified,
            )
        _, rec_tenant, _rec_scope = rec
        if tenant_id and rec_tenant and rec_tenant != tenant_id:
            return ExperienceAdmissionOutcome(
                admitted=False,
                reason="receipt_scope_mismatch",
                receipt_issued=True,
                execution_status=exec_status,
                goal_verified=goal_verified,
                tenant_id=tenant_id,
                principal_id=principal_id,
                world_id=world_id,
            )
        issued = True
    elif require_issued_receipt:
        return ExperienceAdmissionOutcome(
            admitted=False,
            reason="missing_receipt_lookup",
            receipt_issued=False,
            execution_status=exec_status,
            goal_verified=goal_verified,
            tenant_id=tenant_id,
            principal_id=principal_id,
            world_id=world_id,
        )

    if not receipt.success or receipt.error is not None:
        return ExperienceAdmissionOutcome(
            admitted=False,
            reason="execution_failed",
            receipt_issued=issued,
            execution_status=exec_status,
            goal_verified=goal_verified,
            tenant_id=tenant_id,
            principal_id=principal_id,
            world_id=world_id,
        )
    if goal_verified is False:
        return ExperienceAdmissionOutcome(
            admitted=False,
            reason="goal_not_achieved",
            receipt_issued=issued,
            execution_status=exec_status,
            goal_verified=False,
            tenant_id=tenant_id,
            principal_id=principal_id,
            world_id=world_id,
        )
    if require_verified_goal and goal_verified is not True:
        return ExperienceAdmissionOutcome(
            admitted=False,
            reason="goal_unverified",
            receipt_issued=issued,
            execution_status=exec_status,
            goal_verified=goal_verified,
            tenant_id=tenant_id,
            principal_id=principal_id,
            world_id=world_id,
        )
    return ExperienceAdmissionOutcome(
        admitted=True,
        reason="admitted",
        receipt_issued=issued,
        execution_status=exec_status,
        goal_verified=goal_verified,
        tenant_id=tenant_id,
        principal_id=principal_id,
        world_id=world_id,
    )


@dataclass
class CognitiveReflectionOutcome:
    """Outcome of reflecting on an ExecutionReceipt."""

    receipt_id: str
    utility_score: float
    should_extract_skill: bool = False
    learned_skill_name: str = ""
    description: str = ""


class SkillCompiler:
    """Compiles successful execution receipts into parameterized homoiconic `SkillNode`s."""

    def compile_receipt_to_skill(
        self,
        receipt: ExecutionReceipt,
        skill_name: str,
        description: str = "",
        tenant_id: str | None = None,
        source_stream: InstructionStream | None = None,
    ) -> SkillNode:
        """Compile a receipt into a parameterized `SkillNode` with executable `bytecode_stream`."""
        from hbllm.hcir.interpreter import SyscallAllowlist
        from hbllm.hcir.skills.library_learner import sanitize_stream_for_cross_seed
        from hbllm.hcir.stream_verifier import verify_stream

        allowlist = SyscallAllowlist(strict=True)
        body: list[Instruction] = []
        extracted_params: list[dict[str, Any]] = []
        verified_from_source = False

        if source_stream is not None and source_stream.instructions:
            sanitized_stream, extracted_params = sanitize_stream_for_cross_seed(source_stream)
            for ins in sanitized_stream.instructions:
                if ins.opcode == Opcode.EXECUTE:
                    cap = str(ins.params.get("capability", ""))
                    if allowlist.classify(cap) != "allowed":
                        raise ValueError(
                            f"Cannot compile disallowed EXECUTE capability '{cap}' into SkillNode"
                        )
            # Preserve control flow (early RETURNs and BRANCH targets) verbatim.
            body = [ins.model_copy(deep=True) for ins in sanitized_stream.instructions]
            if not any(i.opcode == Opcode.UNIFY for i in body):
                for ins in body:
                    if ins.opcode == Opcode.BRANCH and isinstance(ins.params.get("target_pc"), int):
                        ins.params = dict(ins.params)
                        ins.params["target_pc"] = int(ins.params["target_pc"]) + 1
                body.insert(
                    0,
                    Instruction(
                        opcode=Opcode.UNIFY,
                        params={"pattern": {"id": "?target"}, "bind_all": "$r0"},
                        cost_estimate=10,
                    ),
                )
            if not body or body[-1].opcode != Opcode.RETURN:
                body.append(Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}))
            if not any(ins.opcode == Opcode.BRANCH for ins in body):
                guarded_body: list[Instruction] = []
                used_miss_guard = False
                for ins in body:
                    guarded_body.append(ins)
                    if ins.opcode == Opcode.UNIFY:
                        bspec = ins.params.get("bind")
                        if isinstance(bspec, str) and bspec.startswith("$r"):
                            guarded_body.append(
                                Instruction(
                                    opcode=Opcode.BRANCH,
                                    params={
                                        "condition": "if_empty",
                                        "register": bspec,
                                        "target_label": "unify_miss",
                                    },
                                    cost_estimate=0,
                                )
                            )
                            used_miss_guard = True
                if used_miss_guard:
                    guarded_body.append(
                        Instruction(
                            opcode=Opcode.RETURN,
                            params={"yield": []},
                            label="unify_miss",
                            cost_estimate=0,
                        )
                    )
                body = guarded_body
            verified_from_source = True
        else:
            # Missing source_stream: retain an observational candidate without inventing EXECUTE ops.
            body = [
                Instruction(
                    opcode=Opcode.UNIFY,
                    params={"pattern": {"id": "?target"}, "bind_all": "$r0"},
                    cost_estimate=10,
                ),
                Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
            ]

        compiled_stream = InstructionStream(
            author="skill_compiler",
            description=description
            or f"Homoiconic skill compiled from receipt {receipt.execution_id}",
            instructions=body,
        )
        effective_params = extracted_params or [
            {"name": "target", "required": False, "default": None}
        ]
        stream_issues = [
            iss
            for iss in verify_stream(
                compiled_stream, allowlist=allowlist, parameters=effective_params
            )
            if iss.severity == "error"
        ]
        if stream_issues:
            raise ValueError(
                f"Compiled skill stream failed static verification: {stream_issues[0].message}"
            )

        lifecycle = NodeLifecycle.OBSERVED
        alpha_s = 2.0 if (receipt.success and verified_from_source) else 1.0
        beta_f = 1.0 if receipt.success else 1.0
        calibrated_rate = (
            alpha_s / (alpha_s + beta_f) if (receipt.success and verified_from_source) else 0.0
        )
        tags = (
            ["compiled_skill", "surface_sanitized", "pending_validation", skill_name]
            if verified_from_source
            else [
                "compiled_skill",
                "observational_candidate",
                "non_executable_observation",
                skill_name,
            ]
        )
        return SkillNode(
            id=f"skill_{uuid.uuid4().hex[:8]}",
            skill_name=skill_name,
            description=description or f"Auto-compiled skill from receipt {receipt.execution_id}",
            parameters=effective_params,
            precondition_pattern={"capabilities": list(receipt.capabilities_used)},
            postcondition_pattern={"skill_name": skill_name, "target": "?target"},
            bytecode_stream=compiled_stream.model_dump(),
            alpha_success=alpha_s,
            beta_failure=beta_f,
            success_rate=calibrated_rate,
            invocation_count=0,
            lifecycle=lifecycle,
            provenance=Provenance(
                created_by="skill_compiler",
                reasoning_step=receipt.final_snapshot_version,
                non_executable=not verified_from_source,
            ),
            scope=Scope(tenant_id=tenant_id) if tenant_id else Scope(),
            properties={
                "verified_from_source": verified_from_source,
                "executable": verified_from_source,
                "candidate_kind": "compiled_stream"
                if verified_from_source
                else "non_executable_observation",
                "behavioral_validated": False,
                "unique_training_support": 1 if (receipt.success and verified_from_source) else 0,
                "validation_status": "pending_validation",
                "observed_capabilities": list(receipt.capabilities_used),
            },
            tags=tags,
        )


class LearningLoopEngine:
    """Orchestrates the cognitive reflection and skill induction loop."""

    def __init__(
        self,
        workspace: HCIRWorkspaceState,
        transaction_manager: Any | None = None,
        library_learner: Any | None = None,
        *,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        strict_mode: bool = False,
        principal_id: str = "",
        world_id: str = "",
    ) -> None:
        self._workspace = workspace
        self._tx_manager = transaction_manager or workspace.transaction_manager
        self._skill_compiler = SkillCompiler()
        self._library_learner = library_learner
        self._receipt_lookup = receipt_lookup
        self._strict_mode = bool(strict_mode)
        self._principal_id = str(principal_id or "")
        self._world_id = str(world_id or "")
        self._history: list[CognitiveReflectionOutcome] = []

    def evaluate_receipt(
        self,
        receipt: ExecutionReceipt,
        user_reward: float | None = None,
        *,
        source_stream: InstructionStream | None = None,
        goal_verified: bool | None = None,
        require_verified_goal: bool | None = None,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        require_issued_receipt: bool | None = None,
    ) -> CognitiveReflectionOutcome:
        """Evaluate an ExecutionReceipt's utility score with strict receipt/goal admission."""
        if user_reward is not None and not math.isfinite(float(user_reward)):
            raise ValueError(f"Non-finite user_reward rejected: {user_reward!r}")

        eff_req_goal = (
            self._strict_mode if require_verified_goal is None else bool(require_verified_goal)
        )
        eff_req_issued = (
            self._strict_mode if require_issued_receipt is None else bool(require_issued_receipt)
        )
        eff_lookup = receipt_lookup if receipt_lookup is not None else self._receipt_lookup

        admission = verify_experience_admission(
            receipt,
            receipt_lookup=eff_lookup,
            tenant_id=str(self._workspace.tenant_id or ""),
            principal_id=self._principal_id,
            world_id=self._world_id,
            goal_verified=goal_verified,
            require_verified_goal=eff_req_goal,
            require_issued_receipt=eff_req_issued,
        )

        if not receipt.success or receipt.error is not None:
            score = -1.0
        elif not admission.admitted:
            # Unissued, mismatched, or unverified-goal executions never receive positive reward.
            score = 0.0
        else:
            rejection_penalty = len(receipt.transactions_rejected) * 0.2
            eff = max(0.0, 1.0 - (receipt.metrics.tokens_consumed / 2000.0))
            score = 0.8 - rejection_penalty + (eff * 0.2)
        if user_reward is not None:
            score = (score + float(user_reward)) / 2.0
        if not admission.admitted and goal_verified is False:
            score = min(0.0, score)
        elif not admission.admitted and admission.reason in (
            "unissued_or_tampered_receipt",
            "receipt_scope_mismatch",
            "missing_receipt_lookup",
            "invalid_receipt_lookup",
            "missing_execution_id",
        ):
            score = min(0.0, score)
        score = max(-1.0, min(1.0, score))
        has_program = len(receipt.capabilities_used) > 0 or (
            source_stream is not None and source_stream.length > 0
        )
        should_extract = score > 0.6 and admission.admitted and has_program
        outcome = CognitiveReflectionOutcome(
            receipt_id=receipt.execution_id,
            utility_score=score,
            should_extract_skill=should_extract,
            learned_skill_name=f"macro_{receipt.author}_{receipt.execution_id[:6]}"
            if should_extract
            else "",
            description=f"Auto-induced macro using capabilities: {receipt.capabilities_used}",
        )
        self._history.append(outcome)
        return outcome

    def process_and_learn(
        self,
        receipt: ExecutionReceipt,
        user_reward: float | None = None,
        author: str = "learning_loop",
        *,
        source_stream: InstructionStream | None = None,
        goal_verified: bool | None = None,
        require_verified_goal: bool | None = None,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        require_issued_receipt: bool | None = None,
    ) -> HCIRTransaction | None:
        """Evaluate receipt and commit a homoiconic SkillNode transaction."""
        eff_req_goal = (
            self._strict_mode if require_verified_goal is None else bool(require_verified_goal)
        )
        eff_req_issued = (
            self._strict_mode if require_issued_receipt is None else bool(require_issued_receipt)
        )
        eff_lookup = receipt_lookup if receipt_lookup is not None else self._receipt_lookup
        outcome = self.evaluate_receipt(
            receipt,
            user_reward=user_reward,
            source_stream=source_stream,
            goal_verified=goal_verified,
            require_verified_goal=eff_req_goal,
            receipt_lookup=eff_lookup,
            require_issued_receipt=eff_req_issued,
        )
        if not outcome.should_extract_skill:
            return None

        eff_tenant = self._workspace.tenant_id
        skill_node = self._skill_compiler.compile_receipt_to_skill(
            receipt=receipt,
            skill_name=outcome.learned_skill_name,
            description=outcome.description,
            tenant_id=eff_tenant,
            source_stream=source_stream,
        )
        tx = HCIRTransaction(
            author=author,
            tenant_id=eff_tenant,
            operations=[
                TransactionOperation(
                    op=TransactionOp.ADD_NODE,
                    node_id=skill_node.id,
                    node_data=skill_node.model_dump(),
                )
            ],
            provenance=Provenance(created_by=author),
        )
        res = self._tx_manager.commit(tx)
        if res.is_committed and self._library_learner is not None:
            record_fn = getattr(self._library_learner, "record_receipt", None)
            if callable(record_fn):
                record_fn(
                    receipt,
                    source_stream=source_stream,
                    tenant_id=eff_tenant,
                    principal_id=self._principal_id,
                    world_id=self._world_id,
                    goal_verified=goal_verified,
                    require_verified_goal=eff_req_goal,
                    receipt_lookup=eff_lookup,
                    require_issued_receipt=eff_req_issued,
                )
        return tx if res.is_committed else None
