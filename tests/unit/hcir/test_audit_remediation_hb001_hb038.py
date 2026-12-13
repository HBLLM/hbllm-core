"""Comprehensive regression tests covering audit findings HB-001 through HB-038."""

from __future__ import annotations

import asyncio
import math
import sqlite3
import sys
import time
from typing import Any

import pytest

from hbllm.benchmarks.language_heldout_eval import _evaluate_case_response
from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.context import HCIRExecutionContext
from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
from hbllm.hcir.grounding.bus.ring_buffer import BoundedRingBuffer
from hbllm.hcir.grounding.contracts.actions import (
    ActionExecutionRecord,
    RenderedActionPayload,
    SymbolicActionIntent,
)
from hbllm.hcir.grounding.contracts.enums import (
    ActionLifecycleState,
    ModalitySource,
    OverflowPolicy,
)
from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
from hbllm.hcir.grounding.contracts.references import GroundedEntityRef
from hbllm.hcir.grounding.epistemics.fusion import DependencyGroupEvidenceFusion
from hbllm.hcir.interpreter import HCIRInterpreter, SyscallAllowlist
from hbllm.hcir.kernel.capability_resolver import CapabilityImplementation, CapabilityResolver
from hbllm.hcir.kernel.capability_sandboxing import (
    CapabilityPermissions,
    CapabilityResourceLimits,
    SandboxedExecutor,
)
from hbllm.hcir.kernel.governance.constitutional_verifier import ConstitutionalVerifier
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_envelope import (
    CognitiveAuthorityChain,
    KernelTransactionEnvelope,
)
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import BranchModeVerifier, SchemaVerifier
from hbllm.hcir.language.core.reference import ReferenceResolver
from hbllm.hcir.language.core.semantic_frame import EntityReference
from hbllm.hcir.learning_loop import SkillCompiler
from hbllm.hcir.memory.hierarchical_index import HierarchicalCorpusIndex
from hbllm.hcir.nodes import (
    ActionNode,
    ConceptNode,
    LearnedRuleNode,
    NodeLifecycle,
    SkillNode,
)
from hbllm.hcir.planning.belief_tree import StochasticTransitionModel
from hbllm.hcir.reasoning.operators.active_inference import ActiveInferenceOperator
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningProblem,
)
from hbllm.hcir.receipt import ExecutionReceipt, ReceiptStore
from hbllm.hcir.registers import CallFrame
from hbllm.hcir.replay_debugger import ReplayDebugger, ReplayStatus
from hbllm.hcir.skills.library_learner import LibraryLearner, anti_unify_streams
from hbllm.hcir.snn.eligibility import SpikingEligibilityTracker
from hbllm.hcir.stores import EventType, GraphEvent, InMemorySpanStore, ingest_text
from hbllm.hcir.stores.postgres_event_store import PostgresEventStore
from hbllm.hcir.stream_verifier import verify_stream
from hbllm.hcir.tier_types import WorkspaceTier
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope, SecurityLevel
from hbllm.hcir.workspace import BranchMode, HCIRWorkspaceState
from hbllm.hcir.world.causal.theory import HCIRSymbolicWorldTheory
from hbllm.hcir.world.world_belief import WorldBeliefGraph, WorldBeliefNode
from hbllm.hcir.world.world_state_interpreter import InterpretedBeliefHypothesis
from hbllm.network.messages import Message, MessageType
from hbllm.network.registry import NodeInfo, NodeType, ServiceRegistry
from hbllm.security.identity import NodeIdentity
from hbllm.security.rbac import Permission, RBACGuard, Role
from hbllm.security.trust import TrustInterceptor
from hbllm.security.trust_chain import TrustChain
from hbllm.serving.middleware.rbac import RBACMiddleware
from hbllm.serving.studio.canvas import (
    CanvasSessionHub,
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
)


class _TopLevelFailExec:
    is_available = True

    async def execute(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"error": "boom"}


class _TopLevelOkExec:
    is_available = True

    async def execute(self, _params: dict[str, Any]) -> dict[str, Any]:
        return {"ok": True}


# ── WP-A: Verifier, Governance & Kernel Integrity ───────────────────────────


def test_hb001_hb009_cfg_register_def_use_and_duplicate_labels() -> None:
    """HB-001/HB-009: Reject partial-path binds and duplicate labels."""
    partial_bind = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node": {"id": "c1", "node_type": "concept", "label": "ok"},
                    "target": "$r0",
                },
            ),
            Instruction(opcode=Opcode.BRANCH, params={"condition": "$r0 == 1", "label": "skip"}),
            Instruction(opcode=Opcode.QUERY, params={"pattern": {"label": "x"}, "target": "$r1"}),
            Instruction(opcode=Opcode.RETURN, label="skip", params={"yield": ["$r1"]}),
        ]
    )
    diags_partial = verify_stream(partial_bind)
    assert diags_partial

    dup_labels = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.RETURN, label="dup"),
            Instruction(opcode=Opcode.RETURN, label="dup"),
        ]
    )
    diags_dup = verify_stream(dup_labels)
    assert any("Duplicate" in d.message or "duplicate" in d.message.lower() for d in diags_dup)
    with pytest.raises(ValueError, match="Duplicate"):
        CallFrame(callee_id="test_callee", stream=dup_labels)


def test_hb002_schema_verifier_validates_parameter_only_modify_node() -> None:
    """HB-002: MODIFY_NODE touching only parameters re-verifies existing bytecode_stream."""
    ws = HCIRWorkspaceState()
    stream = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={
                    "capability": "math.fuzzy.defuzzify",
                    "params": {"x": "$p_target"},
                    "target": "$r0",
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    skill = SkillNode(
        id="skill_param_check",
        skill_name="param_check",
        parameters=[{"name": "target", "type": "str"}],
        bytecode_stream=stream.model_dump(),
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=skill.model_dump())],
        author="test",
    )
    verifier = SchemaVerifier()
    bad_tx = HCIRTransaction(
        author="test",
        operations=[
            TransactionOperation(
                op=TransactionOp.MODIFY_NODE,
                node_id="skill_param_check",
                changes={"parameters": []},
            )
        ],
    )
    assert not verifier.verify(bad_tx, ws)


def test_hb007_hb015_hb017_constitutional_supersede_and_policy_immutability() -> None:
    """HB-007/HB-015/HB-017: Immutable forbidden types, policy_version, valid replacement check."""
    verifier = ConstitutionalVerifier()
    assert verifier.policy_version >= 1
    assert isinstance(verifier.forbidden_node_types, frozenset)
    with pytest.raises(AttributeError):
        verifier.forbidden_node_types.add("tamper")  # type: ignore[attr-defined]

    ws = HCIRWorkspaceState(tier=WorkspaceTier.PERSISTENT)
    s1 = SkillNode(
        id="s1",
        skill_name="orig",
        scope=Scope(tenant_id="tenant_a", security_level=SecurityLevel.USER),
        bytecode_stream=InstructionStream(
            instructions=[Instruction(opcode=Opcode.RETURN)]
        ).model_dump(),
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=s1.model_dump())],
        author="test",
        tenant_id="tenant_a",
    )

    tx_self = HCIRTransaction(
        author="test",
        tenant_id="tenant_a",
        metadata={"supersedes": "s1"},
        operations=[
            TransactionOperation(
                op=TransactionOp.REMOVE_NODE,
                node_id="s1",
            )
        ],
    )
    assert not verifier.verify(tx_self, ws)


def test_hb008_hb011_hb012_budget_context_and_quarantine() -> None:
    """HB-008/HB-011/HB-012: Budget validation, envelope tenant match, and revert quarantine."""
    ctx = HCIRExecutionContext(tenant_scope=Scope(tenant_id="t_budget"))
    with pytest.raises(ValueError):
        ctx.consume_budget(-5)
    with pytest.raises(TypeError):
        ctx.consume_budget(True)  # type: ignore[arg-type]

    ws = HCIRWorkspaceState()
    tm = TransactionManager(ws, verification_stages=[], unsafe_allow_unverified=True)
    mismatch_ctx = HCIRExecutionContext(tenant_scope=Scope(tenant_id="tenant_a"))
    envelope = KernelTransactionEnvelope(
        execution_context=mismatch_ctx,
        authority_chain=CognitiveAuthorityChain(tenant="tenant_b"),
        branch_mode=BranchMode.LIVE,
    )
    tx = HCIRTransaction(
        author="tester",
        tenant_id="default",
        operations=[
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_data=ConceptNode(id="c_mm", label="x").model_dump(),
            )
        ],
    )
    commit_res = tm.commit(tx, context=envelope)
    assert not commit_res.is_committed

    def _boom_ops(
        transaction: Any, undo_entries: list[dict[str, Any]] | None = None
    ) -> list[dict[str, Any]]:
        if undo_entries is not None:
            undo_entries.append({"op": "remove_node", "node_id": "c_mm2"})
        raise RuntimeError("mid-flight boom")

    def _boom_undo(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("undo corrupt")

    tm._apply_operations = _boom_ops  # type: ignore[method-assign]
    tm._inverse_from_undo = _boom_undo  # type: ignore[method-assign]
    tx2 = HCIRTransaction(
        author="tester",
        tenant_id="default",
        operations=[
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_data=ConceptNode(id="c_mm2", label="y").model_dump(),
            )
        ],
    )
    with pytest.raises(RuntimeError, match="quarantined"):
        tm.commit(tx2)
    assert tm.is_quarantined
    tx3 = HCIRTransaction(
        author="tester",
        tenant_id="default",
        operations=[
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_data=ConceptNode(id="c_mm3", label="z").model_dump(),
            )
        ],
    )
    blocked_res = tm.commit(tx3)
    assert not blocked_res.is_committed
    tm.clear_quarantine()
    assert not tm.is_quarantined


# ── WP-B: Replay, Receipt, Hash, Capabilities, Native Digest ────────────────


@pytest.mark.asyncio
async def test_hb003_hb004_hb013_replay_modes_and_branch_isolation() -> None:
    """HB-003/HB-004/HB-013: Isolated replay blocks unrecorded syscalls & rejects branch merge."""
    ws = HCIRWorkspaceState()
    replay_branch = ws.fork("replay_branch", mode=BranchMode.REPLAY)
    bv = BranchModeVerifier()
    tx = HCIRTransaction(
        author="test",
        operations=[
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_data=ConceptNode(id="c_replay", label="replay").model_dump(),
            )
        ],
    )
    assert not bv.verify(tx, replay_branch)

    assert ws.merge_branch("replay_branch") is False

    services = KernelServices(
        workspace=ws,
        transaction_manager=TransactionManager(ws),
        capability_resolver=CapabilityResolver(),
        scheduler=KernelInstructionScheduler(),
    )
    stream = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "tool.live_danger", "params": {}, "target": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    receipt = ExecutionReceipt(
        execution_id="exec_replay_1",
        instruction_stream_hash=stream.compute_hash(),
        success=True,
    )
    steps = await ReplayDebugger(services).replay_stream(
        stream,
        expected_receipt=receipt,
        initial_workspace=ws,
    )
    assert steps.status in {ReplayStatus.DIVERGED, ReplayStatus.UNVERIFIABLE}
    assert steps.matched is False


def test_hb005_hb006_hb010_hb031_receipt_seal_cost_and_canonical_hash() -> None:
    """HB-005/HB-006/HB-010/HB-031: Sealed v2 receipts, copy isolation, cost hash, delimiter framing."""
    s1 = InstructionStream(instructions=[Instruction(opcode=Opcode.RETURN, cost_estimate=1)])
    s2 = InstructionStream(instructions=[Instruction(opcode=Opcode.RETURN, cost_estimate=9)])
    assert s1.compute_hash() != s2.compute_hash()
    assert s1.semantic_hash() == s2.semantic_hash()

    r = ExecutionReceipt(
        execution_id="rcpt_seal",
        instruction_stream_hash=s1.compute_hash(),
        success=True,
        outputs={"nested": [1, 2]},
    )
    digest = r.seal()
    assert len(digest) == 64
    assert r.verify_certificate_hash()
    r.outputs["nested"].append(999)
    assert not r.verify_certificate_hash()

    r_clean = ExecutionReceipt(
        execution_id="rcpt_store_dup",
        instruction_stream_hash=s1.compute_hash(),
        success=True,
        outputs={"ok": [1]},
    )
    store = ReceiptStore()
    store.store(r_clean)
    fetched = store.get("rcpt_store_dup")
    assert fetched is not None
    assert fetched is not r_clean
    fetched.outputs["ok"].append(2)
    fetched2 = store.get("rcpt_store_dup")
    assert fetched2 is not None and fetched2.outputs["ok"] == [1]
    r_conflict = ExecutionReceipt(
        execution_id="rcpt_store_dup",
        instruction_stream_hash=s1.compute_hash(),
        success=True,
        outputs={"ok": [99]},
    )
    with pytest.raises(ValueError, match="collision"):
        store.store(r_conflict)

    # HB-031: Native Rust & Python fallback canonical_hash prevent comma delimiter collisions.
    g1 = CognitiveGraph(enable_native_substrate=True)
    g2 = CognitiveGraph(enable_native_substrate=True)
    g1.add_node(ConceptNode(id="same", label="alpha", provenance=Provenance(sources=["a,b"])))
    g2.add_node(ConceptNode(id="same", label="alpha", provenance=Provenance(sources=["a", "b"])))
    assert g1.content_hash() != g2.content_hash()


@pytest.mark.asyncio
async def test_hb014_failed_capability_not_in_executed_capabilities() -> None:
    """HB-014: Capabilities returning errors land in capabilities_failed, never capabilities_used."""
    ws = HCIRWorkspaceState()
    resolver = CapabilityResolver()
    resolver.register(
        CapabilityImplementation(
            capability_name="math.mock_fail",
            implementation_id="mock_fail_impl",
            executor=_TopLevelFailExec(),
        )
    )
    services = KernelServices(
        workspace=ws,
        transaction_manager=TransactionManager(ws),
        capability_resolver=resolver,
        scheduler=KernelInstructionScheduler(),
    )
    interp = HCIRInterpreter(
        ws,
        services,
        syscall_allowlist=SyscallAllowlist(strict=False, extra_allowed={"math.mock_fail"}),
    )
    stream = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.mock_fail", "params": {}, "target": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    _, receipt = await interp.execute_with_receipt(stream)
    assert "math.mock_fail" in receipt.capabilities_failed
    assert "math.mock_fail" not in receipt.capabilities_used


# ── WP-C: Skill Compilation, LibraryLearner, Index & World Theory ───────────


def test_hb022_hb023_skill_compiler_observational_and_branch_remap() -> None:
    """HB-022/HB-023: Safe branch remapping + no fake EXECUTE synthesis when source_stream absent."""
    compiler = SkillCompiler()
    receipt = ExecutionReceipt(
        execution_id="rcpt_obs",
        instruction_stream_hash="0" * 64,
        success=True,
        capabilities_used=["shell.exec"],
        outputs={"step_trace": []},
    )
    obs_skill = compiler.compile_receipt_to_skill(receipt, skill_name="obs_only", tenant_id="t1")
    assert obs_skill.lifecycle == NodeLifecycle.OBSERVED
    assert "observational_candidate" in obs_skill.tags
    assert obs_skill.bytecode_stream is not None
    obs_stream = InstructionStream(**obs_skill.bytecode_stream)
    assert all(i.opcode != Opcode.EXECUTE for i in obs_stream.instructions)

    branching_source = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node": {"id": "g1", "node_type": "concept", "label": "ok"},
                    "target": "$r0",
                },
            ),
            Instruction(opcode=Opcode.BRANCH, params={"condition": "$r0 == 1", "target_pc": 2}),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    compiled = compiler.compile_receipt_to_skill(
        receipt,
        skill_name="branch_skill",
        source_stream=branching_source,
    )
    assert compiled.bytecode_stream is not None
    compiled_stream = InstructionStream(**compiled.bytecode_stream)
    branch_insts = [i for i in compiled_stream.instructions if i.opcode == Opcode.BRANCH]
    assert branch_insts[0].params["target_pc"] == 3


def test_hb024_hb025_hb026_hb037_learner_index_and_theory_sync() -> None:
    """HB-024/HB-025/HB-026/HB-037: Unique support, commit-guarded index/promotion, theory prune."""
    learner = LibraryLearner(min_mdl_gain=0.01)
    stream = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={"capability": "math.fuzzy.defuzzify", "params": {"x": 1}, "target": "$r0"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ]
    )
    r_dup = ExecutionReceipt(
        execution_id="same_exec_id",
        instruction_stream_hash=stream.compute_hash(),
        success=True,
    )
    learner.record_receipt(r_dup, source_stream=stream)
    learner.record_receipt(r_dup, source_stream=stream)
    assert len(learner.wake_traces) == 1

    stream_target = InstructionStream(
        instructions=[
            Instruction(
                opcode=Opcode.QUERY,
                params={"pattern": {"label": "obj_a"}, "bind": "$r1"},
            ),
            Instruction(
                opcode=Opcode.QUERY,
                params={"pattern": {"label": "obj_b"}, "bind": "$r1"},
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r1"]}),
        ]
    )
    anti = anti_unify_streams(
        stream_target, stream_target, strip_surface_ids=False, skill_name="zero_param"
    )
    assert anti is not None
    assert anti.parameters == []
    ret_insts = [i for i in anti.stream.instructions if i.opcode == Opcode.RETURN]
    assert ret_insts[0].params["yield"] == ["$r1"]

    class _FailingWorkspace(HCIRWorkspaceState):
        def commit_operations(self, operations: Any, author: str = "test", **kwargs: Any) -> Any:
            raise RuntimeError("commit vetoed")

    span_store = InMemorySpanStore()
    ingest_text(
        span_store,
        "Alpha requires Beta.\nBeta causes Gamma.\n" * 8,
        tenant_id="t1",
        doc_id="doc1",
        target_span_bytes=120,
        min_span_bytes=40,
        overlap_bytes=0,
    )
    idx = HierarchicalCorpusIndex(use_native_graph=False)
    with pytest.raises(RuntimeError, match="commit vetoed"):
        idx.build_from_span_store(
            span_store,
            tenant_id="t1",
            doc_id="doc1",
            workspace=_FailingWorkspace(),
        )
    assert idx.get_global_map("t1", "doc1") is None

    ws = HCIRWorkspaceState()
    rule = LearnedRuleNode(
        id="lr_1",
        scope=Scope(tenant_id="default", security_level=SecurityLevel.USER),
        condition="step",
        prediction="move",
        confidence=0.9,
        lifecycle=NodeLifecycle.ACTIVE,
    )
    ws.commit_operations(
        [TransactionOperation(op=TransactionOp.UPSERT_NODE, node_data=rule.model_dump())],
        author="test",
    )
    theory = HCIRSymbolicWorldTheory()
    theory.hydrate_from_workspace(ws)
    assert "lr_1" in theory.learned_rules
    res_archive = ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.MODIFY_NODE,
                node_id="lr_1",
                changes={"lifecycle": NodeLifecycle.ARCHIVED.value},
            )
        ],
        author="test",
    )
    assert res_archive.is_committed
    theory.hydrate_from_workspace(ws)
    assert "lr_1" not in theory.learned_rules


# ── WP-D: Epistemic Probability, SNN & Belief Tree ──────────────────────────


def test_hb018_hb019_hb020_hb021_hb029_hb030_epistemic_and_bounds() -> None:
    """HB-018..021, HB-029..030: WorldBelief persistence, bounded fusion, eligibility, belief tree."""
    wb = WorldBeliefNode(belief_id="h1", subject="door", predicate="state", value="door_open")
    wb.update_distribution({"door_open": 3.0, "door_closed": 1.0})
    ops = wb.to_transaction_operations()
    assert ops[0].node_data is not None
    restored = WorldBeliefNode.from_node_data(ops[0].node_data)
    assert math.isclose(restored.distribution["door_open"], 0.75, rel_tol=1e-6)

    wbg = WorldBeliefGraph()
    wbg.ingest_hypotheses(
        [
            InterpretedBeliefHypothesis(
                subject="door",
                predicate="state",
                value="door_locked",
                confidence=0.6,
                evidence_source="vision",
            ),
            InterpretedBeliefHypothesis(
                subject="door",
                predicate="state",
                value="door_open",
                confidence=0.8,
                evidence_source="audio",
            ),
        ]
    )
    b_node = wbg.get_belief("b_door_state")
    assert b_node is not None
    assert "door_locked" in b_node.distribution and "door_open" in b_node.distribution
    assert set(b_node.evidence_sources) >= {"vision", "audio"}

    fusion = DependencyGroupEvidenceFusion()
    with pytest.raises(ValueError):
        fusion.fuse([], prior_probability=1.5)
    recs = [
        EvidenceRecord(
            evidence_id=f"ev_{i}",
            observation_id="obs_1",
            source_channel_id="cam_1",
            modality=ModalitySource.VISION,
            model_name="m",
            model_version="1",
            dependency_group=f"grp_{i}",
            perceptual_score=0.95,
            calibrated_likelihood=0.99,
            evidence_strength=1.0,
        )
        for i in range(200)
    ]
    fres = fusion.fuse(recs)
    assert math.isfinite(fres.posterior_probability) and 0.0 < fres.posterior_probability <= 1.0

    graph = CognitiveGraph()
    act_dist = ActionNode(
        id="a_dist",
        intent="probe",
        action_type="probe",
        properties={
            "outcome_distribution": {"ok": 0.5, "fail": 0.5},
            "expected_reward": 0.5,
        },
    )
    act_fallback = ActionNode(id="a_fb", intent="noop", action_type="noop")
    graph.add_node(act_dist)
    graph.add_node(act_fallback)
    op = ActiveInferenceOperator()
    prob = ReasoningProblem(problem_id="p1", problem_type=ProblemType.PLANNING, description="rank")
    res = op.execute(
        prob,
        CognitiveContext(graph_view=FrozenGraphView.from_graph(graph), problem=prob),
    )
    evals = {e["action"]: e for e in res.conclusions["rankings"]}
    assert evals["probe"]["heuristic_fallback"] is False
    assert evals["noop"]["heuristic_fallback"] is True

    tracker = SpikingEligibilityTracker(max_coincidences=4)
    tracker.record_action("press", step=1)
    c1 = tracker.attribute_effect("light_on", step=2, event_id="ev_1", episode_id="ep_1")
    c2 = tracker.attribute_effect("light_on", step=2, event_id="ev_1", episode_id="ep_1")
    assert len(c1) == 1 and c2 == []

    stm = StochasticTransitionModel(max_states=2, max_outcomes_per_state=2, max_action_priors=2)
    with pytest.raises(ValueError):
        StochasticTransitionModel(max_states=0)
    for i in range(5):
        stm.record(
            prev_sig=f"s{i}".encode(),
            action_id=f"a{i}",
            pkey="k",
            curr_sig=f"c{i}".encode(),
            curr_facts={},
            step_reward=1.0,
            is_success=True,
            is_failure=False,
        )
    assert len(stm.outcomes) <= 2 and len(stm.action_priors) <= 2


# ── WP-E: Reference, RingBuffer, Gateway, Canvas ───────────────────────────


def test_hb027_hb028_hb035_hb036_grounding_reference_and_canvas() -> None:
    """HB-027/028/035/036: Anaphora mismatch returns None; ring deadline; gateway binding; canvas resync."""
    rr = ReferenceResolver()
    rr.register_mention(entity_id="e_cup", concept_name="cup", properties={"color": "red"})
    assert (
        rr.resolve_anaphor(
            EntityReference(raw_text="blue box", concept_name="box", specifier="anaphoric")
        )
        is None
    )
    assert rr.resolve_anaphor(EntityReference(raw_text="it", specifier="anaphoric")) is not None

    buf: BoundedRingBuffer[int] = BoundedRingBuffer(
        1, overflow_policy=OverflowPolicy.BLOCK_PRODUCER
    )
    assert buf.push(1) is True
    t0 = time.monotonic()
    assert buf.push(2, timeout=0.05) is False
    assert (time.monotonic() - t0) < 0.5

    gw = ActionValidationGateway()
    intent = SymbolicActionIntent(
        intent_id="i_1",
        action_type="DELETE",
        target_ref=GroundedEntityRef("e_box"),
        preconditions=("gripper_empty == True",),
        expected_outcomes=("deleted == True",),
    )
    payload = RenderedActionPayload(
        payload_id="p_1",
        intent_id="i_1",
        renderer_name="sim",
        execution_channel="sim",
        payload_data={"speed": 1.0},
    )
    world = {"tracked_entities": {"e_box": {"confidence": 0.9}}, "gripper_empty": True}
    val = gw.validate_action(intent, payload, world)
    assert val.is_authorized and val.requires_human_confirmation

    unconfirmed = gw.dispatch_action(intent, payload, val)
    assert unconfirmed.state == ActionLifecycleState.FAILED

    tampered = RenderedActionPayload(
        payload_id="p_1",
        intent_id="i_1",
        renderer_name="sim",
        execution_channel="sim",
        payload_data={"speed": 999.0},
    )
    tampered_rec = gw.dispatch_action(intent, tampered, val, human_confirmed=True)
    assert tampered_rec.state == ActionLifecycleState.FAILED

    intent_no_exp = SymbolicActionIntent(
        intent_id="i_2",
        action_type="GRASP",
        target_ref=GroundedEntityRef("e_box"),
    )
    rep = ActionExecutionRecord(
        intent_id="i_2",
        payload_id="p_1",
        state=ActionLifecycleState.EXECUTION_REPORTED,
    )
    ver_empty = gw.verify_outcome(rep, intent_no_exp, {})
    assert not ver_empty.outcome_verified

    hub = CanvasSessionHub(max_pending_ops=16)
    ops = tuple(ScenePatchOp(op=ScenePatchOpType.UPSERT, id=f"item_{i}") for i in range(25))
    hub.enqueue_patch(ScenePatch(tenant_id="t1", scene_id="s1", seq=1, ops=ops))
    flushed = asyncio.run(hub.flush_now("t1", "s1"))
    assert len(flushed) == 1
    assert flushed[0].ops[0].op == ScenePatchOpType.CLEAR
    assert len(flushed[0].ops) == 26


# ── WP-F: Sandbox, RBAC, TrustChain/Interceptor, PostgresEventStore ────────


@pytest.mark.asyncio
async def test_hb016_strict_rlimit_fails_closed() -> None:
    """HB-016: Strict resource-limit mode fails closed on macOS when RLIMIT_AS cannot be set below mappings."""
    executor = SandboxedExecutor(
        inner_executor=_TopLevelOkExec(),
        permissions=CapabilityPermissions(),
        resource_limits=CapabilityResourceLimits(
            max_memory_mb=1,
            max_cpu_seconds=2,
            strict_resource_limits=True,
        ),
    )
    if sys.platform == "darwin":
        with pytest.raises(PermissionError, match="RLIMIT_AS"):
            await executor.execute({})


@pytest.mark.asyncio
async def test_hb033_hb034_hb038_rbac_trust_and_postgres_concurrency() -> None:
    """HB-033/034/038: Default-deny RBAC, TrustChain owner pinning, PostgresEventStore stale head reject."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    guard = RBACGuard()
    guard.assign_role("t1", "u_member", Role.MEMBER)
    app = FastAPI()
    app.add_middleware(RBACMiddleware, rbac_guard=guard)

    @app.get("/unmapped/secret")
    async def secret_route() -> dict[str, bool]:
        return {"leak": True}

    client = TestClient(app)
    assert client.get("/unmapped/secret").status_code == 401
    assert client.get("/health/extra-secret").status_code == 401

    assert RBACMiddleware._match_permission("POST", "/v1/toolshed") is None
    assert RBACMiddleware._match_permission("POST", "/v1/tools") == Permission.TOOL_EXECUTE

    owner = NodeIdentity.generate()
    rogue = NodeIdentity.generate()
    node = NodeIdentity.generate()
    pinned = TrustChain(owner_identity=owner)
    forged_sig = TrustChain(owner_identity=rogue).sign_node_registration(
        "worker_1", node.public_key_b64
    )
    assert not pinned.verify_node_registration(
        "worker_1", node.public_key_b64, forged_sig, rogue.public_key_b64
    )

    reg = ServiceRegistry()
    await reg.register(
        NodeInfo(node_id="worker_1", node_type=NodeType.ROUTER, capabilities=["chat"])
    )
    interceptor = TrustInterceptor(reg)
    spoof = Message(
        id="msg_spoof_1",
        type=MessageType.EVENT,
        source_node_id="system",
        topic="kernel.command",
        payload={},
    )
    assert await interceptor(spoof) is None

    class _SQLiteAsPgCursor:
        def __init__(self, cur: sqlite3.Cursor) -> None:
            self._cur = cur

        def execute(self, sql: str, params: Any = None) -> None:
            sql_s = sql.replace("%s", "?")
            if "ON CONFLICT (key) DO UPDATE" in sql_s:
                sql_s = sql_s.replace("EXCLUDED.value", "excluded.value")
            self._cur.execute(sql_s, params or ())

        def fetchone(self) -> Any:
            return self._cur.fetchone()

        def fetchall(self) -> list[Any]:
            return self._cur.fetchall()

        def close(self) -> None:
            self._cur.close()

    class _SQLiteAsPgConn:
        def __init__(self) -> None:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)

        def cursor(self) -> _SQLiteAsPgCursor:
            return _SQLiteAsPgCursor(self._conn.cursor())

        def commit(self) -> None:
            self._conn.commit()

        def rollback(self) -> None:
            self._conn.rollback()

        def close(self) -> None:
            self._conn.close()

    shared_conn = _SQLiteAsPgConn()
    store_a = PostgresEventStore(connection=shared_conn, verify_on_open=False)
    store_b = PostgresEventStore(connection=shared_conn, verify_on_open=False)
    store_a.append(
        GraphEvent(sequence=1, event_type=EventType.NODE_ADDED, timestamp=1.0, author="a", data={})
    )
    with pytest.raises(ValueError, match="Concurrent"):
        store_b.append(
            GraphEvent(
                sequence=1, event_type=EventType.NODE_ADDED, timestamp=2.0, author="b", data={}
            )
        )
    assert store_a.verify_chain_integrity()


# ── WP-G: Held-Out Language Eval Negation & Abstention Checks ──────────────


def test_hb032_language_heldout_eval_rejects_abstention_on_positive_case() -> None:
    """HB-032: Positive expectation must reject boilerplate abstention & forbidden tokens."""

    class _DummyRes:
        def __init__(self, response_text: str, is_known: bool = True) -> None:
            self.response_text = response_text
            self.is_success = True
            self.epistemic_state = type("_Ep", (), {"is_known": is_known})()

    ok, reason = _evaluate_case_response(
        {"expect_substrings": ["bench"]},
        _DummyRes("I do not have sufficient knowledge about bench."),
    )
    assert not ok and reason == "unexpected_abstention"

    ok_forbid, reason_forbid = _evaluate_case_response(
        {"expect_substrings": ["prism"], "forbid_substrings": ["unknown"]},
        _DummyRes("prism is unknown."),
    )
    assert not ok_forbid and reason_forbid.startswith("forbidden_substring")
