"""Regression and integrity tests for NCIO-1A (NCIO-001, NCIO-002, NCIO-023).

Verifies:
- Conflict preservation and order-independent deterministic merge (never overwriting).
- Dependent shared-evidence deduplication vs independent evidence noisy-OR fusion.
- Paired best_action / action_id atomic propagation.
- Scope, multi-tenant, principal ACL, and tombstone/superseded isolation across
  FrozenGraphView, UnifiedReasoningRuntime, and VM Opcode.UNIFY.
- Zero existence oracle for unauthorized explicit IDs and pre-materialization budget gate.
- Precondition and snapshot revalidation before commit (`revalidate_and_commit`).
- Non-atomic VM write failures skip binding and double result emission.
"""

from __future__ import annotations

import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import BeliefNode, CognitiveGraph, FactNode
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
from hbllm.hcir.kernel.event_bus import KernelEventBus
from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import NodeLifecycle
from hbllm.hcir.reasoning.operators.base import (
    CanonicalConclusionIdentity,
    CognitiveContext,
    CognitiveResult,
    ConclusionKind,
    EpistemicTruthValue,
    FrozenGraphView,
    ProblemType,
    ReasoningBudget,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
    TypedConclusion,
)
from hbllm.hcir.reasoning.operators.registry import OperatorRegistry
from hbllm.hcir.reasoning.unified_runtime import RuntimeConfig, UnifiedReasoningRuntime
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope, SecurityLevel, UncertaintyVector
from hbllm.hcir.workspace import HCIRWorkspaceState


class _StubOperator:
    def __init__(self, op_id: str, result: CognitiveResult) -> None:
        self._id = op_id
        self._result = result

    @property
    def operator_id(self) -> str:
        return self._id

    @property
    def operator_name(self) -> str:
        return self._id

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(self, problem: ReasoningProblem, context: CognitiveContext) -> float:
        return 0.9

    def estimated_cost(self, problem: ReasoningProblem, context: CognitiveContext) -> ResourceCost:
        return ResourceCost(wall_clock_ms=1.0, operators_invoked=1)

    def execute(self, problem: ReasoningProblem, context: CognitiveContext) -> CognitiveResult:
        return self._result


def _runtime_with_ops(*ops: _StubOperator) -> UnifiedReasoningRuntime:
    reg = OperatorRegistry()
    for op in ops:
        reg.register(op)
    return UnifiedReasoningRuntime(
        registry=reg,
        config=RuntimeConfig(),
    )


def test_ncio_001_conflicting_operators_order_independent_and_suppressed() -> None:
    g = CognitiveGraph()
    fact = FactNode(claim="sensor_a triggered", scope=Scope(tenant_id="t1"))
    g.add_node(fact)

    ident_pos = CanonicalConclusionIdentity(
        subject="valve_1", predicate="is_safe", object_value="true", polarity=True
    )
    ident_neg = CanonicalConclusionIdentity(
        subject="valve_1", predicate="is_safe", object_value="true", polarity=False
    )

    tx_pos = TransactionOperation(
        op=TransactionOp.UPSERT_NODE,
        node_id="valve_claim_pos",
        node_data=BeliefNode(claim="valve_1 is safe", scope=Scope(tenant_id="t1")).model_dump(
            mode="json"
        ),
    )
    tx_neg = TransactionOperation(
        op=TransactionOp.UPSERT_NODE,
        node_id="valve_claim_neg",
        node_data=BeliefNode(claim="valve_1 is unsafe", scope=Scope(tenant_id="t1")).model_dump(
            mode="json"
        ),
    )

    res_a = CognitiveResult(
        status=ResultStatus.SUCCESS,
        operator_id="op_a",
        confidence=0.82,
        conclusions={"best_action": "open_valve", "action_id": "act_open", "safe": True},
        typed_conclusions=[
            TypedConclusion(
                identity=ident_pos,
                truth_value=EpistemicTruthValue.TRUE,
                kind=ConclusionKind.ACTION_RECOMMENDATION,
                confidence=0.82,
                evidence_ids=("ev1",),
                observation_source_ids=("src_1",),
                operator_id="op_a",
                proposed_transitions=(tx_pos,),
            )
        ],
        proposed_transitions=[tx_pos],
    )
    res_b = CognitiveResult(
        status=ResultStatus.SUCCESS,
        operator_id="op_b",
        confidence=0.79,
        conclusions={"best_action": "close_valve", "action_id": "act_close", "safe": False},
        typed_conclusions=[
            TypedConclusion(
                identity=ident_neg,
                truth_value=EpistemicTruthValue.FALSE,
                kind=ConclusionKind.ACTION_RECOMMENDATION,
                confidence=0.79,
                evidence_ids=("ev2",),
                observation_source_ids=("src_2",),
                operator_id="op_b",
                proposed_transitions=(tx_neg,),
            )
        ],
        proposed_transitions=[tx_neg],
    )

    problem = ReasoningProblem(
        problem_id="p_conflict",
        problem_type=ProblemType.CUSTOM,
        description="Should valve_1 be opened?",
        focus_node_ids=(fact.id,),
    )

    rt_ab = _runtime_with_ops(_StubOperator("op_a", res_a), _StubOperator("op_b", res_b))
    rt_ba = _runtime_with_ops(_StubOperator("op_b", res_b), _StubOperator("op_a", res_a))

    trace_ab = rt_ab.reason(g, problem, scope=Scope(tenant_id="t1"))
    trace_ba = rt_ba.reason(g, problem, scope=Scope(tenant_id="t1"))

    assert trace_ab.final_result is not None and trace_ba.final_result is not None
    final_ab, final_ba = trace_ab.final_result, trace_ba.final_result

    # Conflict is surfaced and never silently overwritten
    assert final_ab.status_detail == "conflicted"
    assert final_ba.status_detail == "conflicted"
    assert final_ab.conflicts
    assert any(
        tc.truth_value == EpistemicTruthValue.CONFLICTED and len(tc.alternatives) == 2
        for tc in final_ab.typed_conclusions
    )
    # Order-independent equivalence
    assert final_ab.conclusions == final_ba.conclusions
    assert [
        (tc.identity.canonical_digest(), tc.truth_value, len(tc.alternatives))
        for tc in final_ab.typed_conclusions
    ] == [
        (tc.identity.canonical_digest(), tc.truth_value, len(tc.alternatives))
        for tc in final_ba.typed_conclusions
    ]
    # Disputed transitions suppressed and commit refused
    assert final_ab.proposed_transitions == []
    ws = HCIRWorkspaceState(graph=g, tenant_id="t1")
    ok, reason = UnifiedReasoningRuntime.revalidate_and_commit(trace_ab, ws)
    assert not ok
    assert reason in ("no_proposed_transaction", "ineligible_result_status:conflicted")


def test_ncio_001_evidence_dedup_and_paired_action_id() -> None:
    ident = CanonicalConclusionIdentity(subject="room", predicate="has_power", object_value="true")
    # Same underlying observation source -> must NOT compound confidence
    shared_1 = CognitiveResult(
        status=ResultStatus.SUCCESS,
        operator_id="op_low_action",
        confidence=0.60,
        conclusions={"best_action": "wait", "action_id": "act_wait"},
        typed_conclusions=[
            TypedConclusion(
                identity=ident,
                confidence=0.60,
                evidence_ids=("e_copy_1",),
                observation_source_ids=("sensor_shared",),
                operator_id="op_low_action",
            )
        ],
    )
    shared_2 = CognitiveResult(
        status=ResultStatus.SUCCESS,
        operator_id="op_high_action",
        confidence=0.80,
        conclusions={"best_action": "reset_breaker", "action_id": "act_reset"},
        typed_conclusions=[
            TypedConclusion(
                identity=ident,
                confidence=0.80,
                evidence_ids=("e_copy_2",),
                observation_source_ids=("sensor_shared",),
                operator_id="op_high_action",
            )
        ],
    )
    # Independent observation source -> raises fused confidence cleanly via noisy-OR
    indep = CognitiveResult(
        status=ResultStatus.SUCCESS,
        operator_id="op_indep",
        confidence=0.50,
        conclusions={},
        typed_conclusions=[
            TypedConclusion(
                identity=ident,
                confidence=0.50,
                evidence_ids=("e_indep",),
                observation_source_ids=("sensor_independent",),
                operator_id="op_indep",
            )
        ],
    )

    rt = _runtime_with_ops(
        _StubOperator("op_low_action", shared_1),
        _StubOperator("op_high_action", shared_2),
    )
    merged_shared = rt._merge_results(
        [shared_1, shared_2],
        ReasoningProblem(problem_id="p1", problem_type=ProblemType.CUSTOM),
    )
    # Shared source maxes at 0.80 rather than noisy-OR (1 - 0.4 * 0.2 = 0.92)
    assert merged_shared.typed_conclusions[0].confidence == pytest.approx(0.80, abs=1e-6)
    # best_action stays atomically paired with op_high_action's action_id
    assert merged_shared.conclusions["best_action"] == "reset_breaker"
    assert merged_shared.conclusions["action_id"] == "act_reset"

    merged_with_indep = rt._merge_results(
        [shared_1, shared_2, indep],
        ReasoningProblem(problem_id="p2", problem_type=ProblemType.CUSTOM),
    )
    # Now two independent clusters: 1 - (1 - 0.80) * (1 - 0.50) = 0.90
    assert merged_with_indep.typed_conclusions[0].confidence == pytest.approx(0.90, abs=1e-6)


def test_ncio_001_revalidate_and_commit_rejects_post_analysis_revocation() -> None:
    g = CognitiveGraph()
    ev = FactNode(claim="evidence valid at t0", scope=Scope(tenant_id="t1"))
    g.add_node(ev)
    ws = HCIRWorkspaceState(graph=g, tenant_id="t1")

    proposed_node = FactNode(claim="derived conclusion", scope=Scope(tenant_id="t1"))
    op = TransactionOperation(
        op=TransactionOp.UPSERT_NODE,
        node_id=proposed_node.id,
        node_data=proposed_node.model_dump(mode="json"),
    )
    stub = CognitiveResult(
        status=ResultStatus.SUCCESS,
        operator_id="deducer",
        confidence=0.9,
        conclusions={"answer": "derived conclusion"},
        evidence_refs=[ev.id],
        proposed_transitions=[op],
    )
    rt = _runtime_with_ops(_StubOperator("deducer", stub))
    problem = ReasoningProblem(
        problem_id="p_rev",
        problem_type=ProblemType.CUSTOM,
        evidence_node_ids=(ev.id,),
    )
    trace = rt.reason(g, problem, scope=Scope(tenant_id="t1"), strict_scope=True)
    assert trace.proposed_transaction is not None

    # Revoke / forget the referenced evidence node before commit via TransactionManager
    revoked_ev = ev.model_copy(update={"lifecycle": NodeLifecycle.FORGOTTEN})
    tm = TransactionManager(ws, verification_stages=create_default_pipeline())
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=ev.id,
                node_data=revoked_ev.model_dump(mode="json"),
            )
        ],
        author="test_revoker",
    )

    ok, reason = UnifiedReasoningRuntime.revalidate_and_commit(
        trace, ws, transaction_manager=tm, scope=Scope(tenant_id="t1"), require_snapshot_match=False
    )
    assert not ok
    assert reason == "referenced_node_revoked_or_unavailable"
    assert not g.has_node(proposed_node.id)

    # Also test snapshot mismatch when another node mutates even without evidence revocation
    ev2 = FactNode(claim="second independent fact", scope=Scope(tenant_id="t1"))
    g2 = CognitiveGraph()
    g2.add_node(ev2)
    ws2 = HCIRWorkspaceState(graph=g2, tenant_id="t1")
    tm2 = TransactionManager(ws2, verification_stages=create_default_pipeline())
    rt2 = _runtime_with_ops(
        _StubOperator(
            "deducer",
            CognitiveResult(
                status=ResultStatus.SUCCESS,
                operator_id="deducer",
                confidence=0.9,
                conclusions={"answer": "derived conclusion 2"},
                evidence_refs=[ev2.id],
                proposed_transitions=[op],
            ),
        )
    )
    trace2 = rt2.reason(
        g2,
        ReasoningProblem(
            problem_id="p_snap",
            problem_type=ProblemType.CUSTOM,
            evidence_node_ids=(ev2.id,),
        ),
        scope=Scope(tenant_id="t1"),
        strict_scope=True,
    )
    ws2.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node=FactNode(claim="concurrent update", scope=Scope(tenant_id="t1")),
            )
        ],
        author="concurrent_writer",
    )
    ok2, reason2 = UnifiedReasoningRuntime.revalidate_and_commit(
        trace2,
        ws2,
        transaction_manager=tm2,
        scope=Scope(tenant_id="t1"),
        require_snapshot_match=True,
    )
    assert not ok2
    assert reason2 == "snapshot_hash_mismatch"


def test_ncio_002_scope_acl_tombstones_no_oracle_and_budget_gate() -> None:
    g = CognitiveGraph()
    t1_pub = FactNode(claim="tenant1 public fact", scope=Scope(tenant_id="t1"))
    t2_secret = FactNode(claim="tenant2 secret fact", scope=Scope(tenant_id="t2"))
    t1_private = FactNode(
        claim="tenant1 private fact",
        scope=Scope(tenant_id="t1", security_level=SecurityLevel.USER),
        properties={"acl_principals": ["alice"], "visibility": "private"},
    )
    t1_forgotten = FactNode(
        claim="tenant1 forgotten fact",
        scope=Scope(tenant_id="t1"),
        lifecycle=NodeLifecycle.FORGOTTEN,
    )
    t1_superseded = FactNode(
        claim="tenant1 superseded fact",
        scope=Scope(tenant_id="t1"),
        properties={"superseded": True, "superseded_by": t1_pub.id},
    )
    for n in (t1_pub, t2_secret, t1_private, t1_forgotten, t1_superseded):
        g.add_node(n)

    # Scoped FrozenGraphView must exclude cross-tenant, unauthorized private, forgotten, superseded
    view_bob = FrozenGraphView.from_graph(
        g, scope=Scope(tenant_id="t1"), principal_id="bob", include_default_tenant=False
    )
    assert view_bob.has_node(t1_pub.id)
    assert not view_bob.has_node(t2_secret.id)
    assert not view_bob.has_node(t1_private.id)
    assert not view_bob.has_node(t1_forgotten.id)
    assert not view_bob.has_node(t1_superseded.id)

    # Authorized principal sees own ACL node
    view_alice = FrozenGraphView.from_graph(
        g, scope=Scope(tenant_id="t1"), principal_id="alice", include_default_tenant=False
    )
    assert view_alice.has_node(t1_private.id)

    # FrozenGraphView immutability (MappingProxyType + __setattr__ guard)
    assert len(view_alice.all_node_ids()) >= 2
    with pytest.raises(AttributeError):
        view_alice.content_hash = "tampered"  # type: ignore[misc]
    with pytest.raises(TypeError):
        view_alice._nodes["tampered"] = t1_pub  # type: ignore[index]

    # Zero-existence-oracle: querying cross-tenant node vs non-existent ID yields identical denied response
    ok_res = CognitiveResult(
        status=ResultStatus.SUCCESS,
        operator_id="noop",
        confidence=0.9,
        conclusions={"ok": True},
    )
    rt = _runtime_with_ops(_StubOperator("noop", ok_res))

    trace_cross = rt.reason(
        g,
        ReasoningProblem(
            problem_id="p_cross",
            problem_type=ProblemType.CUSTOM,
            evidence_node_ids=(t2_secret.id,),
        ),
        scope=Scope(tenant_id="t1"),
        strict_scope=True,
    )
    trace_missing = rt.reason(
        g,
        ReasoningProblem(
            problem_id="p_missing",
            problem_type=ProblemType.CUSTOM,
            evidence_node_ids=("nonexistent_node_xyz",),
        ),
        scope=Scope(tenant_id="t1"),
        strict_scope=True,
    )
    assert trace_cross.final_result is not None and trace_missing.final_result is not None
    assert trace_cross.final_result.status == ResultStatus.ERROR
    assert trace_missing.final_result.status == ResultStatus.ERROR
    assert trace_cross.final_result.status_detail == "denied"
    assert trace_missing.final_result.status_detail == "denied"
    assert trace_cross.final_result.metadata == trace_missing.final_result.metadata

    # Pre-materialization zero-budget gate
    trace_exhausted = rt.reason(
        g,
        ReasoningProblem(
            problem_id="p_budget",
            problem_type=ProblemType.CUSTOM,
            focus_node_ids=(t1_pub.id,),
        ),
        budget=ReasoningBudget(compute_ms=0, max_operators=1),
        scope=Scope(tenant_id="t1"),
    )
    assert trace_exhausted.final_result is not None
    assert trace_exhausted.final_result.status == ResultStatus.BUDGET_EXCEEDED
    assert trace_exhausted.final_result.status_detail == "exhausted"
    assert trace_exhausted.context_hash == ""


@pytest.mark.asyncio
async def test_ncio_023_vm_unify_tenant_tombstone_and_atomic_false_integrity() -> None:
    g = CognitiveGraph()
    t1_node = FactNode(claim="alpha visible", scope=Scope(tenant_id="tenant_a"))
    t2_node = FactNode(claim="alpha secret", scope=Scope(tenant_id="tenant_b"))
    t1_dead = FactNode(
        claim="alpha dead",
        scope=Scope(tenant_id="tenant_a"),
        lifecycle=NodeLifecycle.FORGOTTEN,
    )
    for n in (t1_node, t2_node, t1_dead):
        g.add_node(n)

    ws = HCIRWorkspaceState(
        graph=g,
        tenant_id="tenant_a",
    )
    tm = TransactionManager(ws, verification_stages=create_default_pipeline())
    services = KernelServices(
        workspace=ws,
        transaction_manager=tm,
        capability_resolver=CapabilityResolver(),
        scheduler=KernelInstructionScheduler(),
        event_bus=KernelEventBus(),
    )
    interp = HCIRInterpreter(ws, services)

    stream = InstructionStream(
        author="ncio_test",
        instructions=[
            Instruction(
                opcode=Opcode.UNIFY,
                params={
                    "pattern": {"nodes": [{"var": "?n", "node_type": "fact"}]},
                    "bind": "$r0",
                },
            ),
            # Rejected ASSERT with atomic=False (cross-tenant violation rejected by constitutional verifier)
            Instruction(
                opcode=Opcode.ASSERT,
                params={
                    "node_data": {
                        "node_type": "belief",
                        "claim": "cross tenant injection",
                        "scope": {"tenant_id": "tenant_b"},
                    },
                    "bind": "$r1",
                    "atomic": False,
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]}),
        ],
    )

    res = await interp.execute(stream, atomic=False)
    evt = res.events[0]
    step_results = evt["results"]
    unify_out = step_results[0]
    matched_ids = {m["?n"] for m in unify_out.get("matches", [])}
    assert t1_node.id in matched_ids
    assert t2_node.id not in matched_ids
    assert t1_dead.id not in matched_ids

    # Exactly one ASSERT result record, never duplicated and $r1 not bound on rejection
    assert len(step_results) == 3
    assert step_results[1].get("committed") is False
    assert "$r1" not in evt["registers"]


def test_ncio_003_deduction_soundness_units_syllogisms_exceptions_and_proof_dag() -> None:
    from hbllm.hcir.reasoning.operators.deduction import DeductionOperator, verify_proof_dag

    ded = DeductionOperator()

    # 1. Fact containing "all " substring ("ball") MUST NOT be dropped; zero confidence MUST NOT become 1.0
    g = CognitiveGraph()
    g.add_node(FactNode(claim="the red ball rolls", confidence=0.95))
    g.add_node(FactNode(claim="zero conf signal is active", confidence=0.0))
    g.add_node(
        BeliefNode(
            claim="if the red ball rolls then ball hits pin",
            uncertainty=UncertaintyVector(confidence=0.9),
        )
    )
    g.add_node(
        BeliefNode(
            claim="if zero conf signal is active then false alarm",
            uncertainty=UncertaintyVector(confidence=0.9),
        )
    )
    # Quantified variable conjunction + exception
    g.add_node(
        BeliefNode(
            claim="if ?x is conductor and ?x is wet unless ?x is insulated then ?x is hazardous",
            uncertainty=UncertaintyVector(confidence=0.9),
        )
    )
    g.add_node(FactNode(claim="wire_1 is conductor", confidence=1.0))
    g.add_node(FactNode(claim="wire_1 is wet", confidence=1.0))
    g.add_node(FactNode(claim="wire_2 is conductor", confidence=1.0))
    g.add_node(FactNode(claim="wire_2 is wet", confidence=1.0))
    g.add_node(FactNode(claim="wire_2 is insulated", confidence=1.0))
    # Invalid syllogism: all A are B + some B are C MUST NOT derive all/some A are C
    g.add_node(
        BeliefNode(
            claim="all mammals are warmblooded", uncertainty=UncertaintyVector(confidence=0.95)
        )
    )
    g.add_node(
        BeliefNode(
            claim="some warmblooded are flyers", uncertainty=UncertaintyVector(confidence=0.95)
        )
    )
    g.add_node(FactNode(claim="dog is mammal", confidence=1.0))
    # Reverse rule A -> B must NEVER fire on B alone
    g.add_node(
        BeliefNode(
            claim="if rain falls then ground is wet", uncertainty=UncertaintyVector(confidence=0.95)
        )
    )
    g.add_node(FactNode(claim="ground is wet", confidence=1.0))
    # SI unit rule + compatible measurement (1500 g > 1 kg)
    g.add_node(FactNode(claim="box mass = 1500 g", confidence=1.0))
    g.add_node(
        BeliefNode(
            claim="if box mass > 1 kg then box is heavy",
            uncertainty=UncertaintyVector(confidence=0.95),
        )
    )

    prob = ReasoningProblem(problem_type=ProblemType.CONSTRAINT)
    ctx = CognitiveContext(graph_view=FrozenGraphView.from_graph(g), problem=prob)
    res = ded.execute(prob, ctx)

    assert res.status == ResultStatus.SUCCESS
    derived = set(res.conclusions["derived_claims"])
    assert "ball hits pin" in derived
    assert "false alarm" not in derived
    assert "wire_1 is hazardous" in derived
    assert "wire_2 is hazardous" not in derived
    assert "dog is warmblooded" in derived
    assert "dog is flyers" not in derived
    assert "rain falls" not in derived
    assert "box is heavy" in derived
    assert any(tc.kind == ConclusionKind.INFERENCE for tc in res.typed_conclusions)

    ok, why = verify_proof_dag(
        res.conclusions["proof_dag"],
        {
            "the red ball rolls",
            "wire_1 is conductor",
            "wire_1 is wet",
            "dog is mammal",
            "ground is wet",
            "box mass = 1500 g",
        },
    )
    assert ok, why

    # Corrupted cyclic proof DAG fails independent verification
    bad_ok, bad_why = verify_proof_dag(
        [{"conclusion": "p", "antecedents": ["p"], "confidence": 0.9, "semantic_degree": 1.0}],
        set(),
    )
    assert not bad_ok
    assert "self_loop" in bad_why or "ungrounded" in bad_why

    # 2. Contradiction suppression: P and not P derived -> emits CONFLICT_RECORD, not TRUE
    g_con = CognitiveGraph()
    g_con.add_node(FactNode(claim="switch_a is active", confidence=1.0))
    g_con.add_node(FactNode(claim="relay_1 is not open", confidence=1.0))
    g_con.add_node(
        BeliefNode(
            claim="if switch_a is active then relay_1 is open",
            uncertainty=UncertaintyVector(confidence=0.95),
        )
    )
    ctx_con = CognitiveContext(graph_view=FrozenGraphView.from_graph(g_con), problem=prob)
    res_con = ded.execute(prob, ctx_con)
    assert res_con.conflicts
    assert any(tc.truth_value == EpistemicTruthValue.CONFLICTED for tc in res_con.typed_conclusions)


def test_ncio_004_induction_calibration_relation_types_and_cluster_dedup() -> None:
    from hbllm.hcir.reasoning.operators.induction import InductionOperator

    ind = InductionOperator()

    # Correlated duplicate copies from 1 dependency_group must NOT inflate support to 5 independent entities
    g_dup = CognitiveGraph()
    for idx in range(5):
        g_dup.add_node(
            BeliefNode(
                claim=f"copy_{idx} is shiny",
                uncertainty=UncertaintyVector(confidence=0.9),
                properties={"dependency_group": "single_sensor_feed"},
            )
        )
        g_dup.add_node(
            BeliefNode(
                claim=f"copy_{idx} has value",
                uncertainty=UncertaintyVector(confidence=0.9),
                properties={"dependency_group": "single_sensor_feed"},
            )
        )
    prob = ReasoningProblem(problem_type=ProblemType.GENERALIZATION)
    res_dup = ind.execute(
        prob, CognitiveContext(graph_view=FrozenGraphView.from_graph(g_dup), problem=prob)
    )
    assert res_dup.status == ResultStatus.NO_RESULT

    # True independent entities (5 positive + 1 contrasting): relation verbs preserved, confidence < 1.0, typed HYPOTHESIS
    g_real = CognitiveGraph()
    for i in range(5):
        g_real.add_node(
            BeliefNode(claim=f"bird_{i} has wings", uncertainty=UncertaintyVector(confidence=0.95))
        )
        g_real.add_node(
            BeliefNode(claim=f"bird_{i} can fly", uncertainty=UncertaintyVector(confidence=0.95))
        )
    g_real.add_node(
        BeliefNode(claim="rock_0 is dense", uncertainty=UncertaintyVector(confidence=0.95))
    )
    g_real.add_node(
        BeliefNode(claim="rock_0 cannot fly", uncertainty=UncertaintyVector(confidence=0.95))
    )

    res_real = ind.execute(
        prob, CognitiveContext(graph_view=FrozenGraphView.from_graph(g_real), problem=prob)
    )
    assert res_real.status == ResultStatus.SUCCESS
    assert res_real.conclusions["patterns_found"] >= 1
    assert all(0.0 < g["confidence"] < 1.0 for g in res_real.conclusions["generalization_details"])
    assert any("has:wings" in c and "can:fly" in c for c in res_real.conclusions["generalizations"])
    assert all(tc.kind == ConclusionKind.HYPOTHESIS for tc in res_real.typed_conclusions)


def test_ncio_005_abduction_mechanism_vs_overlap_counterevidence_circularity() -> None:
    from hbllm.hcir.graph import HCIREdge, HCIREdgeType, PredictionErrorNode
    from hbllm.hcir.reasoning.operators.abduction import AbductionOperator

    abd = AbductionOperator()
    prob = ReasoningProblem(problem_type=ProblemType.EXPLANATION)

    # 1. Retrieval-only overlap without causal edges MUST NOT claim SUCCESS or propose committed hypotheses
    g_overlap = CognitiveGraph()
    pe = PredictionErrorNode(
        predicted_value="pressure nominal",
        observed_value="pressure dropped suddenly",
        delta=1.0,
        error_magnitude=1.0,
    )
    g_overlap.add_node(pe)
    g_overlap.add_node(
        BeliefNode(
            claim="pressure gauge dropped during maintenance",
            uncertainty=UncertaintyVector(confidence=0.9),
        )
    )
    res_ov = abd.execute(
        prob, CognitiveContext(graph_view=FrozenGraphView.from_graph(g_overlap), problem=prob)
    )
    assert res_ov.status != ResultStatus.SUCCESS
    assert res_ov.conclusions.get("has_mechanism_support") is False
    assert res_ov.proposed_transitions == []

    # 2. Mechanism-backed competing hypotheses + counterevidence + circular self-edge rejection + discriminating check
    g_mech = CognitiveGraph()
    pe2 = PredictionErrorNode(
        predicted_value="lit",
        observed_value="dark",
        delta=1.0,
        error_magnitude=1.0,
    )
    c_breaker = BeliefNode(
        claim="circuit breaker tripped", uncertainty=UncertaintyVector(confidence=0.85)
    )
    c_bulb = BeliefNode(claim="filament burned out", uncertainty=UncertaintyVector(confidence=0.85))
    disconfirm_bulb = BeliefNode(
        claim="filament is not burned out", uncertainty=UncertaintyVector(confidence=0.9)
    )
    pred_other_room = FactNode(claim="other room lights also off")
    g_mech.add_node(pe2)
    g_mech.add_node(c_breaker)
    g_mech.add_node(c_bulb)
    g_mech.add_node(disconfirm_bulb)
    g_mech.add_node(pred_other_room)
    # Self-circular edge pe2 -> pe2 must be rejected
    g_mech.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=[pe2.id], targets=[pe2.id], weight=1.0)
    )
    g_mech.add_edge(
        HCIREdge(
            edge_type=HCIREdgeType.CAUSES, sources=[c_breaker.id], targets=[pe2.id], weight=0.85
        )
    )
    g_mech.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=[c_bulb.id], targets=[pe2.id], weight=0.85)
    )
    g_mech.add_edge(
        HCIREdge(
            edge_type=HCIREdgeType.CONTRADICTS,
            sources=[disconfirm_bulb.id],
            targets=[c_bulb.id],
            weight=0.9,
        )
    )
    g_mech.add_edge(
        HCIREdge(
            edge_type=HCIREdgeType.PREDICTS,
            sources=[c_breaker.id],
            targets=[pred_other_room.id],
            weight=0.9,
        )
    )

    res_mech = abd.execute(
        prob, CognitiveContext(graph_view=FrozenGraphView.from_graph(g_mech), problem=prob)
    )
    assert res_mech.status == ResultStatus.SUCCESS
    assert res_mech.conclusions["has_mechanism_support"] is True
    # c_breaker ranks strictly above contradicted c_bulb, and pe2 self-loop absent
    hyps = res_mech.conclusions["hypotheses"]
    assert hyps[0]["claim"] == "circuit breaker tripped"
    assert all("Expected lit" not in h["claim"] for h in hyps)
    assert res_mech.conclusions["discriminating_observations"]


def test_ncio_026_registry_rejects_nan_can_handle() -> None:
    class _NanOperator(_StubOperator):
        def can_handle(self, problem: ReasoningProblem, context: CognitiveContext) -> float:
            return float("nan")

    reg = OperatorRegistry()
    reg.register(
        _NanOperator(
            "nan_op",
            CognitiveResult(status=ResultStatus.SUCCESS, operator_id="nan_op", confidence=0.9),
        )
    )
    g = CognitiveGraph()
    prob = ReasoningProblem(problem_id="p_nan", problem_type=ProblemType.CUSTOM)
    ctx = CognitiveContext(graph_view=FrozenGraphView.from_graph(g), problem=prob)
    assert reg.select(prob, ctx) == []


def test_ncio_006_causal_hyperedge_confounder_lag_and_convergent() -> None:
    from hbllm.hcir.graph import EventNode, HCIREdge, HCIREdgeType, PhysicalEntityNode
    from hbllm.hcir.reasoning.operators.causal import CausalOperator

    op = CausalOperator(max_depth=4, min_probability=0.1)

    # 1. Conjunctive hyperedge {A, B} -> C must NOT fire when only A is active in focus/evidence
    g_hyp = CognitiveGraph()
    for nid in ("A", "B", "C"):
        g_hyp.add_node(PhysicalEntityNode(id=nid, entity_name=nid))
    g_hyp.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["A", "B"], targets=["C"], weight=0.9)
    )

    prob_alone = ReasoningProblem(
        problem_type=ProblemType.CAUSAL,
        focus_node_ids=("A",),
    )
    res_alone = op.execute(
        prob_alone,
        CognitiveContext(graph_view=FrozenGraphView.from_graph(g_hyp), problem=prob_alone),
    )
    assert res_alone.status == ResultStatus.NO_RESULT
    assert res_alone.conclusions.get("blocked_conjunctive_hyperedges")

    # Both A and B present -> conjunctive hyperedge fires cleanly
    prob_both = ReasoningProblem(
        problem_type=ProblemType.CAUSAL,
        focus_node_ids=("A",),
        evidence_node_ids=("B",),
    )
    res_both = op.execute(
        prob_both, CognitiveContext(graph_view=FrozenGraphView.from_graph(g_hyp), problem=prob_both)
    )
    assert res_both.status == ResultStatus.SUCCESS
    assert any(tc.kind == ConclusionKind.CAUSAL_CLAIM for tc in res_both.typed_conclusions)

    # 2. Backdoor confounder Z -> X and Z -> Y marks identifiability as confounded_backdoor (HYPOTHESIS, not CAUSAL_CLAIM)
    g_conf = CognitiveGraph()
    for nid in ("Z", "X", "Y"):
        g_conf.add_node(PhysicalEntityNode(id=nid, entity_name=nid))
    g_conf.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["Z"], targets=["X"], weight=0.8)
    )
    g_conf.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["Z"], targets=["Y"], weight=0.8)
    )
    g_conf.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["X"], targets=["Y"], weight=0.7)
    )

    prob_conf = ReasoningProblem(problem_type=ProblemType.CAUSAL, focus_node_ids=("X",))
    res_conf = op.execute(
        prob_conf,
        CognitiveContext(graph_view=FrozenGraphView.from_graph(g_conf), problem=prob_conf),
    )
    assert res_conf.status == ResultStatus.SUCCESS
    assert res_conf.conclusions["top_chains"][0]["identifiability"] == "confounded_backdoor"
    assert "Z" in res_conf.conclusions["top_chains"][0]["confounders"]
    assert res_conf.typed_conclusions[0].kind == ConclusionKind.HYPOTHESIS

    # 3. Anti-causal EventNode temporal order (src.timestamp > tgt.timestamp) is rejected
    g_lag = CognitiveGraph()
    e_late = EventNode(id="e_late", event_kind="after", event_timestamp=100.0)
    e_early = EventNode(id="e_early", event_kind="before", event_timestamp=10.0)
    g_lag.add_node(e_late)
    g_lag.add_node(e_early)
    g_lag.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["e_late"], targets=["e_early"], weight=0.9)
    )
    prob_lag = ReasoningProblem(problem_type=ProblemType.CAUSAL, focus_node_ids=("e_late",))
    res_lag = op.execute(
        prob_lag, CognitiveContext(graph_view=FrozenGraphView.from_graph(g_lag), problem=prob_lag)
    )
    assert res_lag.status == ResultStatus.NO_RESULT


def test_ncio_007_counterfactual_do_intervention_and_derived_sensitivity() -> None:
    from hbllm.hcir.graph import (
        EvidenceNode,
        HCIREdge,
        HCIREdgeType,
        HypothesisNode,
        PhysicalEntityNode,
    )
    from hbllm.hcir.reasoning.operators.counterfactual import CounterfactualOperator

    op = CounterfactualOperator()
    g = CognitiveGraph()
    n_conf = PhysicalEntityNode(id="weather", entity_name="weather", properties={"state": "sunny"})
    n_switch = PhysicalEntityNode(id="valve", entity_name="valve", properties={"state": "open"})
    n_alarm = PhysicalEntityNode(id="alarm", entity_name="alarm", properties={"state": "off"})
    g.add_node(n_conf)
    g.add_node(n_switch)
    g.add_node(n_alarm)
    # Incoming edge weather -> valve must be mutilated under do(valve="closed")
    g.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["weather"], targets=["valve"], weight=0.9)
    )
    g.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["valve"], targets=["alarm"], weight=0.85)
    )

    hyp = HypothesisNode(
        claim="valve sealed tightly", uncertainty=UncertaintyVector(confidence=0.6)
    )
    ev = EvidenceNode(
        claim_id="pressure_drop_observed",
        source_uri="sensor://p1",
        uncertainty=UncertaintyVector(confidence=0.72),
    )
    bel = BeliefNode(claim="system nominal", uncertainty=UncertaintyVector(confidence=0.8))
    g.add_node(hyp)
    g.add_node(ev)
    g.add_node(bel)
    g.add_edge(
        HCIREdge(edge_type=HCIREdgeType.SUPPORTS, sources=[hyp.id], targets=[bel.id], weight=0.7)
    )

    view = FrozenGraphView.from_graph(g)
    before_hash = view.content_hash
    prob = ReasoningProblem(
        problem_type=ProblemType.COUNTERFACTUAL,
        parameters=(("do", {"valve": "closed"}),),
    )
    res = op.execute(prob, CognitiveContext(graph_view=view, problem=prob))

    assert view.content_hash == before_hash
    assert res.status == ResultStatus.SUCCESS
    assert res.conclusions["interventions_evaluated"] >= 1
    assert any(tc.kind == ConclusionKind.INTERVENTION_OUTCOME for tc in res.typed_conclusions)
    assert any(tc.kind == ConclusionKind.SENSITIVITY for tc in res.typed_conclusions)
    # Confidence is derived from evidence/weights, never hardcoded 0.8
    assert res.confidence != 0.8


def test_ncio_017_analogy_role_preserving_hypothesis_only() -> None:
    from hbllm.hcir.graph import HCIREdge, HCIREdgeType, PhysicalEntityNode
    from hbllm.hcir.reasoning.operators.analogy import AnalogyOperator

    g = CognitiveGraph()
    for nid in ("sun", "planet", "nucleus", "electron"):
        g.add_node(PhysicalEntityNode(id=nid, entity_name=nid))
    # Directed asymmetric roles: sun ATTRACTS planet & planet SUPPORTS/PREDICTS/CAUSES...
    g.add_edge(
        HCIREdge(edge_type=HCIREdgeType.SUPPORTS, sources=["sun"], targets=["planet"], weight=0.9)
    )
    g.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CAUSES, sources=["sun"], targets=["planet"], weight=0.9)
    )
    g.add_edge(
        HCIREdge(
            edge_type=HCIREdgeType.SUPPORTS, sources=["nucleus"], targets=["electron"], weight=0.85
        )
    )

    prob = ReasoningProblem(
        problem_type=ProblemType.ANALOGY,
        focus_node_ids=("sun", "planet", "nucleus", "electron"),
    )
    op = AnalogyOperator()
    res = op.execute(prob, CognitiveContext(graph_view=FrozenGraphView.from_graph(g), problem=prob))

    assert res.status == ResultStatus.SUCCESS
    # sun -> nucleus (outbound role preserved), planet -> electron (inbound role preserved)
    assert res.conclusions["entity_mappings"]["sun"] == "nucleus"
    assert res.conclusions["entity_mappings"]["planet"] == "electron"
    # Transfers propose OBSERVED HypothesisNodes rather than authoritative ADD_EDGE CAUSES mutations
    assert all(
        tx.op == TransactionOp.ADD_NODE
        and tx.node_data.get("lifecycle") == NodeLifecycle.OBSERVED.value
        for tx in res.proposed_transitions
    )
    assert all(tc.kind == ConclusionKind.ANALOGICAL_PROPOSAL for tc in res.typed_conclusions)


def test_ncio_contradiction_no_self_amplifying_loop() -> None:
    from hbllm.hcir.graph import HCIREdge, HCIREdgeType
    from hbllm.hcir.reasoning.operators.contradiction import ContradictionOperator

    g = CognitiveGraph()
    b1 = BeliefNode(claim="door is locked", uncertainty=UncertaintyVector(confidence=0.9))
    b2 = BeliefNode(claim="door is not locked", uncertainty=UncertaintyVector(confidence=0.9))
    g.add_node(b1)
    g.add_node(b2)
    g.add_edge(
        HCIREdge(edge_type=HCIREdgeType.CONTRADICTS, sources=[b1.id], targets=[b2.id], weight=0.95)
    )

    op = ContradictionOperator()
    prob = ReasoningProblem(problem_type=ProblemType.CONTRADICTION)

    # First run proposes ContradictionNode, does NOT re-propose already-present CONTRADICTS edge
    res1 = op.execute(
        prob, CognitiveContext(graph_view=FrozenGraphView.from_graph(g), problem=prob)
    )
    assert res1.status == ResultStatus.SUCCESS
    assert all(tx.op != TransactionOp.ADD_EDGE for tx in res1.proposed_transitions)

    # Apply proposed ContradictionNode to workspace graph cleanly and verify second run emits 0 new proposals
    ws = HCIRWorkspaceState(graph=g)
    ws.commit_operations(res1.proposed_transitions, author="contradiction_test")
    res2 = op.execute(
        prob, CognitiveContext(graph_view=FrozenGraphView.from_graph(g), problem=prob)
    )
    assert res2.conclusions["contradictions_found"] >= 1
    assert res2.conclusions["new_proposals"] == 0
    assert res2.proposed_transitions == []


def test_ncio_1d_table_unsupported_row_never_counted_supported_without_auto_repair() -> None:
    from hbllm.hcir.language.core.claim_verifier import verify_response_output
    from hbllm.hcir.language.core.response_planner import (
        AtomicClaim,
        OutputFormat,
        OutputMode,
        ResponsePlan,
    )

    claim = AtomicClaim(
        claim_id="c1",
        subject="pump",
        relation="is",
        obj="running",
        text="pump is running",
        evidence_ids=("ev1",),
    )
    plan = ResponsePlan(
        plan_id="p_tbl",
        mode=OutputMode.GROUNDED_ANSWER,
        output_format=OutputFormat.TABLE,
        language="en",
        topic="pump",
        required_claims=(claim,),
        evidence_ids=("ev1",),
        proof_ids=(),
        sections=(),
    )
    table = (
        "| # | Topic | Detail | Evidence |\n"
        "|---|---|---|---|\n"
        "| 1 | pump | pump is running | ev1 |\n"
        "| 2 | pump | pump never fails | invented |\n"
    )
    res = verify_response_output(table, plan, auto_repair=False)
    assert any("never fails" in u for u in res["unsupported_claims"])
    # Invented row is kept (no repair) but must NOT be counted as supported
    assert res["claim_precision"] < 1.0


def test_ncio_1d_instruction_plan_lowers_and_temporal_marker_logic() -> None:
    from hbllm.hcir.language.core.meaning_reasoning import _temporal_compatible

    # in-year / before-year / after-year compatibility is no longer ignored
    assert _temporal_compatible({"in_years": [2020]}, {"in_years": [2021]}) is False
    assert _temporal_compatible({"in_years": [2020]}, {"in_years": [2020]}) is True
    assert _temporal_compatible({"in_years": [2020]}, {"before_years": [2019]}) is False
    assert _temporal_compatible({"in_years": [2018]}, {"after_years": [2019]}) is False


def test_ncio_020_typed_conclusions_compile_to_response_plan() -> None:
    from hbllm.hcir.language.core.response_planner import typed_conclusions_to_response_plan

    tc_true = TypedConclusion(
        identity=CanonicalConclusionIdentity(subject="ball", predicate="is", object_value="round"),
        truth_value=EpistemicTruthValue.TRUE,
        evidence_ids=("n1",),
        confidence=0.9,
    )
    tc_conflict = TypedConclusion(
        identity=CanonicalConclusionIdentity(subject="door", predicate="is", object_value="locked"),
        truth_value=EpistemicTruthValue.CONFLICTED,
        kind=ConclusionKind.CONFLICT_RECORD,
        confidence=0.5,
    )
    tc_hyp = TypedConclusion(
        identity=CanonicalConclusionIdentity(subject="x", predicate="causes", object_value="y"),
        truth_value=EpistemicTruthValue.UNKNOWN,
        kind=ConclusionKind.HYPOTHESIS,
        confidence=0.4,
    )
    plan = typed_conclusions_to_response_plan([tc_true, tc_conflict, tc_hyp])
    texts = [c.text for c in plan.required_claims]
    assert texts[0] == "ball is round."
    assert texts[1].startswith("Conflicting evidence")
    assert texts[2].startswith("Hypothetical/unverified")
    assert plan.required_claims[0].grounded is True
    assert plan.required_claims[1].grounded is False
    assert plan.required_claims[2].grounded is False
    assert len(plan.uncertainty_notes) == 2
