"""Tests for zero-hardcoded symbolic math learning, theorem proving, and theory discovery."""

from __future__ import annotations

import pytest

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import CognitiveGraph, HCIRNodeType, SkillNode
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.reasoning.operators.base import ProblemType, ReasoningBudget, ReasoningProblem
from hbllm.hcir.reasoning.operators.registry import create_default_operator_registry
from hbllm.hcir.reasoning.operators.theory_discovery import MathematicalTheoryEngine
from hbllm.hcir.reasoning.term_algebra import (
    format_term,
    peano_term,
    prove_by_induction,
    sym_app,
    sym_var,
    term_to_dict,
    unify_terms,
)
from hbllm.hcir.reasoning.unified_runtime import UnifiedReasoningRuntime
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState


def test_first_order_unification_occurs_check_and_soundness() -> None:
    """Term unification enforces occurs checks and induction rejects false conjectures."""
    x = sym_var("?x")
    y = sym_var("?y")
    s_x = sym_app("succ", x)
    # Occurs check blocks cyclic equation ?x = succ(?x)
    assert unify_terms(x, s_x) is None

    # Valid structural unification over nested application trees
    t1 = sym_app("op", sym_app("succ", sym_app("zero")), y)
    t2 = sym_app("op", x, sym_app("succ", x))
    subst = unify_terms(t1, t2)
    assert subst is not None
    assert subst["?x"] == peano_term(1)
    assert subst["?y"] == peano_term(2)

    # Soundness: false identity op1(?x, 1) = ?x must never be proved
    eng = MathematicalTheoryEngine()
    eng.learn_operator("op1", 2, [((0, 0), 0), ((0, 2), 2), ((1, 2), 3), ((2, 3), 5)])
    bogus = prove_by_induction(
        sym_app("op1", x, peano_term(1)),
        x,
        "?x",
        eng.trusted_rules,
    )
    assert bogus is None


@pytest.mark.asyncio
async def test_math_term_syscalls_execute_via_hcir_interpreter() -> None:
    """Layer-0 math.term_unify and math.term_eval execute deterministically under strict allowlist."""
    ws = HCIRWorkspaceState(tenant_id="tenant_math_alu")
    services = KernelServices.create_default(
        ws,
        verification_pipeline=create_default_pipeline(
            default_scope=Scope(tenant_id="tenant_math_alu")
        ),
    )
    interp = HCIRInterpreter(ws, services)

    eng = MathematicalTheoryEngine()
    synth = eng.learn_operator("op1", 2, [((0, 0), 0), ((0, 1), 1), ((1, 2), 3), ((2, 2), 4)])
    assert synth is not None

    stream = InstructionStream(
        author="test_math_alu",
        instructions=[
            Instruction(
                opcode=Opcode.EXECUTE,
                params={
                    "capability": "math.term_unify",
                    "params": {
                        "term_a": term_to_dict(sym_app("f", sym_var("?a"), peano_term(2))),
                        "term_b": term_to_dict(sym_app("f", peano_term(3), sym_var("?b"))),
                    },
                    "bind": "$r0",
                },
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={
                    "capability": "math.term_eval",
                    "params": {
                        "term": term_to_dict(sym_app("op1", peano_term(3), peano_term(4))),
                        "rules": [r.to_dict() for r in synth.rules],
                    },
                    "bind": "$r1",
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0", "$r1"]}),
        ],
    )
    res = await interp.execute(stream)
    assert res.success is True
    regs = res.events[0]["registers"]
    assert regs["$r0"]["matched"] is True
    assert regs["$r1"]["decoded_int"] == 7


def test_learn_operators_theorems_and_primes_without_hardcoding() -> None:
    """Bootstrap +, *, ^, sum-of-odds theorem, counterexamples, and primes from examples."""
    eng = MathematicalTheoryEngine()

    # 1. Induce operators solely from raw input-output examples
    s1 = eng.learn_operator("op1", 2, [((0, 0), 0), ((0, 2), 2), ((1, 2), 3), ((2, 3), 5)])
    s2 = eng.learn_operator("op2", 2, [((0, 2), 0), ((1, 2), 2), ((2, 3), 6), ((3, 4), 12)])
    s3 = eng.learn_operator("op3", 2, [((0, 3), 1), ((1, 3), 3), ((2, 3), 9)])
    ssq = eng.learn_operator("seq_sq", 1, [((0,), 0), ((1,), 1), ((2,), 4), ((3,), 9), ((4,), 16)])
    assert s1 is not None and s2 is not None and s3 is not None and ssq is not None
    assert eng.evaluate(sym_app("op2", peano_term(4), peano_term(5))) == 20
    assert eng.evaluate(sym_app("op3", peano_term(2), peano_term(4))) == 16
    assert eng.evaluate(sym_app("seq_sq", peano_term(5))) == 25

    # 2. Autonomous algebraic law discovery & formal inductive proving
    th1 = eng.discover_conjectures_and_theorems(
        ops=["op1"], max_vars=3, max_expr_size=7, max_proofs=14
    )
    th2 = eng.discover_conjectures_and_theorems(
        ops=["op1", "op2"], max_vars=3, max_expr_size=7, max_proofs=20
    )
    th_sq = eng.discover_conjectures_and_theorems(
        ops=["op1", "op2", "seq_sq"], max_vars=2, max_expr_size=6, max_proofs=10
    )

    proved_strs = {
        f"{format_term(t.lhs)} = {format_term(t.rhs)}"
        for t in (*th1, *th2, *th_sq)
        if t.status == "proved"
    }
    assert "op1(?x, 0) = ?x" in proved_strs
    assert "op1(?x, ?y) = op1(?y, ?x)" in proved_strs
    assert "op2(?x, 0) = 0" in proved_strs
    assert "op2(?x, 1) = ?x" in proved_strs
    assert "op2(?x, ?y) = op2(?y, ?x)" in proved_strs
    # Distributivity of op2 over op1
    assert any(
        "op2(?x, op1(?y, ?z))" in s and "op1(op2(?x, ?y), op2(?x, ?z))" in s for s in proved_strs
    )
    # Cross-operator theorem: sum_of_first_n_odds(n) = n * n proved for all N
    assert "op2(?x, ?x) = seq_sq(?x)" in proved_strs or "seq_sq(?x) = op2(?x, ?x)" in proved_strs

    # 3. Falsification check: op3 (exponentiation) is NOT commutative
    x, y = sym_var("?x"), sym_var("?y")
    non_comm = eng.verify_and_commit_conjecture(sym_app("op3", x, y), sym_app("op3", y, x))
    assert non_comm.status == "falsified"
    assert non_comm.counterexample is not None

    # 4. Discovers prime numbers as irreducibles under op2 + falsifies "all irreducibles non-even"
    irr = eng.discover_irreducible_class("op2", "op1", limit=18)
    assert irr.elements == (2, 3, 5, 7, 11, 13, 17)
    by_claim = {c["claim"]: c for c in irr.conjectures}
    assert by_claim["all_irreducibles_non_even"]["status"] == "falsified"
    assert by_claim["all_irreducibles_non_even"]["counterexample"] == 2
    assert by_claim["even_gt2_sum_of_two_irreducibles"]["status"] == "empirical"


@pytest.mark.asyncio
async def test_unified_reasoning_runtime_commits_and_executes_homoiconic_math_skills() -> None:
    """MathematicalDiscoveryOperator commits SkillNodes/BeliefNodes via TransactionManager."""
    registry = create_default_operator_registry()
    assert registry.get("mathematical_discovery") is not None

    runtime = UnifiedReasoningRuntime(registry)
    graph = CognitiveGraph()
    ws = HCIRWorkspaceState(graph=graph, tenant_id="tenant_math_rt")
    services = KernelServices.create_default(
        ws,
        verification_pipeline=create_default_pipeline(
            default_scope=Scope(tenant_id="tenant_math_rt")
        ),
    )

    demos = [
        {
            "op_name": "op1",
            "arity": 2,
            "examples": [((0, 0), 0), ((0, 2), 2), ((1, 2), 3), ((2, 3), 5)],
        },
        {
            "op_name": "op2",
            "arity": 2,
            "examples": [((0, 2), 0), ((1, 2), 2), ((2, 3), 6), ((3, 4), 12)],
        },
    ]
    problem = ReasoningProblem(
        problem_id="prob_math_bootstrap",
        problem_type=ProblemType.GENERALIZATION,
        description="Bootstrap arithmetic operators and discover equational laws",
        parameters=(
            ("math_examples", tuple(demos)),
            ("discover_theories", True),
            ("max_proofs", 8),
        ),
    )
    trace = runtime.reason(
        graph=graph,
        problem=problem,
        budget=ReasoningBudget(),
        scope=Scope(tenant_id="tenant_math_rt"),
    )
    assert trace.proposed_transaction is not None
    assert trace.final_result is not None
    assert trace.final_result.conclusions.get("synthesized_operators") == ["op1", "op2"]
    assert len(trace.final_result.conclusions.get("proved_theorems", [])) >= 2

    commit_res = services.transaction_manager.commit(trace.proposed_transaction)
    assert commit_res.is_committed is True
    skill_nodes = [
        n
        for n in ws.graph.nodes_by_type(HCIRNodeType.SKILL)
        if isinstance(n, SkillNode) and n.skill_name == "math.op2"
    ]
    assert len(skill_nodes) == 1
    sk = skill_nodes[0]
    assert sk.bytecode_stream is not None

    # Execute persisted homoiconic SkillNode through HCIRInterpreter
    interp = HCIRInterpreter(ws, services)
    stream_obj = InstructionStream.model_validate(sk.bytecode_stream)
    exec_res = await interp.execute(
        stream_obj,
        initial_bindings={
            "?arg0": term_to_dict(peano_term(3)),
            "?arg1": term_to_dict(peano_term(5)),
        },
    )
    assert exec_res.success is True
    assert exec_res.events[0]["registers"]["$r2"]["decoded_int"] == 15
