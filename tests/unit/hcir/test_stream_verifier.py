"""Unit tests for the static InstructionStream verifier (B6)."""

from __future__ import annotations

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.stream_verifier import verify_stream


def _ins(op: Opcode, cost: int = 0, /, **params) -> Instruction:
    return Instruction(opcode=op, params=params, cost_estimate=cost)


def _errors(stream: InstructionStream) -> list[str]:
    return [i.message for i in verify_stream(stream) if i.severity == "error"]


def test_return_unbound_register_is_error() -> None:
    stream = InstructionStream(
        instructions=[
            _ins(Opcode.QUERY, 1, node_type="concept", bind="$r0"),
            _ins(Opcode.RETURN, 0, **{"yield": ["$r1"]}),
        ]
    )
    errs = _errors(stream)
    assert any("$r1" in e and "RETURN" in e for e in errs)


def test_return_bound_register_ok() -> None:
    stream = InstructionStream(
        instructions=[
            _ins(Opcode.QUERY, 1, node_type="concept", bind="$r0"),
            _ins(Opcode.RETURN, 0, **{"yield": ["$r0"]}),
        ]
    )
    assert _errors(stream) == []


def test_return_bind_all_counts_as_bound() -> None:
    stream = InstructionStream(
        instructions=[
            _ins(Opcode.UNIFY, 1, pattern={"id": "?x"}, bind_all="$r3"),
            _ins(Opcode.RETURN, 0, **{"yield": ["$r3"]}),
        ]
    )
    assert _errors(stream) == []


def test_branch_missing_label_is_error() -> None:
    stream = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.BRANCH, params={"target_label": "nope"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": []}, label="end"),
        ]
    )
    assert any("target_label" in e for e in _errors(stream))


def test_branch_label_ok_and_pc_out_of_range() -> None:
    ok = InstructionStream(
        instructions=[
            Instruction(opcode=Opcode.BRANCH, params={"target_label": "end"}),
            Instruction(opcode=Opcode.RETURN, params={"yield": []}, label="end"),
        ]
    )
    assert _errors(ok) == []
    bad = InstructionStream(
        instructions=[Instruction(opcode=Opcode.BRANCH, params={"target_pc": 99})]
    )
    assert any("target_pc" in e for e in _errors(bad))
    no_target = InstructionStream(instructions=[Instruction(opcode=Opcode.BRANCH, params={})])
    assert any("BRANCH" in e for e in _errors(no_target))


def test_execute_disallowed_capability_is_error() -> None:
    for cap in ("fs.read", "web.fetch", "shell.exec", "causal_analysis", ""):
        stream = InstructionStream(
            instructions=[Instruction(opcode=Opcode.EXECUTE, params={"capability": cap})]
        )
        assert _errors(stream), cap
    good = InstructionStream(
        instructions=[Instruction(opcode=Opcode.EXECUTE, params={"capability": "motor.move"})]
    )
    assert _errors(good) == []


def test_mutating_ops_cannot_carry_author_or_scope_tenant() -> None:
    for op in (Opcode.ASSERT, Opcode.RETRACT, Opcode.MERGE):
        stream = InstructionStream(
            instructions=[Instruction(opcode=op, params={"author": "mallory"})]
        )
        assert any("author" in e for e in _errors(stream)), op
    q = InstructionStream(
        instructions=[Instruction(opcode=Opcode.QUERY, params={"scope_tenant": "t1"})]
    )
    assert any("scope_tenant" in e for e in _errors(q))


def test_wait_requires_resolvable_target() -> None:
    bad = InstructionStream(
        instructions=[Instruction(opcode=Opcode.WAIT, params={"condition": "evidence_resolved:x"})]
    )
    assert _errors(bad)
    good_pattern = InstructionStream(
        instructions=[Instruction(opcode=Opcode.WAIT, params={"pattern": {"id": "n1"}})]
    )
    assert _errors(good_pattern) == []
    good_event = InstructionStream(
        instructions=[Instruction(opcode=Opcode.WAIT, params={"event_type": "e"})]
    )
    assert _errors(good_event) == []
    good_type = InstructionStream(
        instructions=[Instruction(opcode=Opcode.WAIT, params={"condition": "concept"})]
    )
    assert _errors(good_type) == []


def test_schema_verifier_rejects_bad_bytecode_stream() -> None:
    from hbllm.hcir.nodes import ConceptNode, SkillNode
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.workspace import HCIRWorkspaceState

    ws = HCIRWorkspaceState()
    bad_stream = InstructionStream(
        author="test",
        instructions=[
            _ins(Opcode.QUERY, 1, node_type="concept", bind="$r0"),
            _ins(Opcode.RETURN, 0, **{"yield": ["$r1"]}),
        ],
    )
    skill = SkillNode(
        id="sk_bad",
        skill_name="bad",
        bytecode_stream=bad_stream.model_dump(),
    )
    res = ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE, node_id=skill.id, node_data=skill.model_dump()
            )
        ],
        author="test",
    )
    assert not res.is_committed

    good_stream = InstructionStream(
        author="test",
        instructions=[
            _ins(Opcode.QUERY, 1, node_type="concept", bind="$r0"),
            _ins(Opcode.RETURN, 0, **{"yield": ["$r0"]}),
        ],
    )
    skill_ok = SkillNode(
        id="sk_ok",
        skill_name="ok",
        bytecode_stream=good_stream.model_dump(),
    )
    res2 = ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE, node_id=skill_ok.id, node_data=skill_ok.model_dump()
            )
        ],
        author="test",
    )
    assert res2.is_committed
    plain = ConceptNode(id="c_plain", label="x")
    res3 = ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE, node_id=plain.id, node_data=plain.model_dump()
            )
        ],
        author="test",
    )
    assert res3.is_committed


def test_call_resolution_index_invalidates_on_commit() -> None:
    """B7: the executable-node index is keyed by (id(ws), version) and refreshes on commit."""
    from hbllm.hcir.interpreter import HCIRInterpreter
    from hbllm.hcir.kernel.capability_resolver import CapabilityResolver
    from hbllm.hcir.kernel.scheduler import KernelInstructionScheduler
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.kernel.transaction_manager import TransactionManager
    from hbllm.hcir.nodes import SkillNode
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation
    from hbllm.hcir.workspace import HCIRWorkspaceState

    ws = HCIRWorkspaceState()
    services = KernelServices(
        workspace=ws,
        transaction_manager=TransactionManager(ws),
        capability_resolver=CapabilityResolver(),
        scheduler=KernelInstructionScheduler(),
    )
    interp = HCIRInterpreter(ws, services)

    ret = InstructionStream(
        author="t",
        instructions=[Instruction(opcode=Opcode.RETURN, params={"yield": []})],
    )
    skill_a = SkillNode(id="sk_a", skill_name="a", bytecode_stream=ret.model_dump())
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE, node_id=skill_a.id, node_data=skill_a.model_dump()
            )
        ],
        author="t",
    )
    first = interp._executable_nodes(ws)
    assert [n.id for n in first] == ["sk_a"]
    assert interp._executable_nodes(ws) is first  # cached

    skill_b = SkillNode(id="sk_b", skill_name="b", bytecode_stream=ret.model_dump())
    ws.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.ADD_NODE, node_id=skill_b.id, node_data=skill_b.model_dump()
            )
        ],
        author="t",
    )
    second = interp._executable_nodes(ws)
    assert second is not first  # invalidated by new version
    assert {n.id for n in second} == {"sk_a", "sk_b"}
