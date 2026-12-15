"""Regression tests for Wave 2A (P1) kernel, S-expression, validation, math, and Large-IO fixes."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import HCIREdge, HCIREdgeType, HCIRNodeType
from hbllm.hcir.interpreter import HCIRInterpreter
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.nodes import ConceptNode, GoalNode, VisualConceptNode
from hbllm.hcir.query import GraphQuery
from hbllm.hcir.reasoning.operators.theory_discovery import (
    RewriteRule,
    compile_operator_skill_stream,
    peano_term,
    sym_app,
    sym_var,
)
from hbllm.hcir.sexpr import HCIRParseError, format_hcir, parse_hcir
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex, PythonHybridSpanIndex
from hbllm.hcir.stores.sqlite_event_store import EventType, GraphEvent, SQLiteEventStore
from hbllm.hcir.types import Scope, SecurityLevel
from hbllm.hcir.validation import GraphValidator
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.training.out_of_core_training import OutOfCoreTrainingCorpus


def test_workspace_fork_rebinds_query_engine() -> None:
    """Queries on a forked workspace must reflect fork-local mutations, not parent state."""
    ws = HCIRWorkspaceState()
    mgr = KernelServices.create_default(ws).transaction_manager
    ws.attach_transaction_manager(mgr)

    forked = ws.fork("sim_query_isolation")
    forked.add_node(GoalNode(id="g_fork_only", description="only inside fork"))

    parent_res = ws.query(GraphQuery(node_type=HCIRNodeType.GOAL))
    fork_res = forked.query(GraphQuery(node_type=HCIRNodeType.GOAL))

    assert [n.id for n in parent_res.nodes] == []
    assert [n.id for n in fork_res.nodes] == ["g_fork_only"]


def test_sqlite_event_store_compact_rolls_back_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """compact() must roll back DELETE + INSERT atomically if executemany raises."""
    store = SQLiteEventStore(":memory:")
    try:
        for i in range(1, 5):
            store.append(
                GraphEvent(
                    event_type=EventType.NODE_ADDED,
                    sequence=i,
                    timestamp=1000.0 + i,
                    author="test",
                    data={"node_id": f"n{i}"},
                )
            )
        before_count = len(store.get_events())
        assert before_count == 4

        class _BoomConn:
            def __init__(self, inner: object) -> None:
                self._inner = inner

            def execute(self, *args: object, **kwargs: object) -> object:
                return self._inner.execute(*args, **kwargs)  # type: ignore[attr-defined]

            def executemany(self, *args: object, **kwargs: object) -> object:
                raise RuntimeError("injected executemany failure")

            def commit(self) -> None:
                self._inner.commit()  # type: ignore[attr-defined]

            def rollback(self) -> None:
                self._inner.rollback()  # type: ignore[attr-defined]

        real_conn = store._conn
        monkeypatch.setattr(store, "_conn", _BoomConn(real_conn))
        with pytest.raises(RuntimeError, match="injected executemany failure"):
            store.compact(keep_after_sequence=3)
        monkeypatch.setattr(store, "_conn", real_conn)

        assert len(store.get_events()) == before_count
    finally:
        store.close()


def test_hcir_edge_is_frozen() -> None:
    """HCIREdge enforces immutability via ConfigDict(frozen=True)."""
    edge = HCIREdge(
        id="e_frozen",
        edge_type=HCIREdgeType.DEPENDS_ON,
        sources=["a"],
        targets=["b"],
        weight=1.0,
    )
    with pytest.raises(ValidationError):
        edge.weight = 0.5  # type: ignore[misc]


def test_sexpr_depth_escapes_surrogates_and_visual_concept_roundtrip() -> None:
    """sexpr handles \\b/\\f/surrogates, rejects lone surrogates & deep nesting, preserves VisualConceptNode."""
    deep = "(" * 300 + "a" + ")" * 300
    with pytest.raises(HCIRParseError, match="nesting depth"):
        parse_hcir(deep)

    with pytest.raises(HCIRParseError, match="surrogate"):
        parse_hcir('(concept "c1" :label "\\uD800")')
    with pytest.raises(HCIRParseError, match="surrogate"):
        parse_hcir('(concept "c1" :label "\\uDC00")')

    parsed_esc = parse_hcir('(concept "c_esc" :label "a\\bb\\fc\\uD83D\\uDE00")')
    assert isinstance(parsed_esc, ConceptNode)
    assert parsed_esc.label == "a\bb\fc\U0001f600"

    vis = VisualConceptNode(
        id="vc_1",
        label="stop_sign",
        domain="vision",
        prototype_ref="proto_1",
        exemplar_refs=["ex_1"],
    )
    encoded = format_hcir(vis)
    decoded = parse_hcir(encoded)
    assert isinstance(decoded, VisualConceptNode)
    assert decoded.prototype_ref == "proto_1"
    assert decoded.exemplar_refs == ["ex_1"]


def test_graph_validator_detects_dependency_cycle_with_sibling_edges() -> None:
    """Iterative 3-color DFS detects cycles even when earlier sibling branches exist."""
    ws = HCIRWorkspaceState()
    for nid in ("A", "B", "C"):
        ws.graph.add_node(GoalNode(id=nid, description=nid))
    # Sibling non-cycle edge A -> B before cycle edge A -> C -> A
    ws.graph.add_edge(
        HCIREdge(id="e1", edge_type=HCIREdgeType.DEPENDS_ON, sources=["A"], targets=["B"])
    )
    ws.graph.add_edge(
        HCIREdge(id="e2", edge_type=HCIREdgeType.DEPENDS_ON, sources=["A"], targets=["C"])
    )
    ws.graph.add_edge(
        HCIREdge(id="e3", edge_type=HCIREdgeType.DEPENDS_ON, sources=["C"], targets=["A"])
    )

    report = GraphValidator().validate(ws.graph)
    assert any(issue.code == "DEPENDENCY_CYCLE" for issue in report.issues)


def test_hybrid_span_index_attach_encoder_and_tombstone_memory_release() -> None:
    """HybridSpanIndex supports attach_dense_encoder and Python remove_span releases text payloads."""

    class _DummyEncoder:
        def encode_span(self, text: str) -> list[float]:
            return [1.0, float(len(text))]

        def encode_query(self, query_text: str) -> list[float]:
            return [1.0, float(len(query_text))]

    idx = HybridSpanIndex(use_native=False)
    idx.attach_dense_encoder(_DummyEncoder())
    idx.upsert_span(
        tenant_id="t1",
        span_id="s1",
        doc_id="d1",
        ordinal=0,
        text="secret payload data to release",
        symbols=["secret_sym"],
    )
    assert isinstance(idx._backend, PythonHybridSpanIndex)
    hits = idx.query(tenant_id="t1", query_text="secret")
    assert len(hits) == 1
    assert hits[0].signals["dense"] > 0.0

    assert idx.remove_span("t1", "s1") is True
    slot_rec = idx._backend._tenants["t1"].spans[0]
    assert slot_rec.text_raw == ""
    assert slot_rec.dense_vec == ()
    assert slot_rec.tf == {}


def test_compile_operator_skill_stream_emits_symterm_vars() -> None:
    """compile_operator_skill_stream encodes args as SymTerm variable dicts for math.term_eval."""
    rule = RewriteRule(
        rule_id="zero_left",
        lhs=sym_app("op_add", peano_term(0), sym_var("?y")),
        rhs=sym_var("?y"),
    )
    stream = compile_operator_skill_stream("op_add", 2, [rule])
    exec_ins = next(i for i in stream.instructions if i.opcode == Opcode.EXECUTE)
    term_args = exec_ins.params["params"]["term"]["args"]
    assert term_args == [{"var": "?arg0"}, {"var": "?arg1"}]


def test_out_of_core_corpus_read_span_pairs_preserves_alignment() -> None:
    """read_span_pairs returns strictly aligned (refs, texts) when some span IDs are absent."""
    corpus = OutOfCoreTrainingCorpus(db_path=None, tenant_id="train_test")
    corpus.ingest_document(doc_id="d1", content="First training span content.")
    first_ref = corpus.span_refs[0]
    missing_ref = ("d_missing", "span_nonexistent")

    refs, texts = corpus.read_span_pairs([missing_ref, first_ref])
    assert refs == [first_ref]
    assert len(texts) == 1
    assert "First training span content." in texts[0]


@pytest.mark.asyncio
async def test_interpreter_atomic_rolls_back_on_rejected_assert() -> None:
    """atomic=True rolls back earlier ASSERT commits if a subsequent ASSERT is rejected by pipeline."""
    ws = HCIRWorkspaceState(tenant_id="tenant_a")
    pipeline = create_default_pipeline(default_scope=Scope(tenant_id="tenant_a"))
    services = KernelServices.create_default(ws, verification_pipeline=pipeline)
    interp = HCIRInterpreter(ws, services)

    good_node = GoalNode(
        id="g_atomic_ok",
        description="valid node",
        scope=Scope(tenant_id="tenant_a"),
    )
    bad_sys_node = ConceptNode(
        id="c_atomic_forbidden_sys",
        label="forbidden system node",
        scope=Scope(tenant_id="system", security_level=SecurityLevel.SYSTEM),
    )

    res = await interp.execute(
        InstructionStream(
            instructions=[
                Instruction(opcode=Opcode.ASSERT, params={"node_data": good_node.model_dump()}),
                Instruction(opcode=Opcode.ASSERT, params={"node_data": bad_sys_node.model_dump()}),
            ]
        ),
        atomic=True,
    )
    assert res.success is False
    assert ws.get_node("g_atomic_ok") is None
    assert ws.get_node("c_atomic_forbidden_sys") is None


def test_native_graph_adapter_removal_and_hash_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """NativeGraphAdapter removal and canonical_hash match pure-Python fallback."""
    from hbllm.hcir import native_adapter as na_mod
    from hbllm.hcir.native_adapter import NativeGraphAdapter

    native = NativeGraphAdapter()
    assert native.is_native is True
    monkeypatch.setattr(na_mod, "_PyNativeGraph", None)
    py_fb = NativeGraphAdapter()
    assert py_fb.is_native is False

    for g in (native, py_fb):
        g.add_node("n1", HCIRNodeType.CONCEPT, properties={"k": "v"})
        g.add_node("n2", HCIRNodeType.CONCEPT)
        g.add_node("n3", HCIRNodeType.CONCEPT)
        g.add_edge("e1", HCIREdgeType.CAUSES, ["n1"], ["n2"], weight=1.0)
        g.add_edge("e2", HCIREdgeType.CAUSES, ["n2"], ["n3"], weight=1.0)

    assert native.canonical_hash() == py_fb.canonical_hash()
    native.remove_node("n2")
    py_fb.remove_node("n2")
    assert native.node_count == py_fb.node_count == 2
    assert native.edge_count == py_fb.edge_count == 0
    assert (
        native.nodes_of_type(HCIRNodeType.CONCEPT)
        and len(native.nodes_of_type(HCIRNodeType.CONCEPT)) == 2
    )
    assert native.canonical_hash() == py_fb.canonical_hash()


def test_tenant_filtered_workspace_hydration() -> None:
    """UniversalSymbolicPlanner and HCIRSymbolicWorldTheory skip foreign-tenant nodes during hydration."""
    from hbllm.hcir.graph import LearnedRuleNode, NodeLifecycle, SkillNode
    from hbllm.hcir.planning.universal import UniversalSymbolicPlanner
    from hbllm.hcir.world.causal.theory import HCIRSymbolicWorldTheory

    ws = HCIRWorkspaceState(tenant_id="tenant_a")
    ws.graph.add_node(
        SkillNode(
            id="skill_a",
            skill_name="a",
            lifecycle=NodeLifecycle.ACTIVE,
            scope=Scope(tenant_id="tenant_a"),
        )
    )
    ws.graph.add_node(
        SkillNode(
            id="skill_b",
            skill_name="b",
            lifecycle=NodeLifecycle.ACTIVE,
            scope=Scope(tenant_id="tenant_b"),
        )
    )
    ws.graph.add_node(ConceptNode(id="c_a", label="ca", scope=Scope(tenant_id="tenant_a")))
    ws.graph.add_node(ConceptNode(id="c_b", label="cb", scope=Scope(tenant_id="tenant_b")))
    ws.graph.add_node(
        LearnedRuleNode(
            id="r_b",
            condition="x",
            prediction="y",
            scope=Scope(tenant_id="tenant_b"),
        )
    )

    planner = UniversalSymbolicPlanner()
    planner.hydrate_from_workspace(ws)
    assert "skill_a" in planner.consolidated_skills
    assert "skill_b" not in planner.consolidated_skills

    theory = HCIRSymbolicWorldTheory()
    theory.hydrate_from_workspace(ws)
    assert "c_a" in theory.learned_concepts
    assert "c_b" not in theory.learned_concepts
    assert "r_b" not in theory.learned_rules
