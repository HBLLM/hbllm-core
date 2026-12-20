"""Targeted regression tests for NCIO Batch B (topological DAG, NaN safety, confidence, tenancy)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.grounding.epistemics.calibration import EvidenceCalibrator
from hbllm.hcir.nodes import ActionNode, ConceptNode
from hbllm.hcir.planning.hierarchical import _derive_plan_confidence
from hbllm.hcir.reasoning.operators.active_inference import ActiveInferenceOperator
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    CognitiveResult,
    FrozenGraphView,
    OperatorSelectionScore,
    ProblemType,
    ReasoningBudget,
    ReasoningOperator,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
)
from hbllm.hcir.reasoning.operators.registry import OperatorRegistry
from hbllm.hcir.reasoning.unified_runtime import UnifiedReasoningRuntime
from hbllm.hcir.stores.sqlite_event_store import SQLiteEventStore
from hbllm.hcir.types import Scope, SecurityLevel


class _StubOp(ReasoningOperator):
    def __init__(self, op_id: str, prereqs: tuple[str, ...] = ()) -> None:
        self._id = op_id
        self._prereqs = prereqs

    @property
    def operator_id(self) -> str:
        return self._id

    @property
    def operator_name(self) -> str:
        return self._id

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return self._prereqs

    def can_handle(self, problem: ReasoningProblem, context: CognitiveContext) -> float:
        return 1.0

    def estimated_cost(self, problem: ReasoningProblem, context: CognitiveContext) -> ResourceCost:
        return ResourceCost(wall_clock_ms=1.0)

    def execute(self, problem: ReasoningProblem, context: CognitiveContext) -> CognitiveResult:
        return CognitiveResult(status=ResultStatus.SUCCESS, answer=self._id)


def test_runtime_orders_prerequisites_topologically_and_handles_cycles() -> None:
    reg = OperatorRegistry()
    reg.register(_StubOp("op_base"))
    reg.register(_StubOp("op_dep", prereqs=("op_base",)))
    rt = UnifiedReasoningRuntime(registry=reg)

    selection = [
        OperatorSelectionScore(
            operator_id="op_dep",
            applicability=1.0,
            reliability=1.0,
            expected_info_gain=1.0,
            expected_utility=1.0,
            budget_fit=1.0,
            prerequisite_satisfaction=1.0,
        ),
        OperatorSelectionScore(
            operator_id="op_base",
            applicability=0.5,
            reliability=1.0,
            expected_info_gain=0.5,
            expected_utility=0.5,
            budget_fit=1.0,
            prerequisite_satisfaction=1.0,
        ),
    ]
    for s in selection:
        s.compute_composite()

    ordered = rt._order_by_prerequisites(selection)
    assert [s.operator_id for s in ordered] == ["op_base", "op_dep"]

    # Cyclic prerequisites must terminate without dropping operators.
    reg_cyc = OperatorRegistry()
    reg_cyc.register(_StubOp("a", prereqs=("b",)))
    reg_cyc.register(_StubOp("b", prereqs=("a",)))
    rt_cyc = UnifiedReasoningRuntime(registry=reg_cyc)
    cyc_sel = [
        OperatorSelectionScore(operator_id="a", applicability=1.0, reliability=1.0),
        OperatorSelectionScore(operator_id="b", applicability=1.0, reliability=1.0),
    ]
    assert {s.operator_id for s in rt_cyc._order_by_prerequisites(cyc_sel)} == {"a", "b"}


def test_evidence_calibrator_rejects_nan_and_inf() -> None:
    cal = EvidenceCalibrator()
    assert cal.calibrate(float("nan")) == 0.5
    assert cal.calibrate(float("inf")) == 0.5
    assert cal.calibrate(float("-inf")) == 0.5
    assert 0.001 <= cal.calibrate(0.5) <= 0.999


def test_hierarchical_plan_confidence_is_geometry_sensitive_and_bounded() -> None:
    clear = _derive_plan_confidence(base=0.80, waypoints=((0.0, 0.0), (1.0, 0.0)), clearance=0.5)
    cluttered = _derive_plan_confidence(
        base=0.80, waypoints=((0.0, 0.0), (1.0, 0.0)), obstacle_count=50, peer_count=3
    )
    assert 0.05 <= cluttered < clear <= 0.98
    assert math.isfinite(_derive_plan_confidence(base=float("nan"), clearance=float("nan")))


def test_active_inference_operator_sanitizes_nan_properties() -> None:
    graph = CognitiveGraph()
    node = ActionNode(
        id="act_nan",
        intent="probe",
        estimated_cost=0,
        scope=Scope(tenant_id="t1"),
        properties={
            "risk": float("nan"),
            "expected_info_gain": float("nan"),
            "expected_reward": float("inf"),
            "epistemic_confidence": float("nan"),
        },
    )
    graph.add_node(node)
    view = FrozenGraphView.from_graph(graph, scope=Scope(tenant_id="t1"))
    prob = ReasoningProblem(problem_id="p1", problem_type=ProblemType.CUSTOM, description="eval")
    ctx = CognitiveContext(
        graph_view=view,
        problem=prob,
        budget=ReasoningBudget(compute_ms=100, max_operators=4),
        scope=Scope(tenant_id="t1"),
    )
    with pytest.raises(ValueError, match="finite"):
        ActiveInferenceOperator().execute(prob, ctx)


def test_sqlite_event_store_compact_blocks_mixed_tenant_prefix(tmp_path: Path) -> None:
    from hbllm.hcir.stores import EventType, GraphEvent

    db_path = tmp_path / "events.db"
    sa = SQLiteEventStore(db_path, tenant_id="tenant_a")
    try:
        sa.append(
            GraphEvent(
                sequence=1,
                event_type=EventType.NODE_ADDED,
                timestamp=1.0,
                author="a",
                data={"node_id": "n1", "tenant_id": "tenant_a"},
            )
        )
    finally:
        sa.close()

    sb = SQLiteEventStore(db_path, tenant_id="tenant_b")
    try:
        sb.append(
            GraphEvent(
                sequence=2,
                event_type=EventType.NODE_ADDED,
                timestamp=2.0,
                author="b",
                data={"node_id": "n2", "tenant_id": "tenant_b"},
            )
        )
        sb.append(
            GraphEvent(
                sequence=3,
                event_type=EventType.NODE_ADDED,
                timestamp=3.0,
                author="b",
                data={"node_id": "n3", "tenant_id": "tenant_b"},
            )
        )
    finally:
        sb.close()

    store = SQLiteEventStore(db_path, tenant_id=None)
    try:
        with pytest.raises(ValueError, match="mixed-tenant"):
            store.compact(keep_after_sequence=2)
    finally:
        store.close()


def test_language_runtime_dynamic_vocab_filters_cross_tenant_nodes() -> None:
    from hbllm.hcir.language.runtime import MultilingualLanguageRuntime

    graph = CognitiveGraph()
    graph.add_node(
        ConceptNode(
            id="c_t1",
            label="alpha_secret",
            scope=Scope(tenant_id="tenant_1"),
        )
    )
    graph.add_node(
        ConceptNode(
            id="c_t2",
            label="beta_secret",
            scope=Scope(tenant_id="tenant_2"),
        )
    )
    graph.add_node(
        ConceptNode(
            id="c_sys",
            label="shared_sys",
            scope=Scope(tenant_id="system", security_level=SecurityLevel.SYSTEM),
        )
    )
    captured: dict[str, Any] = {}

    class _FakeParser:
        profile = type("P", (), {"iso_code": "en", "profile_version": "1.0.0"})()

        def set_dynamic_vocabulary(self, vocab: list[str]) -> None:
            captured["vocab"] = list(vocab)

        def set_command_verbs(self, verbs: set[str]) -> None:
            captured["verbs"] = set(verbs)

    ws = type("WS", (), {"tenant_id": "tenant_1", "_tiered_workspace": None})()
    rt = MultilingualLanguageRuntime(graph=graph, workspace=ws)
    rt._sync_dynamic_vocabulary(_FakeParser())  # type: ignore[arg-type]
    assert "alpha_secret" in captured["vocab"]
    assert "shared_sys" in captured["vocab"]
    assert "beta_secret" not in captured["vocab"]


def test_operator_registry_learns_hierarchical_voi() -> None:
    reg = OperatorRegistry()
    reg.register(_StubOp("op_high"))
    reg.register(_StubOp("op_low"))
    g = CognitiveGraph()
    view = FrozenGraphView.from_graph(g, scope=Scope(tenant_id="t1"))
    prob = ReasoningProblem(problem_id="p_voi", problem_type=ProblemType.EXPLANATION)
    ctx = CognitiveContext(
        graph_view=view,
        problem=prob,
        budget=ReasoningBudget(compute_ms=100, max_operators=4),
        scope=Scope(tenant_id="t1"),
    )

    prior_high = reg.get_expected_info_gain("op_high", ProblemType.EXPLANATION, prior=0.5)
    prior_low = reg.get_expected_info_gain("op_low", ProblemType.EXPLANATION, prior=0.5)
    assert prior_high == prior_low == pytest.approx(0.5)

    for _ in range(10):
        reg.record_outcome(
            "op_high",
            True,
            problem_type=ProblemType.EXPLANATION,
            info_gain=0.95,
        )
        reg.record_outcome(
            "op_low",
            True,
            problem_type=ProblemType.EXPLANATION,
            info_gain=0.05,
        )

    assert reg.get_expected_info_gain("op_high", ProblemType.EXPLANATION, prior=0.5) > 0.75
    assert reg.get_expected_info_gain("op_low", ProblemType.EXPLANATION, prior=0.5) < 0.25
    # Reliability must still remain at neutral 0.5 without verified_correct=True!
    assert reg.get_reliability("op_high") == pytest.approx(0.5)
    assert reg.get_reliability("op_low") == pytest.approx(0.5)

    # Selection ranking must now strictly prefer op_high on EXPLANATION problems.
    ranked = reg.select(prob, ctx)
    assert [s.operator_id for s in ranked] == ["op_high", "op_low"]
    assert ranked[0].expected_info_gain > ranked[1].expected_info_gain

    # Non-finite info_gain must be rejected loudly.
    with pytest.raises(ValueError, match="finite"):
        reg.record_information_gain("op_high", ProblemType.EXPLANATION, float("nan"))


def test_runtime_records_observed_info_gain_on_execute() -> None:
    class _RichOp(_StubOp):
        def execute(self, problem: ReasoningProblem, context: CognitiveContext) -> CognitiveResult:
            return CognitiveResult(
                status=ResultStatus.SUCCESS,
                confidence=0.9,
                conclusions={"answer": "ok"},
            )

    class _EmptyOp(_StubOp):
        def execute(self, problem: ReasoningProblem, context: CognitiveContext) -> CognitiveResult:
            return CognitiveResult(status=ResultStatus.NO_RESULT, confidence=0.9)

    reg = OperatorRegistry()
    reg.register(_RichOp("rich"))
    reg.register(_EmptyOp("empty"))
    rt = UnifiedReasoningRuntime(registry=reg)
    g = CognitiveGraph()
    prob = ReasoningProblem(problem_id="p_rt", problem_type=ProblemType.DIAGNOSIS)
    rt.reason(g, prob, budget=ReasoningBudget(compute_ms=500, max_operators=4))

    assert reg.get_expected_info_gain(
        "rich", ProblemType.DIAGNOSIS, prior=0.5
    ) > reg.get_expected_info_gain("empty", ProblemType.DIAGNOSIS, prior=0.5)
