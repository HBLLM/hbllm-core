"""Regression & integrity tests for NCIO-2 (belief, causal discovery, SNN, planner isolation, TM).

Covers:
- NCIO-008: WorldBeliefNode calibrated absent_likelihood=0.0 default & WorldBeliefGraph
  commutative, calibrated evidence accumulation (no {val: 1.0} single-obs inflation).
- NCIO-009: Causal discovery skips missing/None did_move and deduplicates repeated target_id probes.
- NCIO-010: Eligibility coincidence marks CausalEffectRule status='hypothesis'; SNNReasoningNetwork.evaluate
  defaults to learn=False (no read-side STDP mutation).
- NCIO-024: CounterfactualPlanner executes simulations on branches with commit=False on WorldKernel.
- NCIO-026: TransactionManager._drain_events drains under lock & strict-mode rollback succeeds.
- NCIO-032: TransitionKB.to_transaction_operations returns isolated deep copies; context_fusion scopes tenant.
- NCIO-036: SpikingAssociativeIndex Python/Rust WTA parity clamps at 0.0 when threshold <= 0.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest

from hbllm.hcir.graph import ActionModality, ActionNode, FactNode, GoalNode
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.kernel.verification import create_default_pipeline
from hbllm.hcir.reasoning.context_fusion import ContextFusionEngine
from hbllm.hcir.snn.associative_index import _python_sparse_wta_topk
from hbllm.hcir.snn.eligibility import SpikingEligibilityTracker
from hbllm.hcir.snn.lif import LIFConfig, LIFNeuron
from hbllm.hcir.snn.reasoning.reasoning_network import ReasoningNetwork
from hbllm.hcir.transactions import HCIRTransaction, TransactionOp, TransactionOperation
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.causal.discovery import BaseCausalDiscoveryEngine
from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome
from hbllm.hcir.world.causal_discovery import CausalHypothesis
from hbllm.hcir.world.world_belief import WorldBeliefGraph, WorldBeliefNode
from hbllm.hcir.world.world_state_interpreter import InterpretedBeliefHypothesis


def test_ncio_008_calibrated_order_independent_belief_and_absent_likelihood() -> None:
    # Single low-confidence observation must NOT inflate distribution[val] to 1.0
    g1 = WorldBeliefGraph()
    h_a = InterpretedBeliefHypothesis(
        subject="door", predicate="state", value="open", confidence=0.2, evidence_source="s1"
    )
    g1.ingest_hypotheses([h_a])
    b_single = g1.get_belief("b_door_state")
    assert b_single is not None
    assert b_single.distribution["open"] == pytest.approx(0.2)
    assert b_single.distribution["__unknown__"] == pytest.approx(0.8)
    assert b_single.confidence == pytest.approx(0.2)

    # Order independence: (closed 0.6, open 0.8) == (open 0.8, closed 0.6)
    h1 = InterpretedBeliefHypothesis(
        subject="door",
        predicate="state",
        value="closed",
        confidence=0.6,
        evidence_source="c1",
        observation_id="o1",
    )
    h2 = InterpretedBeliefHypothesis(
        subject="door",
        predicate="state",
        value="open",
        confidence=0.8,
        evidence_source="c1",
        observation_id="o2",
    )
    g_ab, g_ba = WorldBeliefGraph(), WorldBeliefGraph()
    g_ab.ingest_hypotheses([h1, h2])
    g_ba.ingest_hypotheses([h2, h1])
    b_ab, b_ba = g_ab.get_belief("b_door_state"), g_ba.get_belief("b_door_state")
    assert b_ab is not None and b_ba is not None
    assert b_ab.distribution == pytest.approx(b_ba.distribution)
    assert b_ab.value == b_ba.value == "open"
    assert b_ab.confidence == pytest.approx(0.4)

    # update_distribution defaults absent_likelihood=0.0 (omitted state zeroed out)
    wb = WorldBeliefNode(
        belief_id="b_test",
        subject="valve",
        distribution={"open": 0.5, "closed": 0.5},
    )
    post = wb.update_distribution({"closed": 0.8})
    assert post["open"] == pytest.approx(0.0)
    assert post["closed"] == pytest.approx(1.0)


def test_ncio_009_causal_discovery_missing_outcome_and_replay_dedup() -> None:
    eng = BaseCausalDiscoveryEngine()
    hyp = CausalHypothesis(
        hypothesis_id="h1",
        action="push",
        variable="mass",
        operator="<",
        value=5.0,
        consequence="move",
        confidence=0.5,
    )
    # Missing did_move must NOT falsify or alter confidence
    events_missing = eng.update_hypotheses_from_evidence(
        [hyp], {"target_id": "obj_1", "mass": 2.0}, step_index=1
    )
    assert events_missing == []
    assert hyp.falsified is False
    assert hyp.confidence == pytest.approx(0.5)

    # Repeated identical probe on obj_1 must NOT inflate confidence beyond 1 update
    eng.update_hypotheses_from_evidence(
        [hyp], {"target_id": "obj_1", "mass": 2.0, "did_move": True}, step_index=2
    )
    c_after_first = hyp.confidence
    eng.update_hypotheses_from_evidence(
        [hyp], {"target_id": "obj_1", "mass": 2.0, "did_move": True}, step_index=3
    )
    assert hyp.confidence == pytest.approx(c_after_first)
    assert hyp.confirmed is False


def test_ncio_010_eligibility_marks_hypothesis_and_snn_eval_is_pure() -> None:
    kb = TransitionKnowledgeBase()
    tracker = SpikingEligibilityTracker(tau_steps=3.0, prune_floor=0.05)
    for ep in range(2):
        tracker.record_action("press_btn", step=ep * 10 + 1)
        tracker.attribute_effect(
            "light_on",
            step=ep * 10 + 2,
            promote_coincidences=2,
            transition_kb=kb,
            episode_id=f"ep_{ep}",
            event_id=f"ev_{ep}",
        )
        tracker.reset(retain_coincidences=True)

    rules = kb.query_causal_rules("press_btn")
    assert rules
    assert rules[0].status == "hypothesis"
    assert rules[0].is_interventional is False

    # ReasoningNetwork.evaluate defaults to learn=False (read-side purity)
    net = ReasoningNetwork()
    before_updates = net.network.get_total_updates()
    _ = net.evaluate(
        {"chain_probability": 0.8, "chain_length": 0.5, "recency": 0.9, "diversity": 0.7}
    )
    assert net.network.get_total_updates() == before_updates


def test_ncio_026_strict_rollback_and_transition_kb_tx_isolation() -> None:
    ws = HCIRWorkspaceState(tenant_id="t1")
    tm = TransactionManager(ws, verification_stages=create_default_pipeline(), require_context=True)
    ws.attach_transaction_manager(tm)

    # First verify strict-mode requires context for normal commit
    n1 = FactNode(claim="base fact", scope=Scope(tenant_id="t1"))
    tx_rejected = tm.commit(
        HCIRTransaction(
            author="caller",
            tenant_id="t1",
            operations=[TransactionOperation(op=TransactionOp.UPSERT_NODE, node=n1)],
        )
    )
    assert not tx_rejected.is_committed

    # Commit with explicit context and confirm rollback succeeds under require_context=True
    from hbllm.hcir.context import HCIRExecutionContext

    ctx = HCIRExecutionContext(tenant_scope=Scope(tenant_id="t1"))
    tx_ok = tm.commit(
        HCIRTransaction(
            author="caller",
            tenant_id="t1",
            operations=[TransactionOperation(op=TransactionOp.UPSERT_NODE, node=n1)],
        ),
        context=ctx,
    )
    assert tx_ok.is_committed
    assert ws.graph.has_node(n1.id)
    rb = tm.rollback(tx_ok.id, reason="ncio_test")
    assert rb is not None and rb.is_committed
    assert not ws.graph.has_node(n1.id)

    # TransitionKB returns deep-copied tx ops (mutating copy cannot leak)
    kb = TransitionKnowledgeBase()
    kb.record_outcome("feat_x", TransitionOutcome.TRAVERSED)
    ops_a = kb.to_transaction_operations()
    assert ops_a and ops_a[0].node_data is not None
    ops_a[0].node_data["tenant_tamper"] = "t_evil"
    ops_b = kb.to_transaction_operations()
    assert ops_b and ops_b[0].node_data is not None
    assert "tenant_tamper" not in ops_b[0].node_data


def test_ncio_032_context_fusion_world_state_tenant_filter() -> None:
    @dataclass
    class _Ent:
        entity_id: str
        tenant_id: str
        confidence: float
        properties: dict[str, Any]

    class _WS:
        _graph = {
            "e1": _Ent("e1", "tenant_a", 0.9, {"k": "a_val"}),
            "e2": _Ent("e2", "tenant_b", 0.9, {"k": "b_secret"}),
        }

    prov = ContextFusionEngine.world_state_provider(_WS())
    out = asyncio.run(prov("query", "tenant_a", 200))
    assert "e1" in out
    assert "e2" not in out


def test_ncio_036_wta_parity_and_lif_negative_floor() -> None:
    # Negative act clamped to 0.0 (matching Rust core) even when threshold <= 0.0
    hits = _python_sparse_wta_topk(
        query_tokens=[1],
        doc_offsets=[0, 1, 3],
        doc_tokens=[1, 1, 2],
        doc_weights=[1.0, 0.1, 0.1],
        top_k=2,
        lateral_inhibition=0.9,
        threshold=0.0,
    )
    assert all(score >= 0.0 for _, score in hits)

    # LIF membrane potential stays bounded under extreme negative current
    neuron = LIFNeuron(LIFConfig(threshold=1.0, reset_potential=0.0, decay_half_life=10.0))
    neuron.step(-1000.0, timestamp=1.0)
    assert neuron.v >= -2.0


def test_ncio_024_counterfactual_planner_no_main_workspace_pollution() -> None:
    from hbllm.hcir.counterfactual_planner import CounterfactualPlanner

    ws = HCIRWorkspaceState()
    services = KernelServices.create_default(workspace=ws)
    planner = CounterfactualPlanner(ws, services)
    goal = GoalNode(id="g1", description="reach target")
    actions = [
        ActionNode(id="a1", modality=ActionModality.LOCOMOTION, intent="move_north"),
        ActionNode(id="a2", modality=ActionModality.LOCOMOTION, intent="move_south"),
    ]
    before_pred_ids = {n.id for n in ws.graph.nodes.values() if n.node_type.value == "prediction"}
    _ = planner.evaluate_and_select_sync(goal, actions, horizon=2)
    after_pred_ids = {n.id for n in ws.graph.nodes.values() if n.node_type.value == "prediction"}
    # Speculative rollouts used commit=False, so main graph did not accumulate PredictionNodes
    assert after_pred_ids == before_pred_ids
