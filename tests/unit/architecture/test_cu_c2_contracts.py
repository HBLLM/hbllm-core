"""Adversarial contract regression suite for Package C2."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hbllm.hcir.capabilities.math_capabilities import (
    PURE_MATH_CAPABILITIES,
    MathCapabilityExecutor,
)
from hbllm.hcir.grounding.contracts.enums import EvidenceRelation, ModalitySource
from hbllm.hcir.grounding.contracts.evidence import ClockDomain, EvidenceRecord, TemporalSpan
from hbllm.hcir.grounding.epistemics.calibration import EvidenceCalibrator
from hbllm.hcir.grounding.epistemics.fusion import DependencyGroupEvidenceFusion
from hbllm.hcir.kernel.attention_graph import AttentionManager
from hbllm.hcir.kernel.autonomy_tracker import EpistemicCalibrator
from hbllm.hcir.kernel.cognitive_abi import (
    CapabilityCall,
    CapabilityResult,
    CapabilityStatus,
    normalize_capability_status,
)
from hbllm.hcir.nodes import GoalNode, PredictionErrorNode
from hbllm.hcir.reasoning.mathematical_corpus_bridge import MathematicalCorpusEngine
from hbllm.hcir.reasoning.unified_runtime import _SpeculativeCapabilityResolver
from hbllm.hcir.replay_debugger import _TRUSTED_PURE_MATH_CAPABILITIES
from hbllm.hcir.stores import InMemorySpanStore, ingest_text
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Attention, Scope, SecurityLevel
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.runtime.dialogue_service import _format_capability_result


def test_c2_cu009_abi_defaults_and_receipt_honesty() -> None:
    c1 = CapabilityCall(capability_name="math.eval")
    c2 = CapabilityCall(capability_name="math.eval")
    r1 = CapabilityResult(capability_name="math.eval")
    r2 = CapabilityResult(capability_name="math.eval")

    assert c1.context_id != c2.context_id
    assert c1.context_id != "default_ctx"
    assert r1.receipt_id != r2.receipt_id
    assert r1.receipt_id != "rcpt_abi_0"
    assert r1.status == CapabilityStatus.UNKNOWN

    assert normalize_capability_status("success") == CapabilityStatus.SUCCESS
    assert normalize_capability_status("ok") == CapabilityStatus.SUCCESS
    assert normalize_capability_status("error") == CapabilityStatus.FAILED
    assert normalize_capability_status("refused") == CapabilityStatus.DENIED
    assert normalize_capability_status("bogus_state") == CapabilityStatus.UNKNOWN
    assert normalize_capability_status(None) == CapabilityStatus.UNKNOWN

    denied_msg = _format_capability_result(
        SimpleNamespace(verb="math.discover", result={"status": "DENIED", "error": "read_only"})
    )
    assert "Executed" not in denied_msg
    assert "denied" in denied_msg.lower()

    unknown_msg = _format_capability_result(SimpleNamespace(verb="mystery", result={"weird": 123}))
    assert "Executed" not in unknown_msg
    assert "unrecognized" in unknown_msg.lower()

    ok_msg = _format_capability_result(SimpleNamespace(verb="ping", result={"ok": True}))
    assert ok_msg == "Executed ping."


@pytest.mark.asyncio
async def test_c2_cu006_pure_allowlist_and_executor_guards() -> None:
    assert "math.discover" not in PURE_MATH_CAPABILITIES
    assert "math.discover" not in _TRUSTED_PURE_MATH_CAPABILITIES
    assert _SpeculativeCapabilityResolver._is_pure_math_alu("math.eval") is True
    assert _SpeculativeCapabilityResolver._is_pure_math_alu("math.discover") is False

    base_res = MagicMock()
    unsafe_impl = SimpleNamespace(required_permissions=("db_write",), tags=())
    base_res.resolve_implementation.return_value = unsafe_impl
    spec = _SpeculativeCapabilityResolver(base_res)
    assert spec.resolve_implementation("math.eval") is None
    denied = await spec.resolve_and_execute("math.eval", {"expression": "1+1"})
    assert denied["status"] == "DENIED"

    ws = HCIRWorkspaceState()
    foreign_ws = HCIRWorkspaceState()
    exec_obj = MathCapabilityExecutor(workspace=ws)

    ro_res = await exec_obj.execute({"capability": "math.discover", "read_only": True})
    assert ro_res["ok"] is False and ro_res["status"] == "DENIED"

    sub_res = await exec_obj.execute({"capability": "math.discover", "workspace": foreign_ws})
    assert sub_res["ok"] is False and sub_res["status"] == "DENIED"


def test_c2_cu006_mathematical_corpus_atomic_commit_rollback() -> None:
    ws = HCIRWorkspaceState()
    store = InMemorySpanStore()
    corpus = (
        "MATH_EXAMPLE: add(0, 1) = 1\n"
        "MATH_EXAMPLE: add(1, 0) = 1\n"
        "MATH_EXAMPLE: add(1, 1) = 2\n"
        "MATH_AXIOM: add(0, x) = x\n"
        "MATH_CONJECTURE: add(x, 0) = x\n"
    )
    ingest_text(store, corpus, tenant_id="t_atom", doc_id="doc_atom")

    calls: list[int] = []
    orig_commit = ws.commit_operations

    def _fail_combined(ops, *args, **kwargs):
        calls.append(len(ops))
        return SimpleNamespace(is_committed=False, rejection_reason="injected_edge_failure")

    ws.commit_operations = _fail_combined  # type: ignore[method-assign]
    try:
        res = MathematicalCorpusEngine().discover_from_corpus(
            store, tenant_id="t_atom", doc_id="doc_atom", workspace=ws
        )
    finally:
        ws.commit_operations = orig_commit  # type: ignore[method-assign]

    assert len(calls) == 1
    assert res.nodes_committed == 0
    assert len(ws.graph.nodes) == 0


def test_c2_cu020_calibration_evidence_and_conflict_fusion() -> None:
    cal = EpistemicCalibrator()
    for bad in ("false", "true", None, 1, 0.5):
        with pytest.raises(ValueError):
            cal.evaluate_calibration("d", [0.8], [bad])  # type: ignore[list-item]

    for bad_ts in (float("nan"), float("inf"), -1.0, True, "bad"):
        with pytest.raises(ValueError):
            EvidenceRecord(
                evidence_id="e1",
                observation_id="o1",
                source_channel_id="s1",
                modality=ModalitySource.VISION,
                model_name="m",
                model_version="1",
                dependency_group="g1",
                perceptual_score=0.8,
                timestamp=bad_ts,  # type: ignore[arg-type]
            )

    ev_cal = EvidenceCalibrator()
    rec_unknown_model = EvidenceRecord(
        evidence_id="e_unk",
        observation_id="o1",
        source_channel_id="s1",
        modality=ModalitySource.VISION,
        model_name="unregistered_model",
        model_version="1",
        dependency_group="g1",
        perceptual_score=0.8,
    )
    calibrated = ev_cal.calibrate_record(rec_unknown_model)
    assert calibrated.calibration_profile == "default"
    assert calibrated.confidence_kind == "heuristic_default"

    rec_sup = EvidenceRecord(
        evidence_id="e_sup",
        observation_id="o1",
        source_channel_id="cam_a",
        modality=ModalitySource.VISION,
        model_name="m",
        model_version="1",
        dependency_group="src_a",
        perceptual_score=0.9,
        calibrated_likelihood=0.9,
        evidence_strength=0.9,
        relation=EvidenceRelation.SUPPORTS,
    )
    rec_ref = EvidenceRecord(
        evidence_id="e_ref",
        observation_id="o2",
        source_channel_id="cam_b",
        modality=ModalitySource.AUDIO,
        model_name="m",
        model_version="1",
        dependency_group="src_b",
        perceptual_score=0.9,
        calibrated_likelihood=0.9,
        evidence_strength=0.9,
        relation=EvidenceRelation.REFUTES,
    )
    fused = DependencyGroupEvidenceFusion().fuse([rec_sup, rec_ref])
    assert fused.has_conflict is True
    assert fused.epistemic_state == "conflicted"
    assert fused.support_strength >= 0.3
    assert fused.refute_strength >= 0.3


def test_c2_cu021_attention_bounded_conflict_reserved_scoped_readonly() -> None:
    ws = HCIRWorkspaceState()
    ops: list[TransactionOperation] = []
    for i in range(10):
        g = GoalNode(
            id=f"goal_alice_{i}",
            description=f"Goal {i}",
            priority=0.95,
            scope=Scope(tenant_id="t1", user_id="alice", security_level=SecurityLevel.USER),
        )
        ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=g.id, node_data=g.model_dump(mode="json")
            )
        )
    bob_goal = GoalNode(
        id="goal_bob_secret",
        description="Bob Goal",
        priority=1.0,
        scope=Scope(tenant_id="t1", user_id="bob", security_level=SecurityLevel.USER),
    )
    err = PredictionErrorNode(
        id="err_critical",
        predicted_value="ok",
        observed_value="fault",
        error_magnitude=0.25,
        scope=Scope(tenant_id="t1", user_id="alice", security_level=SecurityLevel.USER),
    )
    for node in (bob_goal, err):
        ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=node.id,
                node_data=node.model_dump(mode="json"),
            )
        )
    ws.commit_operations(ops, author="test")
    ws.attention = Attention(salience=0.42)

    mgr = AttentionManager(ws)
    ag = mgr.recompute_attention(
        tenant_id="t1",
        principal_id="alice",
        max_focus_nodes=4,
        conflict_reserve=2,
        read_only=True,
    )
    assert len(ag.focus_nodes) == 4
    assert "err_critical" in ag.focus_nodes
    assert "goal_bob_secret" not in ag.focus_nodes
    assert ag.reserved_conflict_count == 1
    assert ag.is_partial is True
    assert ag.truncated_count > 0
    assert ws.attention.salience == 0.42


def test_c2_cu028_temporal_span_validation_and_clock_domain() -> None:
    s_wall = TemporalSpan(start_s=10.0, end_s=12.0, clock_domain=ClockDomain.WALL_UTC)
    s_wall2 = TemporalSpan(start_s=11.0, end_s=13.0, clock_domain=ClockDomain.WALL_UTC)
    s_mono = TemporalSpan(start_s=10.0, end_s=12.0, clock_domain=ClockDomain.MONOTONIC)
    s_unk = TemporalSpan(start_s=10.0, end_s=12.0, clock_domain=ClockDomain.UNKNOWN)

    assert s_wall.comparable_with(s_wall2) is True
    assert s_wall.comparable_with(s_mono) is False
    assert s_wall.comparable_with(s_unk) is False
    assert s_unk.comparable_with(s_unk) is False

    with pytest.raises(ValueError):
        TemporalSpan(start_s=5.0, end_s=4.0, clock_domain=ClockDomain.WALL_UTC)
    with pytest.raises(ValueError):
        TemporalSpan(start_s=float("nan"), end_s=5.0, clock_domain=ClockDomain.WALL_UTC)
    with pytest.raises(ValueError):
        TemporalSpan(start_s=1.0, end_s=2.0, uncertainty_s=-0.1, clock_domain=ClockDomain.WALL_UTC)
