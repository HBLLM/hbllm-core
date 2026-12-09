"""Hardening regression tests for OutputCompiler, ContextNavigatorOperator binding & GraphValidator cycles."""

from __future__ import annotations

from typing import Any

from hbllm.hcir.graph import CognitiveGraph, ConceptNode, HCIREdge, HCIREdgeType
from hbllm.hcir.planning.output_compiler import (
    _MAX_DPO_PAIR_CHARS,
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    CompiledArtifactResult,
    CompiledArtifactUnit,
    OutputCompiler,
    RepairAttemptRecord,
    SynthesisContext,
    UnitStatus,
    export_dpo_preference_pairs,
)
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningProblem,
)
from hbllm.hcir.reasoning.operators.registry import create_default_operator_registry
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.stores.span_store import SQLiteSpanStore, ingest_text
from hbllm.hcir.types import Scope
from hbllm.hcir.validation import GraphValidator
from hbllm.hcir.workspace import HCIRWorkspaceState


class _CallbackSynthesizer:
    def __init__(self, fn: Any) -> None:
        self._fn = fn

    def synthesize(self, ctx: SynthesisContext) -> str:
        return str(self._fn(ctx))


def test_output_compiler_detects_same_wave_sibling_contradiction() -> None:
    bp = ArtifactBlueprint(
        blueprint_id="bp_sib_contra",
        tenant_id="t_hc",
        doc_id="doc_sib",
        title="Same Wave Contradiction Test",
        target_format=ArtifactFormat.MARKDOWN,
        units=(
            ArtifactUnitSpec(unit_id="u_early", title="Early Section", ordinal=1),
            ArtifactUnitSpec(unit_id="u_late", title="Late Section", ordinal=2),
        ),
    )

    def _synth(ctx: SynthesisContext) -> str:
        if ctx.unit.unit_id == "u_early":
            return "Claim: The cooling valve is open during idle checks.\n"
        if ctx.prior_violations:
            return "Claim: The backup pump stays offline during maintenance.\n"
        return "Claim: The cooling valve is not open during idle checks.\n"

    # Without repair retries, the later sibling must fail on same-wave contradiction
    ws = HCIRWorkspaceState(tenant_id="t_hc")
    comp_fail = OutputCompiler(
        synthesizer=_CallbackSynthesizer(_synth),
        max_workers=2,
        max_repairs_per_unit=0,
        enable_contradiction_check=True,
    )
    res_fail = comp_fail.compile_blueprint(bp, workspace=ws)
    assert res_fail.passed is False
    assert res_fail.units["u_early"].status == UnitStatus.VERIFIED
    assert res_fail.units["u_late"].status == UnitStatus.FAILED
    assert any(
        "contradiction_op::u_late::u_early" == v.contract_id
        for v in res_fail.units["u_late"].violations
    )
    assert any(e.edge_type == HCIREdgeType.CONTRADICTS for e in ws.graph.all_edges())

    # With repair budget, localized repair resolves the sibling contradiction
    comp_fix = OutputCompiler(
        synthesizer=_CallbackSynthesizer(_synth),
        max_workers=2,
        max_repairs_per_unit=1,
        enable_contradiction_check=True,
    )
    res_fix = comp_fix.compile_blueprint(bp)
    assert res_fix.passed is True
    assert res_fix.total_repairs >= 1


def test_output_compiler_preserves_resumed_claims_for_downstream_contradiction() -> None:
    bp1 = ArtifactBlueprint(
        blueprint_id="bp_resume_contra",
        tenant_id="t_res",
        doc_id="doc_res",
        title="Resume Contradiction Audit",
        target_format=ArtifactFormat.MARKDOWN,
        units=(
            ArtifactUnitSpec(unit_id="u1", title="Foundation", ordinal=1),
            ArtifactUnitSpec(unit_id="u2", title="Followup", ordinal=2, dependencies=("u1",)),
        ),
    )

    def _synth1(ctx: SynthesisContext) -> str:
        if ctx.unit.unit_id == "u1":
            return "Claim: System clock mode is monotonic.\n"
        return "Claim: Telemetry logging is active.\n"

    comp1 = OutputCompiler(
        synthesizer=_CallbackSynthesizer(_synth1),
        max_repairs_per_unit=0,
        enable_contradiction_check=True,
    )
    partial = comp1.compile_blueprint(bp1, stop_after_wave=1)
    assert partial.resumed_count == 0
    assert "u1" in partial.units and "u2" not in partial.units

    def _synth2(ctx: SynthesisContext) -> str:
        return "Claim: System clock mode is not monotonic.\n"

    comp2 = OutputCompiler(
        synthesizer=_CallbackSynthesizer(_synth2),
        max_repairs_per_unit=0,
        enable_contradiction_check=True,
    )
    resumed = comp2.compile_blueprint(bp1, resume_from=partial)
    assert resumed.resumed_count == 1
    assert resumed.units["u2"].status == UnitStatus.FAILED
    assert any("u1" in v.contract_id for v in resumed.units["u2"].violations)


def test_default_operator_registry_binds_context_navigator_substrates() -> None:
    span_store = SQLiteSpanStore(":memory:")
    h_idx = HybridSpanIndex()
    ingest_text(
        span_store,
        b"Thermal shield tolerance is 450 Kelvin under peak load.",
        tenant_id="t_nav",
        doc_id="doc_spec",
        hybrid_index=h_idx,
    )
    reg = create_default_operator_registry(span_store=span_store, hybrid_index=h_idx)
    op = reg.get("context_navigator")
    assert op is not None
    prob = ReasoningProblem(
        problem_type=ProblemType.EXPLANATION,
        description="Locate thermal shield tolerance in doc_spec",
        parameters=(
            ("navigator_mode", "local"),
            ("doc_id", "doc_spec"),
            ("query", "thermal shield tolerance"),
        ),
    )
    ctx = CognitiveContext(
        graph_view=FrozenGraphView(nodes={}, edges={}),
        problem=prob,
        scope=Scope(tenant_id="t_nav"),
    )
    res = op.execute(prob, ctx)
    bundle = res.conclusions.get("bundle")
    assert bundle is not None and len(bundle.items) >= 1
    assert any("450 Kelvin" in it.text_excerpt for it in bundle.items)
    assert res.metadata.get("reason") != "No ISpanStore attached to ContextNavigatorOperator"
    span_store.close()


def test_graph_validator_catches_two_node_cycle_with_sibling_edge() -> None:
    g = CognitiveGraph()
    for nid in ("A", "B", "C"):
        g.add_node(ConceptNode(id=nid, label=nid, definition=nid))
    # Sibling edge A -> C plus 2-node cycle A -> B -> A
    g.add_edge(HCIREdge(id="e_ac", edge_type=HCIREdgeType.DEPENDS_ON, sources=["A"], targets=["C"]))
    g.add_edge(HCIREdge(id="e_ab", edge_type=HCIREdgeType.DEPENDS_ON, sources=["A"], targets=["B"]))
    g.add_edge(HCIREdge(id="e_ba", edge_type=HCIREdgeType.DEPENDS_ON, sources=["B"], targets=["A"]))

    report = GraphValidator().validate(g)
    assert any(issue.code == "DEPENDENCY_CYCLE" for issue in report.issues)


def test_output_compiler_rejects_conflicting_resumed_unit_and_aligns_dpo_limits() -> None:
    bp = ArtifactBlueprint(
        blueprint_id="bp_res_conflict",
        tenant_id="t_res2",
        doc_id="doc_res2",
        title="Resumed Conflict & DPO Truncation",
        target_format=ArtifactFormat.MARKDOWN,
        units=(
            ArtifactUnitSpec(unit_id="u1", title="First", ordinal=1),
            ArtifactUnitSpec(unit_id="u2", title="Second", ordinal=2),
        ),
    )
    bad_checkpoint = CompiledArtifactResult(
        blueprint_id=bp.blueprint_id,
        tenant_id=bp.tenant_id,
        doc_id=bp.doc_id,
        target_format=ArtifactFormat.MARKDOWN,
        passed=True,
        units={
            "u1": CompiledArtifactUnit(
                unit_id="u1",
                ordinal=1,
                status=UnitStatus.VERIFIED,
                artifact_format=ArtifactFormat.MARKDOWN,
                spec_digest=bp.units[0].spec_digest(),
                content_hash="h1",
                token_estimate=8,
                byte_len=36,
                attempt_count=1,
                repair_count=0,
                exported_symbols=(),
                exported_types=(),
                in_memory_content="Claim: The safety latch is locked.\n",
            ),
            "u2": CompiledArtifactUnit(
                unit_id="u2",
                ordinal=2,
                status=UnitStatus.VERIFIED,
                artifact_format=ArtifactFormat.MARKDOWN,
                spec_digest=bp.units[1].spec_digest(),
                content_hash="h2",
                token_estimate=9,
                byte_len=40,
                attempt_count=1,
                repair_count=0,
                exported_symbols=(),
                exported_types=(),
                in_memory_content="Claim: The safety latch is not locked.\n",
            ),
        },
        ordered_unit_ids=("u1", "u2"),
        waves=(("u1", "u2"),),
        total_tokens_est=17,
        total_bytes=76,
        verified_count=2,
        failed_count=0,
        total_repairs=0,
        resumed_count=0,
    )

    def _repair_synth(ctx: SynthesisContext) -> str:
        return "Claim: Telemetry heartbeat is nominal.\n"

    resumed = OutputCompiler(
        synthesizer=_CallbackSynthesizer(_repair_synth),
        max_repairs_per_unit=0,
        enable_contradiction_check=True,
    ).compile_blueprint(bp, resume_from=bad_checkpoint)
    assert resumed.resumed_count == 1
    assert resumed.passed is True
    assert resumed.units["u2"].in_memory_content == "Claim: Telemetry heartbeat is nominal.\n"

    # Verify DPO chosen & rejected share the exact same truncation cap
    long_chosen = "C" * (_MAX_DPO_PAIR_CHARS + 500)
    long_rejected = "R" * (_MAX_DPO_PAIR_CHARS + 500)
    dpo_res = CompiledArtifactResult(
        blueprint_id="bp_dpo",
        tenant_id="t_dpo",
        doc_id="doc_dpo",
        target_format=ArtifactFormat.MARKDOWN,
        passed=True,
        units={
            "u1": CompiledArtifactUnit(
                unit_id="u1",
                ordinal=1,
                status=UnitStatus.VERIFIED,
                artifact_format=ArtifactFormat.MARKDOWN,
                spec_digest="d1",
                content_hash="hd1",
                token_estimate=2100,
                byte_len=len(long_chosen),
                attempt_count=2,
                repair_count=1,
                exported_symbols=(),
                exported_types=(),
                in_memory_content=long_chosen,
                repair_traces=(
                    RepairAttemptRecord(
                        attempt_number=1,
                        rejected_content=long_rejected,
                        violation_reasons=("size",),
                    ),
                ),
            ),
        },
        ordered_unit_ids=("u1",),
        waves=(("u1",),),
        total_tokens_est=2100,
        total_bytes=len(long_chosen),
        verified_count=1,
        failed_count=0,
        total_repairs=1,
        resumed_count=0,
    )
    pairs = export_dpo_preference_pairs(dpo_res)
    assert len(pairs) == 1
    assert len(pairs[0]["chosen"]) == _MAX_DPO_PAIR_CHARS
    assert len(pairs[0]["rejected"]) == _MAX_DPO_PAIR_CHARS
