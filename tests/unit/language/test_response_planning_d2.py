"""Unit tests for Work Package D2 — Typed ResponsePlan, Multi-Modal Realization & Verifier (LICC-024)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from hbllm.hcir.capabilities.discourse_composer import DiscourseComposer
from hbllm.hcir.language.core.profile import LanguageProfile
from hbllm.hcir.language.core.response_planner import (
    AtomicClaim,
    OutputFormat,
    OutputMode,
    ResponsePlanner,
    ResponseVerifier,
    TargetAudience,
)
from hbllm.hcir.language.core.universal_engine import UniversalLanguageRealizer
from hbllm.hcir.language.english.realizer import EnglishRealizer
from hbllm.hcir.stores import ingest_text
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.runtime.dialogue_service import _format_capability_result


def _sample_claims() -> list[AtomicClaim]:
    return [
        AtomicClaim(
            claim_id="cl_1",
            subject="Thermodynamic entropy",
            relation="definition",
            obj="a measure of energy dispersal across microstates",
            text="Thermodynamic entropy is a measure of energy dispersal across microstates.",
            evidence_ids=("phys_doc (s1)",),
            confidence=0.94,
        ),
        AtomicClaim(
            claim_id="cl_2",
            subject="Thermodynamic entropy",
            relation="causes",
            obj="irreversible heat flow toward thermal equilibrium",
            text="Thermodynamic entropy causes irreversible heat flow toward thermal equilibrium.",
            evidence_ids=("phys_doc (s2)",),
            confidence=0.91,
        ),
        AtomicClaim(
            claim_id="cl_3",
            subject="Thermodynamic entropy",
            relation="has_property",
            obj="non-decreasing behavior in isolated systems",
            text="Thermodynamic entropy exhibits non-decreasing behavior in isolated systems.",
            evidence_ids=("phys_doc (s3)",),
            confidence=0.93,
        ),
        AtomicClaim(
            claim_id="cl_4",
            subject="Statistical mechanics",
            relation="enables",
            obj="microscopic Boltzmann formulation S = k_B ln W",
            text="Statistical mechanics enables the microscopic Boltzmann formulation S = k_B ln W.",
            evidence_ids=("phys_doc (s4)",),
            confidence=0.95,
        ),
        AtomicClaim(
            claim_id="cl_5",
            subject="Heat engines",
            relation="requires",
            obj="a thermal gradient to convert heat into mechanical work",
            text="Heat engines require a thermal gradient to convert heat into mechanical work.",
            evidence_ids=("phys_doc (s5)",),
            confidence=0.90,
        ),
    ]


@pytest.mark.parametrize("target_words", [100, 500, 1000])
def test_long_form_coherence_scaling_and_determinism(target_words: int) -> None:
    """ResponsePlanner scales cleanly to 100/500/1,000-word budgets deterministically."""
    planner = ResponsePlanner()
    claims = _sample_claims()

    out_a = planner.generate(
        topic="Thermodynamic entropy",
        claims=claims,
        mode=OutputMode.DOCUMENT_DRAFT,
        output_format=OutputFormat.PROSE,
        audience=TargetAudience.TECHNICAL,
        target_word_count=target_words,
        seed=77,
    )
    out_b = planner.generate(
        topic="Thermodynamic entropy",
        claims=claims,
        mode=OutputMode.DOCUMENT_DRAFT,
        output_format=OutputFormat.PROSE,
        audience=TargetAudience.TECHNICAL,
        target_word_count=target_words,
        seed=77,
    )

    assert out_a.text == out_b.text
    assert out_a.seed == 77
    assert out_a.candidate_count >= 3
    assert out_a.verification.passed is True
    assert out_a.verification.claim_precision >= 0.99
    assert out_a.verification.duplicate_segments == ()
    assert out_a.verification.contradictions == ()

    wc = len(out_a.text.split())
    assert wc <= int(target_words * 1.45)
    assert out_a.verification.claim_coverage >= 0.80
    # Must never pad short claims with generic analytical boilerplate filler
    assert "functions as an invariant reference point" not in out_a.text
    assert "Analytically, connecting" not in out_a.text

    # Referring-expression smoothing replaces repeated sentence-initial topic phrases
    if target_words >= 100:
        assert "It " in out_a.text or "Specifically," in out_a.text or "Moreover," in out_a.text


def test_structured_formats_transformation_and_code_preservation() -> None:
    """Verify JSON, Markdown Table, Bullets, Instructions, Code Explanation, and Style Rewrite."""
    planner = ResponsePlanner()
    claims = _sample_claims()

    # 1. JSON schema
    json_out = planner.generate(
        topic="Thermodynamic entropy",
        claims=claims,
        output_format=OutputFormat.JSON,
        seed=11,
    )
    assert json_out.verification.passed is True
    parsed = json.loads(json_out.text)
    assert parsed["topic"] == "Thermodynamic entropy"
    assert parsed["seed"] == 11
    assert len(parsed["claims"]) == len(claims)
    assert "phys_doc (s1)" in parsed["evidence_ids"]

    # 2. Markdown table
    tbl_out = planner.generate(
        topic="Thermodynamic entropy",
        claims=claims,
        output_format=OutputFormat.TABLE,
    )
    assert tbl_out.verification.passed is True
    t_lines = [ln for ln in tbl_out.text.splitlines() if ln.strip().startswith("|")]
    assert len(t_lines) >= len(claims) + 2

    # 3. Bullets
    bul_out = planner.generate(
        topic="Thermodynamic entropy",
        claims=claims,
        output_format=OutputFormat.BULLETS,
    )
    assert bul_out.verification.passed is True
    assert sum(1 for ln in bul_out.text.splitlines() if ln.startswith("- ")) >= len(claims)

    # 4. Instruction sequence
    step_claims = [
        AtomicClaim("st1", "operator", "step", "step1", "Isolate the chamber thermally."),
        AtomicClaim("st2", "operator", "step", "step2", "Measure baseline temperature T1."),
        AtomicClaim("st3", "operator", "step", "step3", "Record equilibrium temperature T2."),
    ]
    inst_out = planner.generate(
        topic="calorimetry protocol",
        claims=step_claims,
        output_format=OutputFormat.INSTRUCTIONS,
    )
    assert inst_out.verification.passed is True
    assert "1. Isolate the chamber thermally." in inst_out.text
    assert "2. Measure baseline temperature T1." in inst_out.text
    assert "3. Record equilibrium temperature T2." in inst_out.text

    # 5. Code explanation preserving backtick literals
    code_claims = [
        AtomicClaim(
            "cd1",
            "TransactionManager",
            "requires",
            "ConstitutionalVerifier",
            "`TransactionManager.commit()` calls `ConstitutionalVerifier.verify()` before persisting nodes.",
        ),
        AtomicClaim(
            "cd2",
            "TransactionManager",
            "enables",
            "rollback",
            "On rejection, `TransactionManager.rollback()` restores the prior snapshot cleanly.",
        ),
    ]
    code_out = planner.generate(
        topic="TransactionManager.commit()",
        claims=code_claims,
        output_format=OutputFormat.CODE_EXPLANATION,
    )
    assert code_out.verification.passed is True
    assert "`TransactionManager.commit()`" in code_out.text
    assert "`ConstitutionalVerifier.verify()`" in code_out.text
    assert "`TransactionManager.rollback()`" in code_out.text

    # 6. Faithful style transformation (formal rewrite without invented claims)
    rewrite_out = planner.generate(
        topic="Thermodynamic entropy",
        claims=claims[:2],
        mode=OutputMode.TRANSFORMATION,
        style="formal",
    )
    assert rewrite_out.verification.passed is True
    assert rewrite_out.verification.claim_precision == 1.0
    assert "Formal restatement concerning Thermodynamic entropy" in rewrite_out.text


def test_creative_vs_factual_separation_and_verifier_repair() -> None:
    """Creative fiction stays clearly labeled; ResponseVerifier strips unsupported claims/conflicts/duplicates."""
    planner = ResponsePlanner()
    grounded = AtomicClaim(
        "g1",
        "Humboldt current",
        "causes",
        "coastal cooling",
        "The Humboldt current cools arid South American coasts.",
        evidence_ids=("climate_doc",),
    )
    invented = AtomicClaim(
        "i1",
        "Humboldt current",
        "creative_scene",
        "",
        "Silver mist drifted across the wooden bow at dawn.",
        grounded=False,
        invented=True,
    )
    creative_out = planner.generate(
        topic="Humboldt current",
        claims=[grounded, invented],
        mode=OutputMode.CREATIVE,
        creative_mode=True,
    )
    assert creative_out.verification.passed is True
    assert "[Grounded Facts]" in creative_out.text
    assert "[Creative / Invented Narrative]" in creative_out.text
    assert "climate_doc" in creative_out.text

    # Direct verifier test against injected unsupported claim, duplicate paragraph, and contradiction
    plan = planner.content_planner.build_plan(
        topic="cache eviction",
        claims=[
            AtomicClaim(
                "vc1",
                "Cache eviction",
                "has_property",
                "deterministic",
                "Cache eviction is deterministic under LRU.",
            )
        ],
    )
    bad_draft = (
        "Cache eviction is deterministic under LRU.\n\n"
        "Cache eviction is deterministic under LRU.\n\n"
        "Cache eviction is not deterministic under LRU. "
        "Mars holds 14 crystal moons in orbit."
    )
    repaired, report = ResponseVerifier().verify(bad_draft, plan, auto_repair=True)
    assert report.repaired is True
    assert report.duplicate_segments
    assert report.unsupported_claims
    assert report.contradictions
    assert "14 crystal moons" not in repaired
    assert "not deterministic" not in repaired


def test_tool_receipt_honesty_and_realizer_integration() -> None:
    """Tool receipt never claims unsupported tasks succeeded; Realizers & DialogueService integrate cleanly."""
    receipt = SimpleNamespace(
        verb="deploy",
        result={
            "content": "Validated local schema.",
            "unsupported_portions": ["production cluster rollout not available offline"],
        },
    )
    msg = _format_capability_result(receipt)
    assert "Validated local schema." in msg
    assert "Unsupported / pending portions (not executed)" in msg
    assert "production cluster rollout not available offline" in msg

    # EnglishRealizer and UniversalLanguageRealizer expose realize_plan()
    en_realizer = EnglishRealizer()
    uni_realizer = UniversalLanguageRealizer(LanguageProfile(iso_code="en", name="English"))
    plan = ResponsePlanner().content_planner.build_plan(
        topic="helium",
        claims=[AtomicClaim("h1", "Helium", "has_property", "noble gas", "Helium is a noble gas.")],
        output_format=OutputFormat.JSON,
    )
    assert json.loads(en_realizer.realize_plan(plan).text)["topic"] == "helium"
    assert json.loads(uni_realizer.realize_plan(plan).text)["topic"] == "helium"

    # End-to-end DialogueService.plan_and_generate_response + DiscourseComposer structured mode
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="d2_e2e_world",
            tenant_id="t_d2",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        store = sys_obj.services.span_store
        assert store is not None
        ingest_text(
            store,
            "Titanium has a melting point of 1668 C and resists seawater corrosion.",
            tenant_id="t_d2",
            doc_id="ti_ref",
            target_span_bytes=512,
            min_span_bytes=32,
            overlap_bytes=0,
        )
        out = sys_obj.dialogue_service.plan_and_generate_response(
            "What is titanium?",
            topic="titanium",
            mode="grounded_answer",
            output_format="json",
            seed=9,
        )
        assert out.verification.passed is True
        data = json.loads(out.text)
        assert data["topic"] == "titanium"
        assert data["claims"]
        assert "ti_ref" in data["evidence_ids"][0]

        composer = DiscourseComposer(
            tiered_workspace=sys_obj.tiered_workspace,
            ontology_store=sys_obj.services.ontology_store,
            span_store=sys_obj.services.span_store,
            hybrid_span_index=sys_obj.services.hybrid_span_index,
        )
        comp = composer.compose(
            topic="titanium",
            tenant_id="t_d2",
            output_format="table",
        )
        assert comp["ok"] is True
        assert "| Subject | Relation |" in comp["content"]
        assert "[Grounded in: ti_ref]" in comp["content"]
    finally:
        sys_obj.close()
