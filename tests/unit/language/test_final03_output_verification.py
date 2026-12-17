"""FINAL-03 (P0): Independent typed claim, provenance, format, anti-padding, and entrypoint verification."""

from __future__ import annotations

import json
from types import SimpleNamespace

from hbllm.hcir.language.core.response_planner import (
    AtomicClaim,
    OutputFormat,
    OutputMode,
    ResponsePlanner,
    ResponseVerifier,
)
from hbllm.hcir.stores import ingest_text
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.runtime.dialogue_service import _format_capability_result


def _base_plan() -> tuple[ResponsePlanner, object]:
    planner = ResponsePlanner()
    claims = [
        AtomicClaim(
            claim_id="cl_ti",
            subject="Titanium",
            relation="has_property",
            obj="melting point of 1668 C",
            text="Titanium melts at 1668 C under vacuum since 2020.",
            evidence_ids=("doc_ti (s1)",),
            confidence=0.95,
        ),
        AtomicClaim(
            claim_id="cl_vault",
            subject="Project Apollo",
            relation="uses",
            obj="Vault keys",
            text="Project Apollo uses Vault keys every 90 days.",
            evidence_ids=("doc_sec (s2)",),
            confidence=0.93,
        ),
    ]
    plan = planner.content_planner.build_plan(
        topic="System Specs",
        claims=claims,
        output_format=OutputFormat.PROSE,
    )
    return planner, plan


def test_final03_rejects_polarity_quantity_date_role_swap_despite_word_overlap() -> None:
    """High word-overlap attacks (polarity flip, number/year mutation, role swap) must fail verification."""
    _planner, plan = _base_plan()
    verifier = ResponseVerifier()

    bad_candidates = [
        "Titanium does not melt at 1668 C under vacuum since 2020.",  # polarity inversion
        "Titanium melts at 999 C under vacuum since 2020.",  # numeric mutation
        "Titanium melts at 1668 C under vacuum since 2029.",  # year mutation
        "Vault keys use Project Apollo every 90 days.",  # subject/object role swap
        "Titanium melts at 1668 C and explodes in nitrogen [Source: doc_ti (s1)].",  # extra unverified fact
        "Titanium melts at 1668 C under vacuum since 2020 [Source: fake_source].",  # fabricated citation
    ]
    for bad in bad_candidates:
        _txt, report = verifier.verify(bad, plan, auto_repair=False)  # type: ignore[arg-type]
        assert not report.passed, f"Expected rejection for: {bad}"
        assert report.unsupported_claims, f"Expected unsupported claim recorded for: {bad}"


def test_final03_no_heading_table_json_or_scaffold_bypass() -> None:
    """Headings, Markdown table rows, JSON claims, and scaffold leads cannot hide unverified claims."""
    planner, plan = _base_plan()
    verifier = ResponseVerifier()

    # 1. Smuggled fabricated heading and scaffold prefix in PROSE
    bad_prose = (
        "### Mars holds 14 moons in orbit\n"
        "Technical analysis of Mars reveals 14 moons.\n\n"
        "Titanium melts at 1668 C under vacuum since 2020."
    )
    repaired, rep = verifier.verify(bad_prose, plan, auto_repair=True)  # type: ignore[arg-type]
    assert rep.unsupported_claims
    assert "Mars" not in repaired
    assert "14 moons" not in repaired
    assert "Titanium melts at 1668 C" in repaired

    # 2. Fabricated Markdown TABLE row cannot bypass via leading '|'
    tbl_plan = planner.content_planner.build_plan(
        topic="System Specs",
        claims=plan.required_claims,  # type: ignore[attr-defined]
        output_format=OutputFormat.TABLE,
    )
    bad_table = (
        "| Subject | Relation | Statement / Detail | Evidence |\n"
        "| --- | --- | --- | --- |\n"
        "| Titanium | melts | Titanium melts at 1668 C under vacuum since 2020. | doc_ti (s1) |\n"
        "| Mars | orbits | Mars holds 14 crystal moons in orbit. | fake_doc |"
    )
    rep_tbl_txt, tbl_report = verifier.verify(bad_table, tbl_plan, auto_repair=True)
    assert tbl_report.unsupported_claims
    assert "14 crystal moons" not in rep_tbl_txt

    # 3. Fabricated JSON claim entry fails verification
    json_plan = planner.content_planner.build_plan(
        topic="System Specs",
        claims=plan.required_claims,  # type: ignore[attr-defined]
        output_format=OutputFormat.JSON,
    )
    bad_json = json.dumps(
        {
            "topic": "System Specs",
            "claims": [
                {
                    "id": "cl_fake",
                    "statement": "Titanium does not melt at 999 C.",
                    "polarity": True,
                    "invented": False,
                    "evidence_ids": ["doc_ti (s1)"],
                }
            ],
        }
    )
    _jtxt, jrep = verifier.verify(bad_json, json_plan, auto_repair=False)
    assert not jrep.passed
    assert jrep.unsupported_claims


def test_final03_no_boilerplate_padding_truthful_short_output_and_multi_claim_scaling() -> None:
    """When sources have few claims, output stays concise without boilerplate; 40 claims scale naturally."""
    planner = ResponsePlanner()
    short_claims = [
        AtomicClaim(
            claim_id="sc1",
            subject="Helium",
            relation="boils_at",
            obj="4.2 K",
            text="Helium boils at 4.2 K at atmospheric pressure.",
            evidence_ids=("cryo (s1)",),
        )
    ]
    out_short = planner.generate(
        topic="Helium",
        claims=short_claims,
        mode=OutputMode.DOCUMENT_DRAFT,
        output_format=OutputFormat.PROSE,
        target_word_count=1000,
    )
    assert out_short.verification.passed is True
    assert out_short.verification.claim_precision == 1.0
    assert len(out_short.text.split()) < 120
    assert "Analytically, connecting" not in out_short.text
    assert "Comparing claim" not in out_short.text
    assert "epistemic confidence rests at" not in out_short.text

    # Genuine scaling with 35 distinct grounded claims
    rich_claims = [
        AtomicClaim(
            claim_id=f"rc_{i}",
            subject=f"Component {i}",
            relation="operates_at",
            obj=f"{100 + i} Hz",
            text=f"Component {i} operates reliably at {100 + i} Hz under calibrated load.",
            evidence_ids=(f"spec_doc (s{i})",),
        )
        for i in range(1, 36)
    ]
    out_rich = planner.generate(
        topic="Subsystem Components",
        claims=rich_claims,
        mode=OutputMode.DOCUMENT_DRAFT,
        output_format=OutputFormat.PROSE,
        target_word_count=600,
    )
    assert out_rich.verification.passed is True
    assert len(out_rich.text.split()) >= 350
    assert out_rich.verification.claim_coverage >= 0.90


def test_final03_tool_receipt_honesty_and_dialogue_service_entrypoint() -> None:
    """Failed/partial tool receipts never report false success; DialogueService verifies grounded outputs."""
    failed_receipt = SimpleNamespace(
        verb="deploy",
        success=False,
        error="cluster timeout",
        result={"ok": False, "exit_code": 1},
    )
    msg_fail = _format_capability_result(failed_receipt)
    assert "failed" in msg_fail.lower()
    assert "completed" not in msg_fail.lower()

    partial_receipt = SimpleNamespace(
        verb="check",
        success=True,
        result={"content": "Checked config.", "unsupported_portions": ["live probe skipped"]},
    )
    msg_part = _format_capability_result(partial_receipt)
    assert "Unsupported / pending portions" in msg_part
    assert "live probe skipped" in msg_part

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="f03_ds", tenant_id="t_f03", memory_dir=None, enable_grounding=False
        )
    )
    try:
        assert sys_obj.services.span_store is not None
        ingest_text(
            sys_obj.services.span_store,
            "Gateway timeout is 30 seconds in cluster profile alpha.",
            tenant_id="t_f03",
            doc_id="gw_doc",
            target_span_bytes=512,
            min_span_bytes=32,
            overlap_bytes=0,
        )
        out = sys_obj.dialogue_service.plan_and_generate_response(
            "What is the gateway timeout?",
            topic="gateway timeout",
            mode="grounded_answer",
            output_format="prose",
            target_word_count=400,
        )
        assert out.verification.passed is True
        assert out.verification.claim_precision >= 0.99
        assert "30 seconds" in out.text
        assert "Analytically, connecting" not in out.text
        assert len(out.text.split()) < 150
    finally:
        sys_obj.close()
