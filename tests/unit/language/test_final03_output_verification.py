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


def test_fr02_predicate_argument_minimal_mutations_and_paraphrases() -> None:
    """Reject changed predicates, spatial/temporal inversions, quantifiers, modalities & swapped roles."""
    from hbllm.hcir.language.core.claim_verifier import (
        _matches_authorized_claim,
        extract_typed_claim,
    )

    planner = ResponsePlanner()
    verifier = ResponseVerifier()

    minimal_rejections = [
        (
            "motor",
            "causes",
            "vibration",
            "The motor causes vibration.",
            "The motor requires vibration.",
        ),
        (
            "sensor",
            "located_above",
            "valve",
            "The sensor is above the valve.",
            "The sensor is below the valve.",
        ),
        (
            "motor",
            "located_on",
            "platform",
            "The motor is on the platform.",
            "The motor is under the platform.",
        ),
        (
            "motor",
            "located_on",
            "housing",
            "The motor is on the housing.",
            "The motor is in the housing.",
        ),
        ("lathe", "has", "chuck", "A lathe has a chuck.", "A lathe is a chuck."),
        ("valve", "opens", "startup", "Valve opens before startup.", "Valve opens after startup."),
        ("pump", "leak", "", "Some pumps leak.", "All pumps leak."),
        ("beam", "length", "10 m", "Beam length is 10 m.", "Beam length is 100 m."),
        (
            "titanium",
            "melts",
            "1668 C",
            "Titanium might melt at 1668 C.",
            "Titanium melts at 1668 C.",
        ),
        (
            "motor",
            "causes",
            "vibration",
            "The motor causes vibration.",
            "The motor causes vibration and the pump leaks oil.",
        ),
    ]
    for idx, (subj, rel, obj, auth_txt, mutated_txt) in enumerate(minimal_rejections):
        ac = AtomicClaim(
            claim_id=f"c_{idx}",
            subject=subj,
            relation=rel,
            obj=obj,
            text=auth_txt,
            evidence_ids=("doc_1",),
            confidence=0.9,
        )
        auth_cl = extract_typed_claim(auth_txt, topic=subj, explicit_polarity=True)
        out_cl = extract_typed_claim(mutated_txt, topic=subj)
        # Direct matcher (on single-clause) + full ResponseVerifier path (handles multi-clause)
        if " and " not in mutated_txt:
            ok_dir, _ = _matches_authorized_claim(
                out_cl, [(ac, auth_cl)], allowed_evidence_ids={"doc_1"}, topic=subj
            )
            assert not ok_dir, f"Direct matcher must reject: {auth_txt!r} vs {mutated_txt!r}"
        plan = planner.content_planner.build_plan(
            topic=subj, claims=[ac], output_format=OutputFormat.PROSE
        )
        _txt, rep = verifier.verify(mutated_txt, plan, auto_repair=False)
        assert not rep.passed, f"ResponseVerifier must reject: {mutated_txt!r}"
        assert rep.unsupported_claims

    # Licensed paraphrases & SI unit conversion accepted cleanly
    paraphrases = [
        ("beam", "length", "1 m", "Beam length is 1 m.", "Beam length is 100 cm."),
        (
            "sensor",
            "located_in",
            "chamber",
            "Sensor is in the chamber.",
            "Sensor is inside the chamber.",
        ),
    ]
    for subj, rel, obj, auth_txt, para_txt in paraphrases:
        ac = AtomicClaim(
            claim_id="p_ok",
            subject=subj,
            relation=rel,
            obj=obj,
            text=auth_txt,
            evidence_ids=("doc_p",),
            confidence=0.92,
        )
        plan = planner.content_planner.build_plan(
            topic=subj, claims=[ac], output_format=OutputFormat.PROSE
        )
        _txt, rep = verifier.verify(para_txt, plan, auto_repair=False)
        assert rep.passed, f"Licensed paraphrase rejected: {para_txt!r} ({rep})"


def test_fr02_formats_json_repair_headings_rewrite_and_swapped_clauses() -> None:
    """Swapped multi-clause values, JSON source_ids/claims repair, tables, headings & style rewrites."""
    planner = ResponsePlanner()
    verifier = ResponseVerifier()
    claims = [
        AtomicClaim(
            claim_id="c_he",
            subject="Helium",
            relation="boils_at",
            obj="4.2 K",
            text="Helium boils at 4.2 K.",
            evidence_ids=("doc_he",),
        ),
        AtomicClaim(
            claim_id="c_ti",
            subject="Titanium",
            relation="melts_at",
            obj="1668 C",
            text="Titanium melts at 1668 C.",
            evidence_ids=("doc_ti",),
        ),
    ]

    # 1. Swapped values across two clauses MUST be rejected
    prose_plan = planner.content_planner.build_plan(
        topic="Cryogenics", claims=claims, output_format=OutputFormat.PROSE
    )
    swapped = "Helium boils at 1668 C and Titanium melts at 4.2 K."
    _t, s_rep = verifier.verify(swapped, prose_plan, auto_repair=False)
    assert not s_rep.passed
    assert s_rep.unsupported_claims

    # 2. JSON verification checks item source_ids and strips bad items on auto_repair=True
    json_plan = planner.content_planner.build_plan(
        topic="Cryogenics", claims=claims, output_format=OutputFormat.JSON
    )
    bad_json = json.dumps(
        {
            "topic": "Cryogenics",
            "evidence_ids": ["doc_he", "doc_ti"],
            "claims": [
                {
                    "id": "c_he",
                    "statement": "Helium boils at 4.2 K.",
                    "polarity": True,
                    "invented": False,
                    "evidence_ids": ["doc_he"],
                },
                {
                    "id": "c_fake_src",
                    "statement": "Titanium melts at 1668 C.",
                    "polarity": True,
                    "invented": False,
                    "evidence_ids": ["doc_forged"],
                },
                {
                    "id": "c_bad_pred",
                    "statement": "Helium requires 4.2 K.",
                    "polarity": True,
                    "invented": False,
                    "evidence_ids": ["doc_he"],
                },
            ],
        }
    )
    _jt, j_unrep = verifier.verify(bad_json, json_plan, auto_repair=False)
    assert not j_unrep.passed
    repaired_j, j_rep = verifier.verify(bad_json, json_plan, auto_repair=True)
    assert j_rep.repaired is True
    assert j_rep.passed is True
    parsed_repaired = json.loads(repaired_j)
    assert len(parsed_repaired["claims"]) == 1
    assert parsed_repaired["claims"][0]["id"] == "c_he"

    # 3. Markdown TABLE & heading mutation rejection + formal style generation parity
    tbl_plan = planner.content_planner.build_plan(
        topic="Cryogenics", claims=claims, output_format=OutputFormat.TABLE
    )
    bad_tbl = (
        "| Subject | Relation | Statement / Detail | Evidence |\n"
        "| --- | --- | --- | --- |\n"
        "| Helium | boils | Helium requires 4.2 K. | doc_he |\n"
        "| Titanium | melts | Titanium melts at 1668 C. | doc_ti |"
    )
    rep_t, t_rep = verifier.verify(bad_tbl, tbl_plan, auto_repair=True)
    assert t_rep.unsupported_claims
    assert "requires" not in rep_t
    assert "Titanium melts at 1668 C." in rep_t

    bad_head = "### Helium requires 4.2 K\nHelium boils at 4.2 K."
    rep_h, h_rep = verifier.verify(bad_head, prose_plan, auto_repair=True)
    assert h_rep.unsupported_claims
    assert "requires" not in rep_h
    assert "Helium boils at 4.2 K." in rep_h

    formal_out = planner.generate(
        topic="Cryogenics", claims=claims, style="formal", output_format=OutputFormat.PROSE
    )
    assert formal_out.verification.passed is True
    assert formal_out.verification.claim_precision == 1.0
