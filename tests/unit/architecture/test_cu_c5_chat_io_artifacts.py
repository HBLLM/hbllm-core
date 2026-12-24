"""Adversarial regression suite for Package C5 (Chat, Large I/O, Multimodal, Proofs, Artifacts & Docs)."""

from __future__ import annotations

import io
import zipfile
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.language.core.response_planner import typed_conclusions_to_response_plan
from hbllm.hcir.personalization import PersonalizationProfile, PersonalizationService
from hbllm.hcir.planning.output_compiler import (
    ArtifactFormat,
    ArtifactUnitSpec,
    DeterministicArtifactSynthesizer,
    SynthesisContext,
)
from hbllm.hcir.reasoning.operators.base import (
    CanonicalConclusionIdentity,
    ConclusionKind,
    EpistemicTruthValue,
    TypedConclusion,
)
from hbllm.hcir.stores import InMemorySpanStore
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving import api as api_mod
from hbllm.serving.document_extractors import (
    extract_docx_bytes,
    extract_epub_bytes,
    extract_xlsx_bytes,
)
from hbllm.serving.large_io_service import LargeIOService
from hbllm.serving.studio.multimodal import (
    MultimodalDialogueRequest,
    multimodal_dialogue_endpoint,
)


@pytest.mark.asyncio
async def test_c5_cu002_mm025_dual_input_rejected_and_readonly_multimodal() -> None:
    req = SimpleNamespace(state=SimpleNamespace(tenant_id="t_mm", user_id="alice"))
    body = MultimodalDialogueRequest(text="hello", wav_b64="UklGRg==", scene_id="s1", language="si")
    with pytest.raises(HTTPException) as exc:
        await multimodal_dialogue_endpoint(req, body)  # type: ignore[arg-type]
    assert exc.value.status_code == 400
    assert "dual input" in str(exc.value.detail).lower()

    ws = HCIRWorkspaceState()
    rt = MultimodalDialogueRuntime(workspace=ws)
    assert_turn = rt.process_text(
        "The pump pressure is 12 bar.",
        tenant_id="t_mm",
        scene_id="s1",
        language="en",
        read_only=True,
    )
    assert assert_turn.epistemic_status == "attributed"
    assert assert_turn.confidence_kind == "attributed_claim"
    assert assert_turn.confidence != 0.92
    assert assert_turn.is_known is False
    assert len(ws.graph.nodes) == 0

    cmd_turn = rt.process_text(
        "verify pressure sensor",
        tenant_id="t_mm",
        scene_id="s1",
        language="en",
        read_only=True,
    )
    assert cmd_turn.proposal_only is True
    assert cmd_turn.epistemic_status == "proposed"
    assert cmd_turn.confidence != 0.94
    assert len(ws.graph.nodes) == 0


@pytest.mark.asyncio
async def test_c5_cu003_terminal_turn_states_do_not_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_system = SimpleNamespace(
        process_dialogue=lambda text, **kw: SimpleNamespace(
            is_success=False,
            response_text="Approval required before actuating valve.",
            confidence=0.8,
            pending_intervention=True,
            intervention_id="intv_42",
            turn_status="pending_intervention",
            error_type="",
        )
    )
    monkeypatch.setitem(api_mod._state, "cognitive_system", fake_system)
    res = await api_mod._try_pure_hcir_chat_result("t1", "open valve", session_id="s1")
    assert res is not None
    text, conf, intv_id, pending, status = res
    assert "Approval required" in text
    assert conf == 0.8
    assert intv_id == "intv_42"
    assert pending is True
    assert status == "pending_intervention"

    fake_denied = SimpleNamespace(
        process_dialogue=lambda text, **kw: SimpleNamespace(
            is_success=False,
            response_text="Action denied by policy.",
            confidence=None,
            pending_intervention=False,
            intervention_id=None,
            turn_status="denied",
            error_type="denied",
        )
    )
    monkeypatch.setitem(api_mod._state, "cognitive_system", fake_denied)
    res2 = await api_mod._try_pure_hcir_chat_result("t1", "delete all", session_id="s1")
    assert res2 is not None
    assert res2[4] == "denied"


@pytest.mark.asyncio
async def test_c5_cu005_large_io_full_sha_and_readonly_ephemeral() -> None:
    store = InMemorySpanStore()
    lio = LargeIOService(span_store=store)
    shared_prefix = "Alpha fact. " * 220  # > 2048 chars
    text_a = shared_prefix + "Suffix ONE value=11.\n\nQuestion: what is the suffix value?"
    text_b = shared_prefix + "Suffix TWO value=22.\n\nQuestion: what is the suffix value?"

    res_a = await lio.process_large_turn(
        tenant_id="t_lio",
        text=text_a,
        session_id="s1",
        principal_id="alice",
        read_only=True,
    )
    res_b = await lio.process_large_turn(
        tenant_id="t_lio",
        text=text_b,
        session_id="s1",
        principal_id="alice",
        read_only=True,
    )
    assert res_a["doc_id"] != res_b["doc_id"]
    assert res_a["content_sha256"] != res_b["content_sha256"]
    assert res_a["persisted"] is False
    assert res_a["principal_id"] == "alice"
    assert store.list_documents("t_lio") == []


def test_c5_cu012_response_plan_preserves_proofs_and_hypothesis_ungrounded() -> None:
    tc_fact = TypedConclusion(
        identity=CanonicalConclusionIdentity(
            subject="pump_1", predicate="flow_rate", object_value="2.5 L/min"
        ),
        kind=ConclusionKind.INFERENCE,
        truth_value=EpistemicTruthValue.TRUE,
        evidence_ids=("ev_1",),
        derivation_ids=("proof_99",),
        confidence=0.95,
    )
    tc_hyp = TypedConclusion(
        identity=CanonicalConclusionIdentity(
            subject="pump_1", predicate="will_fail", object_value="soon"
        ),
        kind=ConclusionKind.HYPOTHESIS,
        truth_value=EpistemicTruthValue.TRUE,
        evidence_ids=("ev_2",),
        derivation_ids=("deriv_2",),
        confidence=0.7,
    )
    plan = typed_conclusions_to_response_plan([tc_fact, tc_hyp])
    assert "proof_99" in plan.proof_ids
    assert "deriv_2" in plan.proof_ids
    assert plan.required_claims[0].grounded is True
    assert plan.required_claims[1].grounded is False


def test_c5_cu016_style_preserves_critical_qualifiers() -> None:
    prof = PersonalizationProfile(
        tenant_id="t1", user_id="alice", device_id="default", verbosity=0.1
    )
    text = (
        "Pump is running. Flow is steady. "
        "Warning: action cannot proceed without approval.\n\n[Grounded in: doc_1]"
    )
    out = PersonalizationService.apply_response_style(text, prof)
    assert "Warning: action cannot proceed without approval." in out
    assert "[Grounded in: doc_1]" in out


def test_c5_cu025_output_compiler_escapes_html() -> None:
    unit = ArtifactUnitSpec(
        unit_id='u1" onclick="evil()',
        ordinal=0,
        title="<script>alert(1)</script>",
        artifact_format=ArtifactFormat.HTML,
        spec_text="<img src=x onerror=alert(2)>",
        required_claims=("<b>ok</b> & 'quoted'",),
    )
    ctx = SynthesisContext(
        blueprint_id="bp_test",
        tenant_id="t1",
        unit=unit,
        contract_slice="",
        seam_tail="",
        evidence_brief="",
        upstream_exports={},
    )
    rendered = DeterministicArtifactSynthesizer()._synth_html(ctx)
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert 'data-artifact-status="scaffold"' in rendered
    assert "&lt;img src=x onerror=alert(2)&gt;" in rendered


def _build_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_c5_cu026_document_extractors_content_hash_xxe_traversal_and_xlsx_formula() -> None:
    epub_1 = _build_zip({"ch1.xhtml": b"<html><body><p>Version one</p></body></html>"})
    epub_2 = _build_zip({"ch1.xhtml": b"<html><body><p>Version two</p></body></html>"})
    d1 = extract_epub_bytes(epub_1, source_name="same.epub")
    d2 = extract_epub_bytes(epub_2, source_name="same.epub")
    assert d1.doc_id != d2.doc_id
    assert d1.metadata["content_sha256"] != d2.metadata["content_sha256"]

    xxe_docx = _build_zip(
        {
            "word/document.xml": (
                b'<!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
                b"<w:document><w:body><w:p><w:r><w:t>&xxe;</w:t></w:r></w:p></w:body></w:document>"
            )
        }
    )
    with pytest.raises(ValueError, match="DTD/entity"):
        extract_docx_bytes(xxe_docx, source_name="evil.docx")

    trav_epub = _build_zip({"../escape.xhtml": b"<p>hi</p>"})
    with pytest.raises(ValueError, match="traversal"):
        extract_epub_bytes(trav_epub, source_name="evil.epub")

    xlsx_formula = _build_zip(
        {
            "xl/worksheets/sheet1.xml": (
                b'<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                b"<sheetData>"
                b'<row r="1"><c r="A1"><v>2</v></c><c r="B1"><f>A1*3</f><v>6</v></c></row>'
                b"</sheetData></worksheet>"
            )
        }
    )
    doc_x = extract_xlsx_bytes(xlsx_formula, source_name="calc.xlsx")
    assert doc_x.metadata["formula_cells"] == 1
    assert doc_x.metadata["has_cached_formulas"] is True
    assert doc_x.metadata["formula_provenance"] == "cached_values_only"
    assert doc_x.metadata["formula_cell_refs"] == ["sheet1!B1"]
