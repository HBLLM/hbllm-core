"""Unit tests for Work Package D1 — Support-Calibrated Verified Evidence Retrieval (LICC-025)."""

from __future__ import annotations

import pytest

from hbllm.hcir.language.core.epistemic_policy import TruthState
from hbllm.hcir.language.core.evidence_retrieval import (
    SupportPolarity,
    VerifiedEvidenceRetriever,
    compute_retrieval_metrics,
)
from hbllm.hcir.stores import HybridSpanIndex, InMemorySpanStore, ingest_text
from hbllm.hcir.stores.span_store import ApprovalStatus
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def _ingest_doc(
    store: InMemorySpanStore,
    *,
    tenant_id: str,
    doc_id: str,
    text: str,
    project_id: str = "default",
    collection_id: str = "default",
    effective_from: str | None = None,
    doc_metadata: dict[str, object] | None = None,
) -> None:
    ingest_text(
        store,
        text,
        tenant_id=tenant_id,
        doc_id=doc_id,
        project_id=project_id,
        collection_id=collection_id,
        effective_from=effective_from,
        doc_metadata=doc_metadata,
        target_span_bytes=512,
        min_span_bytes=32,
        overlap_bytes=0,
    )


def test_distractor_rejected_vs_true_support() -> None:
    """Keyword-overlapping distractor (aluminum vs titanium) must not yield false support."""
    store = InMemorySpanStore()
    idx = HybridSpanIndex(use_native=True)
    _ingest_doc(
        store,
        tenant_id="t1",
        doc_id="metals_doc",
        text=(
            "The melting point of aluminum is 660 C under atmospheric pressure. "
            "Aluminum is lightweight and widely used in aerospace."
        ),
    )

    retriever = VerifiedEvidenceRetriever(span_store=store, hybrid_index=idx)
    bundle = retriever.retrieve("What is the melting point of titanium?", tenant_id="t1")
    assert bundle.is_known is False
    assert bundle.supporting_hits == ()
    assert bundle.calibrated_confidence <= 0.25
    assert bundle.rejected_distractors
    assert bundle.rejected_distractors[0].polarity in (
        SupportPolarity.IRRELEVANT,
        SupportPolarity.INSUFFICIENT,
    )

    metrics = compute_retrieval_metrics(bundle, expected_answerable=False, k=5)
    assert metrics["calibrated_abstention"] == 1.0

    # Now ingest actual titanium passage -> verified support with exact citation
    _ingest_doc(
        store,
        tenant_id="t1",
        doc_id="titanium_doc",
        text="The melting point of titanium is 1668 C in vacuum metallurgy.",
    )
    bundle2 = retriever.retrieve("What is the melting point of titanium?", tenant_id="t1")
    assert bundle2.is_known is True
    assert len(bundle2.supporting_hits) == 1
    assert bundle2.supporting_hits[0].doc_id == "titanium_doc"
    assert "[Source: titanium_doc (" in bundle2.supporting_hits[0].citation
    assert bundle2.calibrated_confidence > 0.65

    metrics2 = compute_retrieval_metrics(
        bundle2, relevant_doc_ids=["titanium_doc"], expected_answerable=True, k=5
    )
    assert metrics2["recall@5"] == 1.0
    assert metrics2["mrr"] == 1.0
    assert metrics2["calibrated_abstention"] == 1.0


def test_contradiction_detected_and_not_stamped_known() -> None:
    """Conflicting factual claims across sources must trigger contradiction & downgrade confidence."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="d1_conflict_world",
            tenant_id="t_conflict",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        store = sys_obj.services.span_store
        assert store is not None
        _ingest_doc(
            store,
            tenant_id="t_conflict",
            doc_id="policy_a",
            text="The default gateway timeout is 30 seconds for RPC calls.",
        )
        _ingest_doc(
            store,
            tenant_id="t_conflict",
            doc_id="policy_b",
            text="The default gateway timeout is 90 seconds for RPC calls.",
        )
        turn = sys_obj.process_dialogue("What is the default gateway timeout?")
        assert turn.is_success is True
        assert turn.epistemic_state is not None
        assert turn.epistemic_state.is_known is False
        assert turn.epistemic_state.truth_state == TruthState.CONFLICTED
        assert turn.epistemic_state.confidence <= 0.40
        assert "conflicting evidence" in turn.response_text.lower()
        assert (
            "[Source: policy_a" in turn.response_text or "[Source: policy_b" in turn.response_text
        )
    finally:
        sys_obj.close()


def test_acl_tenant_freshness_superseded_and_session_isolation() -> None:
    """Enforce tenant isolation, authorized_project_ids, principal/session ACL, and superseded lifecycle."""
    store = InMemorySpanStore()
    idx = HybridSpanIndex(use_native=False)

    _ingest_doc(
        store,
        tenant_id="tenant_a",
        doc_id="secret_doc",
        text="Project Apollo uses cryptographic vault keys.",
        project_id="proj_secret",
    )
    _ingest_doc(
        store,
        tenant_id="tenant_a",
        doc_id="alice_only_doc",
        text="Alice rotated the vault keys yesterday.",
        project_id="proj_pub",
        doc_metadata={"allowed_principals": ["alice"], "session_id": "sess_alice"},
    )
    _ingest_doc(
        store,
        tenant_id="tenant_a",
        doc_id="spec_v1",
        text="Rotation cadence for vault keys is 180 days.",
        project_id="proj_pub",
        effective_from="2020-01-01",
    )
    store.update_document_governance("tenant_a", "spec_v1", approval_status=ApprovalStatus.APPROVED)
    store.update_document_governance(
        "tenant_a", "spec_v1", approval_status=ApprovalStatus.SUPERSEDED
    )
    _ingest_doc(
        store,
        tenant_id="tenant_a",
        doc_id="spec_v2",
        text="Rotation cadence for vault keys is 30 days.",
        project_id="proj_pub",
        effective_from="2026-11-01",
    )
    _ingest_doc(
        store,
        tenant_id="tenant_b",
        doc_id="other_tenant_doc",
        text="Tenant B vault keys use hardware HSMs.",
        project_id="proj_pub",
    )

    retriever = VerifiedEvidenceRetriever(span_store=store, hybrid_index=idx)

    # Bob in proj_pub cannot read secret_doc, alice_only_doc, spec_v1 (superseded), or tenant_b
    bob_bundle = retriever.retrieve(
        "What is the rotation cadence for vault keys?",
        tenant_id="tenant_a",
        authorized_project_ids=["proj_pub"],
        principal_id="bob",
        session_id="sess_bob",
    )
    assert bob_bundle.is_known is True
    assert {h.doc_id for h in bob_bundle.supporting_hits} == {"spec_v2"}
    assert "30 days" in bob_bundle.synthesized_answer

    # Unauthorized query for proj_secret
    sec_bundle = retriever.retrieve(
        "What does Project Apollo use?",
        tenant_id="tenant_a",
        authorized_project_ids=["proj_pub"],
        principal_id="bob",
    )
    assert sec_bundle.is_known is False

    # Alice with matching session can read alice_only_doc
    alice_bundle = retriever.retrieve(
        "Who rotated the vault keys?",
        tenant_id="tenant_a",
        authorized_project_ids=["proj_pub"],
        principal_id="alice",
        session_id="sess_alice",
    )
    assert alice_bundle.is_known is True
    assert any(h.doc_id == "alice_only_doc" for h in alice_bundle.supporting_hits)


@pytest.mark.parametrize("use_native", [True, False])
def test_sinhala_and_tamil_unicode_retrieval_parity(use_native: bool) -> None:
    """Both Rust and Python HybridSpanIndex retrieve Sinhala and Tamil spans natively."""
    store = InMemorySpanStore()
    idx = HybridSpanIndex(use_native=use_native)
    _ingest_doc(
        store,
        tenant_id="t_ml",
        doc_id="si_doc",
        text="කොළඹ ශ්‍රී ලංකාවේ වාණිජ අගනුවර සහ විශාලතම නගරය වේ.",
    )
    _ingest_doc(
        store,
        tenant_id="t_ml",
        doc_id="ta_doc",
        text="சென்னை தமிழ்நாட்டின் தலைநகரம் மற்றும் முக்கிய துறைமுக நகரம் ஆகும்.",
    )

    retriever = VerifiedEvidenceRetriever(span_store=store, hybrid_index=idx)

    si_bundle = retriever.retrieve("කොළඹ අගනුවර මොකක්ද?", tenant_id="t_ml", language="si")
    assert si_bundle.is_known is True
    assert si_bundle.supporting_hits[0].doc_id == "si_doc"
    assert "[Source: si_doc (" in si_bundle.supporting_hits[0].citation

    ta_bundle = retriever.retrieve("சென்னை தலைநகரம் என்ன?", tenant_id="t_ml", language="ta")
    assert ta_bundle.is_known is True
    assert ta_bundle.supporting_hits[0].doc_id == "ta_doc"
    assert "[Source: ta_doc (" in ta_bundle.supporting_hits[0].citation


def test_duplicate_collapse_quote_vs_answer_and_coverage_disclosure() -> None:
    """Collapse duplicate hits, separate verbatim quotes, and disclose bounded coverage."""
    store = InMemorySpanStore()
    idx = HybridSpanIndex(use_native=False)
    for i in range(4):
        _ingest_doc(
            store,
            tenant_id="t_dup",
            doc_id=f"dup_{i}",
            text="Helium boils at 4.2 K under standard pressure.",
        )

    retriever = VerifiedEvidenceRetriever(
        span_store=store, hybrid_index=idx, max_lazy_index_spans=100
    )
    quote_bundle = retriever.retrieve(
        "At what temperature does helium boil?",
        tenant_id="t_dup",
        quote_only=True,
    )
    assert quote_bundle.is_known is True
    # Identical sentence across 4 spans collapses into 1 unique support entry
    assert len(quote_bundle.supporting_hits) == 1
    assert quote_bundle.supporting_hits[0].duplicate_count == 4
    assert quote_bundle.verbatim_quotes[0].startswith('"Helium boils at 4.2 K')
    assert quote_bundle.coverage.complete is True

    # Bounded index limit smaller than eligible spans discloses incomplete coverage explicitly
    bounded_idx = HybridSpanIndex(use_native=False)
    bounded_ret = VerifiedEvidenceRetriever(
        span_store=store, hybrid_index=bounded_idx, max_lazy_index_spans=2
    )
    bounded_bundle = bounded_ret.retrieve(
        "At what temperature does helium boil?",
        tenant_id="t_dup",
    )
    assert bounded_bundle.coverage.complete is False
    assert "Bounded span index coverage: indexed 2 of 4" in bounded_bundle.coverage.truncated_reason
