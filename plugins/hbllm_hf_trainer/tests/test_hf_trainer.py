"""Hermetic unit & persistence tests for the Pure-HCIR Hugging Face trainer plugin."""

from __future__ import annotations

from pathlib import Path

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_hf_trainer import HFDatasetConfig, HFHCIRTrainer, run_hf_training


def test_hf_trainer_filters_deduplicates_and_commits_propositions() -> None:
    """HFHCIRTrainer filters low scores, deduplicates text, indexes spans, and commits HCIR."""
    records = [
        {
            "doc_uid": "d1",
            "score": 4.8,
            "text": (
                "Photosynthesis is a biochemical process that converts sunlight into glucose. "
                "Chlorophyll requires magnesium and water to capture solar energy efficiently."
            ),
        },
        {
            # Duplicate normalized content -> must be skipped
            "doc_uid": "d1_dup",
            "score": 4.9,
            "text": (
                "Photosynthesis   is a biochemical process that converts sunlight into glucose.\n"
                "Chlorophyll requires magnesium and water to capture solar energy efficiently."
            ),
        },
        {
            # Low quality score -> must be filtered out
            "doc_uid": "d_low",
            "score": 1.2,
            "text": "Spam advertisement text is noise and causes garbage propositions.",
        },
        {
            "doc_uid": "d2",
            "score": 4.5,
            "text": (
                "Mitochondria is an organelle that produces cellular energy. "
                "Cellular respiration requires oxygen and glucose to generate ATP."
            ),
        },
    ]

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="hf_test_mem",
            tenant_id="tenant_hf",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        config = HFDatasetConfig(
            dataset_name="synthetic/science",
            id_field="doc_uid",
            min_score_field="score",
            min_score=4.0,
            max_docs=10,
            world_id="hf_test_mem",
            tenant_id="tenant_hf",
        )
        stats = HFHCIRTrainer().train(config, record_source=records, system=sys_obj)

        assert stats.docs_ingested == 2
        assert stats.spans_indexed >= 2
        assert stats.sentences_scanned >= 4
        assert stats.propositions_committed > 0
        assert stats.concepts_created > 0
        assert sys_obj.tiered_workspace.persistent.graph.node_count > 0

        docs = sys_obj.services.span_store.list_all_documents()
        assert ("tenant_hf", "d1") in docs
        assert ("tenant_hf", "d2") in docs
        assert ("tenant_hf", "d1_dup") not in docs
        assert ("tenant_hf", "d_low") not in docs
    finally:
        sys_obj.close()


def test_hf_trainer_persists_across_fresh_reboot(tmp_path: Path) -> None:
    """Knowledge ingested by HFHCIRTrainer reloads cleanly on a fresh CognitiveSystem boot."""
    mem_dir = tmp_path / "hf_world"
    records = [
        {
            "id": "bio_1",
            "text": (
                "An enzyme is a biological catalyst that speeds up chemical reactions. "
                "Catalase breaks down hydrogen peroxide and prevents cellular damage."
            ),
        }
    ]
    config = HFDatasetConfig(
        dataset_name="synthetic/biology",
        id_field="id",
        max_docs=10,
        world_id="hf_persist",
        tenant_id="tenant_persist",
        memory_dir=mem_dir,
    )
    stats = run_hf_training(config, record_source=records)
    assert stats.docs_ingested == 1
    assert stats.concepts_created > 0

    reloaded = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="hf_persist",
            tenant_id="tenant_persist",
            memory_dir=mem_dir,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        assert reloaded.tiered_workspace.persistent.graph.node_count > 0
        assert len(reloaded.services.span_store.list_document_spans("tenant_persist", "bio_1")) == 1
    finally:
        reloaded.close()
