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


def test_reading_curriculum_rejects_noisy_fragments_and_preserves_silent_e() -> None:
    """Extraction filters contraction fragments/determiner stubs and preserves silent-e verbs."""
    from hbllm.hcir.language.english.morphology import EnglishMorphology
    from hbllm.hcir.language.reading_curriculum import extract_propositions_from_text

    analyzer = EnglishMorphology()
    assert analyzer.analyze("determined").lemma == "determine"

    noisy = (
        "I've been able to help. "
        "The causes earth. "
        "Only one is located on earth. "
        "Water vapor determined radiation."
    )
    props = extract_propositions_from_text(noisy, include_extended=True)
    subjects = {p.subject for p in props}
    objects = {p.obj for p in props}
    relations = {p.relation for p in props}
    assert "i_ve" not in subjects and "i_ve" not in objects
    assert "the" not in subjects and "the" not in objects
    assert "only_one" not in subjects and "only_one" not in objects
    assert "determin" not in relations


def test_dialogue_answers_natural_questions_from_ingested_span_store() -> None:
    """Open natural questions fall back to grounded out-of-core span retrieval with citations."""
    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="hf_span_qa",
            tenant_id="tenant_qa",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        records = [
            {
                "id": "heliopause_telemetry",
                "text": (
                    "During deep-space cruise operations in August 2012, the spacecraft measured "
                    "a sharp density jump at roughly 121 astronomical units beyond the heliosphere."
                ),
            }
        ]
        config = HFDatasetConfig(
            dataset_name="synthetic/telemetry",
            id_field="id",
            max_docs=5,
            world_id="hf_span_qa",
            tenant_id="tenant_qa",
        )
        HFHCIRTrainer().train(config, record_source=records, system=sys_obj)

        turn = sys_obj.process_dialogue(
            "At what distance in astronomical units beyond the heliosphere did the spacecraft measure a sharp density jump?"
        )
        assert turn.is_success is True
        assert turn.epistemic_state is not None
        assert turn.epistemic_state.provenance == "out_of_core_span_store"
        assert "121 astronomical units" in turn.response_text
        assert "[Source:" in turn.response_text
    finally:
        sys_obj.close()


def test_hf_trainer_fictional_modality_blocks_world_facts_and_executable_skills() -> None:
    """Fiction datasets learn linguistic constructions only; zero world beliefs or executable skills."""
    from hbllm.hcir.graph import HCIRNodeType

    sys_obj = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="hf_fiction_test",
            tenant_id="tenant_fiction",
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        records = [
            {
                "id": "novel_ch1",
                "text": (
                    "Dragons breathe fire across the northern valley. "
                    "To summon a storm, trace a silver circle and speak three runes. "
                    "Alchemy turns lead into gold."
                ),
            }
        ]
        config = HFDatasetConfig(
            dataset_name="synthetic/fantasy_novel",
            id_field="id",
            max_docs=5,
            world_id="hf_fiction_test",
            tenant_id="tenant_fiction",
            epistemic_modality="fictional",
        )
        stats = HFHCIRTrainer().train(config, record_source=records, system=sys_obj)

        assert stats.docs_ingested == 1
        assert stats.spans_indexed >= 1
        persistent = sys_obj.tiered_workspace.persistent.graph
        assert persistent.nodes_by_type(HCIRNodeType.BELIEF) == []
        assert persistent.nodes_by_type(HCIRNodeType.SKILL) == []
    finally:
        sys_obj.close()
