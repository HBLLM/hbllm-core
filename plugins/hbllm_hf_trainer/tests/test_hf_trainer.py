"""Hermetic unit & persistence tests for the Pure-HCIR Hugging Face trainer plugin."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_hf_trainer import (
    DEFAULT_CURRICULUM_PRESETS,
    HF_DATASET_PRESETS,
    HFDatasetConfig,
    HFHCIRTrainer,
    config_from_preset,
    run_hf_training,
)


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


def test_hf_presets_and_multi_dataset_curriculum_adapters(tmp_path: Path, monkeypatch: Any) -> None:
    """Preset configs and OpenStax/SciQ/GSM8K/Wikipedia/MATH adapters run hermetically."""
    iso_home = tmp_path / "home"
    iso_home.mkdir()
    monkeypatch.setenv("HOME", str(iso_home))
    for name in DEFAULT_CURRICULUM_PRESETS:
        assert name in HF_DATASET_PRESETS
        cfg = config_from_preset(name, max_docs=5)
        assert cfg.max_docs == 5

    openstax_rows = [
        {
            "book_title": "College Physics",
            "language": "en",
            "chapters": [
                {
                    "title": "Capacitance",
                    "abstract": "A capacitor is a passive component that stores electric energy.",
                    "sections": [
                        {
                            "title": "Dielectrics",
                            "paragraphs": [
                                {
                                    "text": "A dielectric is an electrical insulator that increases capacitance."
                                }
                            ],
                        }
                    ],
                }
            ],
        },
        {
            # Non-English book must be filtered by language_filter="en"
            "book_title": "Fisica Universitaria",
            "language": "es",
            "chapters": [{"title": "Optica", "abstract": "La luz es una onda electromagnetica."}],
        },
    ]
    sciq_rows = [
        {
            "question": "What process converts sunlight into chemical energy in plants?",
            "correct_answer": "photosynthesis",
            "support": "Photosynthesis is a metabolic process. Chlorophyll enables light absorption.",
        }
    ]
    gsm8k_rows = [
        {
            "question": "A car travels 60 miles per hour for 3 hours. How far does it travel?",
            "answer": "Distance = 60 * 3 = <<60*3=180>>180 miles.\n#### 180",
        }
    ]
    wiki_rows = [
        {
            "id": "wiki_42",
            "title": "Electron",
            "text": "An electron is a subatomic particle with negative electric charge.",
        }
    ]

    cfgs = [
        config_from_preset("openstax_books", world_id="curr_test", tenant_id="t_curr", max_docs=5),
        config_from_preset("sciq", world_id="curr_test", tenant_id="t_curr", max_docs=5),
        config_from_preset("gsm8k", world_id="curr_test", tenant_id="t_curr", max_docs=5),
        config_from_preset(
            "wikipedia_simple", world_id="curr_test", tenant_id="t_curr", max_docs=5
        ),
    ]
    report = HFHCIRTrainer().train_curriculum(
        cfgs,
        record_sources=[openstax_rows, sciq_rows, gsm8k_rows, wiki_rows],
    )
    assert (
        report.total_docs_ingested == 5
    )  # 2 openstax sections (es filtered) + 1 sciq + 1 gsm8k + 1 wiki
    assert report.total_spans_indexed >= 5
    assert report.total_propositions_committed >= 3
    assert report.total_concepts_created >= 4


def test_openstax_singular_paragraph_and_datasets_server_pagination(monkeypatch: Any) -> None:
    """OpenStax singular 'paragraph' schema and mocked datasets-server pagination work."""
    from plugins.hbllm_hf_trainer.presets import adapt_hf_row
    from plugins.hbllm_hf_trainer.trainer import _iter_datasets_server_rows

    book_row = {
        "book_title": "Organic Chemistry",
        "language": "en",
        "chapters": [
            {
                "title": "Structure and Bonding",
                "sections": [
                    {"title": "Atoms", "paragraph": "Carbon forms four covalent bonds."},
                    {"title": "Orbitals", "paragraph": "Atomic orbitals hold electrons."},
                    {"title": "Bonds", "paragraph": "Sigma bonds align along the axis."},
                ],
            }
        ],
    }
    secs = list(
        adapt_hf_row(
            book_row,
            doc_prefix="ox",
            row_index=0,
            record_adapter="openstax_paragraphs",
            max_sections_per_doc=2,
        )
    )
    assert len(secs) == 2
    assert "Carbon forms four covalent bonds." in secs[0][1]

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict[str, Any]) -> None:
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            raise RuntimeError(f"HTTP {self.status_code}")

        def json(self) -> dict[str, Any]:
            return self._payload

    class _FakeClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.offsets: list[int] = []

        def __enter__(self) -> _FakeClient:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def get(self, _url: str, *, params: dict[str, Any]) -> _FakeResp:
            off = int(params["offset"])
            self.offsets.append(off)
            if off == 0:
                return _FakeResp(
                    200,
                    {"rows": [{"row": {"id": f"r{i}", "text": "body"}} for i in range(2)]},
                )
            return _FakeResp(200, {"rows": []})

    monkeypatch.setattr("plugins.hbllm_hf_trainer.trainer.httpx.Client", _FakeClient)
    cfg = HFDatasetConfig(dataset_name="org/ds", max_docs=5, streaming_backend="datasets_server")
    rows = list(_iter_datasets_server_rows(cfg, max_scan_rows=200))
    assert [r["id"] for r in rows] == ["r0", "r1"]


def test_parallel_hf_trainer_resume_disk_index_and_new_adapters(tmp_path: Path) -> None:
    """ParallelHFTrainer runs multi-worker extraction, disk-backed index, and clean resume."""
    from plugins.hbllm_hf_trainer import (
        FULL_WEB_CURRICULUM_PRESETS,
        ParallelHFTrainer,
    )
    from plugins.hbllm_hf_trainer.presets import adapt_hf_row

    for name in FULL_WEB_CURRICULUM_PRESETS:
        assert name in HF_DATASET_PRESETS

    arc_docs = list(
        adapt_hf_row(
            {
                "id": "arc1",
                "question": "Which organ pumps blood through the circulatory system?",
                "choices": {"label": ["A", "B"], "text": ["Liver", "Heart"]},
                "answerKey": "B",
            },
            doc_prefix="arc",
            row_index=0,
            record_adapter="arc",
        )
    )
    assert len(arc_docs) == 1 and "Heart" in arc_docs[0][1]

    pub_docs = list(
        adapt_hf_row(
            {
                "pubid": "p1",
                "question": "Does insulin lower blood glucose?",
                "context": {"contexts": ["Insulin facilitates cellular glucose uptake."]},
                "long_answer": "Insulin lowers blood glucose concentration effectively.",
            },
            doc_prefix="pub",
            row_index=0,
            record_adapter="pubmedqa",
        )
    )
    assert len(pub_docs) == 1 and "cellular glucose uptake" in pub_docs[0][1]

    mem_dir = tmp_path / "hf_brain"
    runner = ParallelHFTrainer(workers=2, chunk_docs=2, max_persistent_nodes=50_000)
    sciq_rows = [
        {
            "question": "What gas do plants absorb during photosynthesis?",
            "correct_answer": "carbon dioxide",
            "support": "Plants absorb carbon dioxide through stomata during photosynthesis.",
        },
        {
            "question": "What organelle conducts photosynthesis?",
            "correct_answer": "chloroplast",
            "support": "Chloroplasts convert light energy into chemical energy inside plant cells.",
        },
    ]
    report = runner.train_full(
        presets=("sciq", "arc_challenge"),
        world_id="parallel_test",
        tenant_id="t_par",
        memory_dir=mem_dir,
        record_sources=[
            sciq_rows,
            [
                {
                    "id": "arc_q1",
                    "question": "What force keeps planets orbiting the Sun?",
                    "choices": {"label": ["A", "B"], "text": ["Magnetism", "Gravity"]},
                    "answerKey": "B",
                }
            ],
        ],
    )
    assert report.total_docs_ingested == 3
    assert report.total_spans_indexed == 3
    assert (mem_dir / "spans.db").is_file()
    assert (mem_dir / "span_index.db").is_file()
    assert (mem_dir / "hf_seen_hashes.sqlite").is_file()
    assert (mem_dir / "hf_training_checkpoint.json").is_file()

    # Reopening on the same memory_dir skips already-completed presets cleanly.
    resumed = runner.train_full(
        presets=("sciq", "arc_challenge"),
        world_id="parallel_test",
        tenant_id="t_par",
        memory_dir=mem_dir,
        resume=True,
    )
    assert resumed.total_docs_ingested == 3
    assert all(s.completed and s.elapsed_ms == 0.0 for s in resumed.per_dataset)


def test_hardware_autotuning_gpu_batch_encoder_and_fts5_dense_roundtrip(tmp_path: Path) -> None:
    """Hardware profile auto-tunes resources and GPUBatchDenseEncoder persists binary dense_blob."""
    from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
    from plugins.hbllm_hf_trainer import (
        GPUBatchDenseEncoder,
        ParallelHFTrainer,
        detect_hardware_profile,
    )

    hw = detect_hardware_profile()
    assert hw.logical_cpus >= 1
    assert hw.total_ram_gb >= 1.0
    assert hw.gpu_backend in ("cuda", "mps", "cpu")
    assert hw.recommended_workers >= 1
    assert hw.recommended_chunk_docs >= 100
    assert hw.recommended_max_persistent_nodes >= 750_000

    enc = GPUBatchDenseEncoder(dim=64)
    vecs = enc.encode_spans_batch(
        [
            "Photosynthesis converts solar energy in chloroplasts.",
            "Mitochondria synthesize ATP during cellular respiration.",
        ]
    )
    assert len(vecs) == 2
    assert len(vecs[0]) == 64
    assert abs(sum(x * x for x in vecs[0]) - 1.0) < 1e-4

    mem_dir = tmp_path / "dense_brain"
    runner = ParallelHFTrainer(workers=2, chunk_docs=2, dense_mode="on")
    report = runner.train_full(
        presets=("sciq",),
        world_id="dense_test",
        tenant_id="t_dense",
        memory_dir=mem_dir,
        record_sources=[
            [
                {
                    "question": "Where does photosynthesis occur?",
                    "correct_answer": "chloroplast",
                    "support": "Photosynthesis occurs in chloroplasts using chlorophyll.",
                },
                {
                    "question": "What produces ATP?",
                    "correct_answer": "mitochondria",
                    "support": "Mitochondria generate ATP during aerobic respiration.",
                },
            ]
        ],
    )
    assert report.total_docs_ingested == 2

    reopened = HybridSpanIndex(
        disk_index_path=mem_dir / "span_index.db",
        dense_encoder=GPUBatchDenseEncoder(),
    )
    try:
        hits = reopened.query(tenant_id="t_dense", query_text="chlorophyll", top_k=2)
        assert hits
        assert hits[0].signals["dense"] > 0.0
    finally:
        reopened.close()


def test_rust_parallel_proposition_batch_extraction() -> None:
    """Rust `extract_propositions_batch` extracts structured triples without Python workers."""
    from plugins.hbllm_hf_trainer.parallel_trainer import _try_rust_batch_propositions

    docs = [
        (
            "d_bio",
            "A chloroplast is an organelle that conducts photosynthesis. Sunlight drives reactions.",
        ),
        ("d_cs", "Compilers require lexing. Enzymes such as amylase and catalase speed digestion."),
    ]
    props = _try_rust_batch_propositions(docs, include_extended=True)
    assert props is not None
    triples = {(p.source_file, p.subject, p.relation, p.obj) for p in props}
    assert ("d_bio", "chloroplast", "is_a", "organelle") in triples
    assert ("d_cs", "compilers", "requires", "lexing") in triples
    assert ("d_cs", "amylase", "is_a", "enzymes") in triples or (
        "d_cs",
        "amylase",
        "is_a",
        "enzyme",
    ) in triples


def test_gpu_batch_encoder_mocked_torch_fallback(monkeypatch: Any) -> None:
    """When torch is mocked (CI without real torch), GPUBatchDenseEncoder falls back deterministically."""
    import sys
    from unittest.mock import MagicMock

    from plugins.hbllm_hf_trainer import GPUBatchDenseEncoder, detect_hardware_profile

    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    hw = detect_hardware_profile()
    assert hw.gpu_backend == "cpu"

    enc = GPUBatchDenseEncoder(dim=64)
    vecs = enc.encode_spans_batch(
        [
            "Photosynthesis converts solar energy in chloroplasts.",
            "Mitochondria synthesize ATP during cellular respiration.",
        ]
    )
    assert len(vecs) == 2
    assert len(vecs[0]) == 64
    assert abs(sum(x * x for x in vecs[0]) - 1.0) < 1e-4
