"""Pure-HCIR Hugging Face streaming ingestion & curriculum consolidation plugin.

Streams clean educational/encyclopedic datasets (e.g. ``wikimedia/wikipedia``,
``HuggingFaceTB/cosmopedia``, ``HuggingFaceFW/fineweb-edu``) directly into
``OutOfCoreTrainingCorpus`` (``ISpanStore`` + ``HybridSpanIndex``) and commits
structured propositions into ``TieredWorkspace.persistent`` and ``LexicalOntologyStore``
with zero LLM calls, zero LoRA adapters, and zero neural weight updates.
"""

from __future__ import annotations

import argparse
import dataclasses
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.training.out_of_core_training import OutOfCoreTrainingCorpus
from plugins.hbllm_hf_trainer.dialogue_inducer import (
    DialogueConstructionInducer,
    DialogueInductionStats,
)
from plugins.hbllm_hf_trainer.presets import (
    CONVERSATIONAL_CURRICULUM_PRESETS,
    DEFAULT_CURRICULUM_PRESETS,
    HF_DATASET_PRESETS,
    adapt_hf_row,
)

_HF_DATASETS_SERVER_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_DS_SERVER_PAGE_SIZE = 100
_DS_SERVER_AUTO_MAX_DOCS = 2_500


@dataclass(frozen=True)
class HFDatasetConfig:
    """Configuration for streaming a Hugging Face dataset into Pure-HCIR memory."""

    dataset_name: str
    subset: str | None = None
    split: str = "train"
    text_field: str = "text"
    id_field: str | None = None
    title_field: str | None = None
    min_score_field: str | None = None
    min_score: float | None = None
    language_field: str | None = None
    language_filter: str | None = None
    record_adapter: str | None = None
    max_docs: int = 10_000
    max_sections_per_doc: int | None = None
    min_chars: int = 40
    max_chars: int = 200_000
    deduplicate: bool = True
    max_propositions: int = 50_000
    batch_size: int = 500
    audit_contradictions: bool = True
    world_id: str = "hf_knowledge"
    tenant_id: str = "default"
    epistemic_modality: str = "factual"
    memory_dir: str | Path | None = None
    postgres_dsn: str | None = None
    streaming: bool = True
    streaming_backend: str = "auto"
    start_offset: int = 0


@dataclass(frozen=True)
class HFTrainingStats:
    """Summary of a completed Pure-HCIR Hugging Face ingestion & consolidation run."""

    dataset_name: str
    docs_ingested: int
    spans_indexed: int
    sentences_scanned: int
    propositions_committed: int
    concepts_created: int
    world_id: str
    tenant_id: str


@dataclass(frozen=True)
class HFCurriculumReport:
    """Aggregate report across a multi-dataset Pure-HCIR Hugging Face curriculum."""

    world_id: str
    tenant_id: str
    total_docs_ingested: int
    total_spans_indexed: int
    total_sentences_scanned: int
    total_propositions_committed: int
    total_concepts_created: int
    elapsed_ms: float
    per_dataset: list[HFTrainingStats] = field(default_factory=list)


def config_from_preset(
    preset_name: str,
    **overrides: Any,
) -> HFDatasetConfig:
    """Build an ``HFDatasetConfig`` from a named preset in ``HF_DATASET_PRESETS``."""
    preset = HF_DATASET_PRESETS.get(preset_name)
    if preset is None:
        available = ", ".join(sorted(HF_DATASET_PRESETS))
        raise ValueError(f"Unknown HF dataset preset {preset_name!r}. Available: {available}")
    cfg = HFDatasetConfig(
        dataset_name=preset.dataset_name,
        subset=preset.subset,
        split=preset.split,
        text_field=preset.text_field,
        id_field=preset.id_field,
        title_field=preset.title_field,
        min_score_field=preset.min_score_field,
        min_score=preset.min_score,
        language_field=preset.language_field,
        language_filter=preset.language_filter,
        record_adapter=preset.record_adapter,
        epistemic_modality=preset.epistemic_modality,
    )
    clean_overrides = {k: v for k, v in overrides.items() if v is not None}
    return dataclasses.replace(cfg, **clean_overrides) if clean_overrides else cfg


def _extract_text(row: dict[str, Any], preferred_field: str) -> str:
    for key in (preferred_field, "text", "content", "article"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _passes_score_filter(
    row: dict[str, Any],
    *,
    score_field: str | None,
    min_score: float | None,
) -> bool:
    if not score_field or min_score is None:
        return True
    raw = row.get(score_field)
    if raw is None:
        return False
    try:
        return float(raw) >= float(min_score)
    except (TypeError, ValueError):
        return False


def _passes_language_filter(
    row: dict[str, Any],
    *,
    language_field: str | None,
    language_filter: str | None,
) -> bool:
    if not language_field or not language_filter:
        return True
    raw = row.get(language_field)
    if raw is None:
        return False
    return str(raw).strip().lower() == str(language_filter).strip().lower()


def _iter_datasets_server_rows(
    config: HFDatasetConfig,
    *,
    max_scan_rows: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Paginate rows over HF's Datasets Server REST API (<1s/page vs Parquet cold starts)."""
    offset = max(0, int(config.start_offset))
    scanned = 0
    scan_cap = max_scan_rows or max(config.max_docs * 12, 2_000)
    subset_param = config.subset or "default"

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        while scanned < scan_cap:
            page_len = min(_DS_SERVER_PAGE_SIZE, scan_cap - scanned)
            resp: httpx.Response | None = None
            for attempt in range(3):
                resp = client.get(
                    _HF_DATASETS_SERVER_ROWS_URL,
                    params={
                        "dataset": config.dataset_name,
                        "config": subset_param,
                        "split": config.split,
                        "offset": offset,
                        "length": page_len,
                    },
                )
                if resp.status_code not in (429, 500, 502, 503, 504):
                    break
                time.sleep(0.5 * (attempt + 1))
            if resp is None:
                break
            if resp.status_code >= 400:
                if scanned == 0:
                    resp.raise_for_status()
                break
            payload = resp.json()
            batch = payload.get("rows") or []
            if not batch:
                break
            for item in batch:
                row = item.get("row") if isinstance(item, dict) else None
                if isinstance(row, dict):
                    yield row
            scanned += len(batch)
            offset += len(batch)
            if len(batch) < page_len:
                break


def _iter_hf_datasets_rows(config: HFDatasetConfig) -> Iterator[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install 'datasets' (`pip install datasets`) to stream from Hugging Face Hub"
        ) from exc
    ds = load_dataset(
        config.dataset_name,
        config.subset,
        split=config.split,
        streaming=config.streaming,
    )
    start = max(0, int(config.start_offset))
    for idx, row in enumerate(ds):
        if idx < start:
            continue
        if isinstance(row, dict):
            yield row


class HFHCIRTrainer:
    """Deterministic CPU-only Hugging Face corpus trainer backed by HCIR."""

    def iter_raw_rows(
        self,
        config: HFDatasetConfig,
        *,
        record_source: Iterable[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield raw dataset row dicts using fast Datasets Server HTTP or ``datasets``."""
        if record_source is not None:
            for row in record_source:
                if isinstance(row, dict):
                    yield row
            return

        backend = config.streaming_backend
        use_ds_server = backend == "datasets_server" or (
            backend == "auto" and config.streaming and config.max_docs <= _DS_SERVER_AUTO_MAX_DOCS
        )
        if use_ds_server:
            yielded = 0
            try:
                for row in _iter_datasets_server_rows(config):
                    yielded += 1
                    yield row
                return
            except (httpx.HTTPError, ValueError):
                if backend == "datasets_server" or yielded > 0:
                    raise
        yield from _iter_hf_datasets_rows(config)

    def iter_records(
        self,
        config: HFDatasetConfig,
        *,
        record_source: Iterable[dict[str, Any]] | None = None,
    ) -> Iterator[tuple[str, str]]:
        """Yield filtered ``(doc_id, text)`` pairs from Hugging Face or an injected iterable."""
        prefix = config.dataset_name.replace("/", "_")
        for idx, row in enumerate(self.iter_raw_rows(config, record_source=record_source)):
            if not _passes_score_filter(
                row,
                score_field=config.min_score_field,
                min_score=config.min_score,
            ):
                continue
            if not _passes_language_filter(
                row,
                language_field=config.language_field,
                language_filter=config.language_filter,
            ):
                continue
            yield from adapt_hf_row(
                row,
                doc_prefix=prefix,
                row_index=idx,
                text_field=config.text_field,
                id_field=config.id_field,
                title_field=config.title_field,
                record_adapter=config.record_adapter,
                max_sections_per_doc=config.max_sections_per_doc,
            )

    def _boot_system(self, config: HFDatasetConfig) -> Any:
        cfg_kwargs: dict[str, Any] = {
            "world_id": config.world_id,
            "tenant_id": config.tenant_id,
            "enable_grounding": False,
            "enable_brain_llm": False,
            "enable_logging": False,
            "postgres_dsn": config.postgres_dsn,
        }
        if config.memory_dir == ":memory:":
            cfg_kwargs["memory_dir"] = None
        elif config.memory_dir is not None:
            cfg_kwargs["memory_dir"] = config.memory_dir
            cfg_kwargs["max_events_per_store"] = 25_000
            cfg_kwargs["sqlite_synchronous_full"] = False
        return build_cognitive_system(CognitiveSystemConfig(**cfg_kwargs))

    def train(
        self,
        config: HFDatasetConfig,
        *,
        record_source: Iterable[dict[str, Any]] | None = None,
        system: Any | None = None,
        resume_hashes: set[str] | None = None,
    ) -> HFTrainingStats:
        """Stream dataset records into out-of-core spans and consolidate HCIR knowledge."""
        owns_system = system is None
        sys_obj = self._boot_system(config) if system is None else system

        try:
            corpus = OutOfCoreTrainingCorpus.from_cognitive_system(
                sys_obj,
                tenant_id=config.tenant_id,
            )
            ingest_summary = corpus.ingest_stream_records(
                self.iter_records(config, record_source=record_source),
                max_docs=config.max_docs,
                min_chars=config.min_chars,
                max_chars=config.max_chars,
                deduplicate=config.deduplicate,
            )
            curriculum_stats = corpus.consolidate_curriculum_to_hcir(
                ontology_store=getattr(sys_obj.services, "ontology_store", None),
                grant=sys_obj.tiered_workspace.system_grant,
                max_propositions=config.max_propositions,
                batch_size=config.batch_size,
                resume_hashes=resume_hashes,
                audit_contradictions=config.audit_contradictions,
                epistemic_modality=config.epistemic_modality,
            )
            total_props = (
                curriculum_stats.taxonomic_extracted
                + curriculum_stats.causal_extracted
                + curriculum_stats.dependency_extracted
                + curriculum_stats.relational_extracted
            )
            return HFTrainingStats(
                dataset_name=config.dataset_name,
                docs_ingested=ingest_summary.docs_ingested,
                spans_indexed=ingest_summary.spans_indexed,
                sentences_scanned=curriculum_stats.sentences_scanned,
                propositions_committed=total_props,
                concepts_created=curriculum_stats.nodes_committed,
                world_id=config.world_id,
                tenant_id=config.tenant_id,
            )
        finally:
            if owns_system:
                sys_obj.close()

    def train_curriculum(
        self,
        configs: Sequence[HFDatasetConfig],
        *,
        system: Any | None = None,
        record_sources: Iterable[Iterable[dict[str, Any]] | None] | None = None,
        on_dataset_done: Callable[[HFTrainingStats], None] | None = None,
    ) -> HFCurriculumReport:
        """Sequentially stream multiple HF datasets into one unified HCIR world."""
        if not configs:
            raise ValueError("train_curriculum requires at least one HFDatasetConfig")
        t0 = time.perf_counter()
        owns_system = system is None
        first_cfg = configs[0]
        sys_obj = self._boot_system(first_cfg) if system is None else system
        sources = list(record_sources) if record_sources is not None else [None] * len(configs)
        per_dataset: list[HFTrainingStats] = []
        resume_hashes: set[str] = set()
        try:
            for cfg, src in zip(configs, sources):
                stats = self.train(
                    cfg,
                    record_source=src,
                    system=sys_obj,
                    resume_hashes=resume_hashes,
                )
                per_dataset.append(stats)
                if on_dataset_done is not None:
                    on_dataset_done(stats)
            return HFCurriculumReport(
                world_id=first_cfg.world_id,
                tenant_id=first_cfg.tenant_id,
                total_docs_ingested=sum(s.docs_ingested for s in per_dataset),
                total_spans_indexed=sum(s.spans_indexed for s in per_dataset),
                total_sentences_scanned=sum(s.sentences_scanned for s in per_dataset),
                total_propositions_committed=sum(s.propositions_committed for s in per_dataset),
                total_concepts_created=sum(s.concepts_created for s in per_dataset),
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                per_dataset=per_dataset,
            )
        finally:
            if owns_system:
                sys_obj.close()


def run_hf_training(
    config: HFDatasetConfig,
    *,
    record_source: Iterable[dict[str, Any]] | None = None,
) -> HFTrainingStats:
    """Convenience wrapper to execute a one-shot ``HFHCIRTrainer`` run."""
    return HFHCIRTrainer().train(config, record_source=record_source)


def run_best_curriculum(
    *,
    presets: Sequence[str] = DEFAULT_CURRICULUM_PRESETS,
    docs_per_dataset: int = 150,
    max_propositions_per_dataset: int = 10_000,
    world_id: str = "hf_curriculum",
    tenant_id: str = "default",
    memory_dir: str | Path | None = None,
    postgres_dsn: str | None = None,
    streaming_backend: str = "auto",
    audit_contradictions: bool = True,
    system: Any | None = None,
) -> HFCurriculumReport:
    """Ingest a balanced multi-family Hugging Face curriculum into Pure-HCIR memory."""
    configs = [
        config_from_preset(
            name,
            max_docs=docs_per_dataset,
            max_propositions=max_propositions_per_dataset,
            world_id=world_id,
            tenant_id=tenant_id,
            memory_dir=memory_dir,
            postgres_dsn=postgres_dsn,
            streaming_backend=streaming_backend,
            max_sections_per_doc=30 if name == "openstax_books" else None,
            audit_contradictions=audit_contradictions,
        )
        for name in presets
    ]
    return HFHCIRTrainer().train_curriculum(configs, system=system)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m plugins.hbllm_hf_trainer",
        description="Stream curated Hugging Face datasets into Pure-HCIR out-of-core memory.",
    )
    parser.add_argument(
        "--list-presets", action="store_true", help="List built-in HF presets and exit"
    )
    parser.add_argument(
        "--preset", default=None, help="Named preset (e.g. openstax_books, fineweb_edu)"
    )
    parser.add_argument(
        "--curriculum",
        choices=("best", "full", "conversational"),
        default=None,
        help=(
            "Run a multi-dataset curriculum (best = 7-dataset slice; "
            "full = parallel resumable training across all textbooks, QA, math, wiki, and FineWeb-Edu; "
            "conversational = offline bottom-up conversational construction induction)"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes for parallel proposition extraction (full curriculum)",
    )
    parser.add_argument(
        "--chunk-docs",
        type=int,
        default=None,
        help="Checkpointed commit batch size in documents (auto-tuned from RAM by default)",
    )
    parser.add_argument(
        "--max-persistent-nodes",
        type=int,
        default=None,
        help="In-RAM CognitiveGraph guardrail before pure out-of-core span/index continuation (auto-tuned from RAM)",
    )
    parser.add_argument(
        "--dense-mode",
        default="auto",
        choices=("auto", "on", "off"),
        help="Batched dense vector indexing (auto enables GPU encoder when CUDA is available)",
    )
    parser.add_argument(
        "--dense-model",
        default=None,
        help="Optional SentenceTransformer model ID for batched GPU semantic embeddings",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming from hf_training_checkpoint.json",
    )
    parser.add_argument(
        "--dataset", default=None, help="HF Hub dataset ID (e.g. HuggingFaceTB/cosmopedia)"
    )
    parser.add_argument("--subset", default=None, help="Optional dataset config/subset name")
    parser.add_argument("--split", default=None, help="Dataset split (default: train)")
    parser.add_argument("--text-field", default=None, help="Column holding document prose")
    parser.add_argument("--id-field", default=None, help="Optional column holding document ID")
    parser.add_argument(
        "--min-score-field", default=None, help="Optional numeric quality score column"
    )
    parser.add_argument(
        "--min-score", type=float, default=None, help="Minimum numeric score threshold"
    )
    parser.add_argument("--max-docs", type=int, default=1_000, help="Maximum documents per dataset")
    parser.add_argument(
        "--max-propositions", type=int, default=25_000, help="Maximum propositions per dataset"
    )
    parser.add_argument("--world-id", default="hf_knowledge", help="Target HCIR world_id")
    parser.add_argument("--tenant-id", default="default", help="Target tenant_id")
    parser.add_argument(
        "--epistemic-modality",
        default="factual",
        choices=("factual", "procedural", "fictional", "hypothetical", "observed", "external_data"),
        help="Epistemic origin modality controlling world/skill/style usage boundaries",
    )
    parser.add_argument(
        "--streaming-backend",
        default="auto",
        choices=("auto", "datasets_server", "datasets"),
        help="HF row transport (auto prefers fast datasets-server API for <=2.5k docs)",
    )
    parser.add_argument("--memory-dir", default=None, help="Persistent directory or ':memory:'")
    parser.add_argument("--postgres-dsn", default=None, help="Optional PostgreSQL DSN")
    return parser


def run_conversational_induction(
    config: HFDatasetConfig,
    *,
    system: Any | None = None,
    row_iter: Iterable[dict[str, Any]] | None = None,
    min_support: int = 2,
    language: str = "en",
) -> DialogueInductionStats:
    """Run offline bottom-up conversational construction induction on a dialogue dataset."""
    trainer = HFHCIRTrainer()
    owns_system = system is None
    active_sys = trainer._boot_system(config) if owns_system else system
    try:
        rows = trainer.iter_raw_rows(config, record_source=row_iter)
        inducer = DialogueConstructionInducer(
            graph=active_sys.workspace.graph,
            workspace=active_sys.workspace,
            tiered_workspace=getattr(active_sys, "tiered_workspace", None),
        )
        return inducer.induce_from_rows(
            rows,
            adapter=config.record_adapter or "dialogue_turns",
            language=language,
            tenant_id=config.tenant_id,
            min_support=min_support,
        )
    finally:
        if owns_system and hasattr(active_sys, "close"):
            active_sys.close()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m plugins.hbllm_hf_trainer``."""
    args = _build_parser().parse_args(argv)
    if args.list_presets:
        for preset in HF_DATASET_PRESETS.values():
            print(
                f"{preset.name:20s} [{preset.family}] {preset.dataset_name} ({preset.subset}) - {preset.description}"
            )
        return 0
    if args.curriculum == "full":
        import sys

        from plugins.hbllm_hf_trainer.parallel_trainer import ParallelHFTrainer

        raw_argv = sys.argv[1:] if argv is None else list(argv)
        explicit_cap = any(a == "--max-docs" or a.startswith("--max-docs=") for a in raw_argv)
        doc_cap = args.max_docs if (explicit_cap or args.max_docs != 1_000) else None
        if doc_cap == 0:
            doc_cap = None
        mem_target = args.memory_dir or "data/hf_trained_brain"
        runner = ParallelHFTrainer(
            workers=args.workers,
            chunk_docs=args.chunk_docs,
            max_persistent_nodes=args.max_persistent_nodes,
            dense_mode=args.dense_mode,
            dense_model=args.dense_model,
            install_signal_handlers=True,
        )

        def _on_chunk(st: Any) -> None:
            print(
                f"  [hf-full] {st.preset_name:28s} rows={st.raw_rows_scanned:7d} "
                f"docs={st.docs_ingested:7d} spans={st.spans_indexed:7d} "
                f"props={st.propositions_committed:7d} nodes={st.nodes_committed:7d}",
                flush=True,
            )

        full_report = runner.train_full(
            max_docs_per_dataset=doc_cap,
            world_id=args.world_id,
            tenant_id=args.tenant_id,
            memory_dir=mem_target,
            postgres_dsn=args.postgres_dsn,
            streaming_backend=args.streaming_backend,
            resume=not args.no_resume,
            on_chunk_done=_on_chunk,
        )
        print(
            f"HF full curriculum {'paused' if full_report.interrupted else 'complete'}: "
            f"datasets={len(full_report.per_dataset)} docs={full_report.total_docs_ingested} "
            f"spans={full_report.total_spans_indexed} props={full_report.total_propositions_committed} "
            f"nodes={full_report.total_concepts_created} memory_dir={full_report.memory_dir} "
            f"elapsed_ms={full_report.elapsed_ms}",
            flush=True,
        )
        return 0
    if args.curriculum == "best":
        report = run_best_curriculum(
            docs_per_dataset=args.max_docs,
            max_propositions_per_dataset=args.max_propositions,
            world_id=args.world_id,
            tenant_id=args.tenant_id,
            memory_dir=args.memory_dir,
            postgres_dsn=args.postgres_dsn,
            streaming_backend=args.streaming_backend,
        )
        print(
            f"HF curriculum complete: datasets={len(report.per_dataset)} docs={report.total_docs_ingested} "
            f"spans={report.total_spans_indexed} props={report.total_propositions_committed} "
            f"nodes={report.total_concepts_created} elapsed_ms={report.elapsed_ms}"
        )
        return 0
    if args.curriculum == "conversational":
        total_pairs = 0
        total_induced = 0
        for preset_name in CONVERSATIONAL_CURRICULUM_PRESETS:
            cfg = config_from_preset(
                preset_name,
                max_docs=args.max_docs,
                world_id=args.world_id,
                tenant_id=args.tenant_id,
                memory_dir=args.memory_dir,
                postgres_dsn=args.postgres_dsn,
                streaming_backend=args.streaming_backend,
            )
            st = run_conversational_induction(cfg)
            total_pairs += st.turn_pairs_extracted
            total_induced += st.constructions_induced
            print(
                f"  [hf-conv] {preset_name:24s} dialogues={st.dialogues_scanned} "
                f"pairs={st.turn_pairs_extracted} induced={st.constructions_induced}",
                flush=True,
            )
        print(
            f"HF conversational induction complete: pairs={total_pairs} induced={total_induced}",
            flush=True,
        )
        return 0
    if args.preset:
        config = config_from_preset(
            args.preset,
            subset=args.subset,
            split=args.split,
            text_field=args.text_field,
            id_field=args.id_field,
            min_score_field=args.min_score_field,
            min_score=args.min_score,
            max_docs=args.max_docs,
            max_propositions=args.max_propositions,
            world_id=args.world_id,
            tenant_id=args.tenant_id,
            epistemic_modality=args.epistemic_modality,
            memory_dir=args.memory_dir,
            postgres_dsn=args.postgres_dsn,
            streaming_backend=args.streaming_backend,
        )
    elif args.dataset:
        config = HFDatasetConfig(
            dataset_name=args.dataset,
            subset=args.subset,
            split=args.split or "train",
            text_field=args.text_field or "text",
            id_field=args.id_field,
            min_score_field=args.min_score_field,
            min_score=args.min_score,
            max_docs=args.max_docs,
            max_propositions=args.max_propositions,
            world_id=args.world_id,
            tenant_id=args.tenant_id,
            epistemic_modality=args.epistemic_modality,
            memory_dir=args.memory_dir,
            postgres_dsn=args.postgres_dsn,
            streaming_backend=args.streaming_backend,
        )
    else:
        raise SystemExit("Provide --preset, --curriculum best, --list-presets, or --dataset.")
    stats = run_hf_training(config)
    print(
        f"HF HCIR ingestion complete: dataset={stats.dataset_name} "
        f"docs={stats.docs_ingested} spans={stats.spans_indexed} "
        f"sentences={stats.sentences_scanned} props={stats.propositions_committed} "
        f"nodes={stats.concepts_created} world={stats.world_id} tenant={stats.tenant_id}"
    )
    return 0
