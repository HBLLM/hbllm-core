"""Pure-HCIR Hugging Face streaming ingestion & curriculum consolidation plugin.

Streams clean educational/encyclopedic datasets (e.g. ``wikimedia/wikipedia``,
``HuggingFaceTB/cosmopedia``, ``HuggingFaceFW/fineweb-edu``) directly into
``OutOfCoreTrainingCorpus`` (``ISpanStore`` + ``HybridSpanIndex``) and commits
structured propositions into ``TieredWorkspace.persistent`` and ``LexicalOntologyStore``
with zero LLM calls, zero LoRA adapters, and zero neural weight updates.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.training.out_of_core_training import OutOfCoreTrainingCorpus


@dataclass(frozen=True)
class HFDatasetConfig:
    """Configuration for streaming a Hugging Face dataset into Pure-HCIR memory."""

    dataset_name: str
    subset: str | None = None
    split: str = "train"
    text_field: str = "text"
    id_field: str | None = None
    min_score_field: str | None = None
    min_score: float | None = None
    max_docs: int = 10_000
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


class HFHCIRTrainer:
    """Deterministic CPU-only Hugging Face corpus trainer backed by HCIR."""

    def iter_records(
        self,
        config: HFDatasetConfig,
        *,
        record_source: Iterable[dict[str, Any]] | None = None,
    ) -> Iterator[tuple[str, str]]:
        """Yield filtered ``(doc_id, text)`` pairs from Hugging Face or an injected iterable."""
        rows: Iterable[dict[str, Any]]
        if record_source is not None:
            rows = record_source
        else:
            try:
                from datasets import load_dataset
            except ImportError as exc:
                raise RuntimeError(
                    "Install 'datasets' (`pip install datasets`) to stream from Hugging Face Hub"
                ) from exc
            rows = load_dataset(
                config.dataset_name,
                config.subset,
                split=config.split,
                streaming=config.streaming,
            )

        prefix = config.dataset_name.replace("/", "_")
        for idx, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            if not _passes_score_filter(
                row,
                score_field=config.min_score_field,
                min_score=config.min_score,
            ):
                continue
            text = _extract_text(row, config.text_field)
            if not text.strip():
                continue
            raw_id = row.get(config.id_field) if config.id_field else None
            doc_id = str(raw_id).strip() if raw_id not in (None, "") else f"{prefix}_{idx}"
            yield doc_id, text

    def train(
        self,
        config: HFDatasetConfig,
        *,
        record_source: Iterable[dict[str, Any]] | None = None,
        system: Any | None = None,
    ) -> HFTrainingStats:
        """Stream dataset records into out-of-core spans and consolidate HCIR knowledge."""
        owns_system = system is None
        if system is None:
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
            sys_obj = build_cognitive_system(CognitiveSystemConfig(**cfg_kwargs))
        else:
            sys_obj = system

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


def run_hf_training(
    config: HFDatasetConfig,
    *,
    record_source: Iterable[dict[str, Any]] | None = None,
) -> HFTrainingStats:
    """Convenience wrapper to execute a one-shot ``HFHCIRTrainer`` run."""
    return HFHCIRTrainer().train(config, record_source=record_source)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m plugins.hbllm_hf_trainer",
        description="Stream a Hugging Face dataset into Pure-HCIR out-of-core memory.",
    )
    parser.add_argument(
        "--dataset", required=True, help="HF Hub dataset ID (e.g. HuggingFaceTB/cosmopedia)"
    )
    parser.add_argument("--subset", default=None, help="Optional dataset config/subset name")
    parser.add_argument("--split", default="train", help="Dataset split (default: train)")
    parser.add_argument("--text-field", default="text", help="Column holding document prose")
    parser.add_argument("--id-field", default=None, help="Optional column holding document ID")
    parser.add_argument(
        "--min-score-field", default=None, help="Optional numeric quality score column"
    )
    parser.add_argument(
        "--min-score", type=float, default=None, help="Minimum numeric score threshold"
    )
    parser.add_argument("--max-docs", type=int, default=10_000, help="Maximum documents to ingest")
    parser.add_argument(
        "--max-propositions", type=int, default=50_000, help="Maximum propositions to commit"
    )
    parser.add_argument("--world-id", default="hf_knowledge", help="Target HCIR world_id")
    parser.add_argument("--tenant-id", default="default", help="Target tenant_id")
    parser.add_argument(
        "--epistemic-modality",
        default="factual",
        choices=("factual", "procedural", "fictional", "hypothetical", "observed", "external_data"),
        help="Epistemic origin modality controlling world/skill/style usage boundaries",
    )
    parser.add_argument("--memory-dir", default=None, help="Persistent directory or ':memory:'")
    parser.add_argument("--postgres-dsn", default=None, help="Optional PostgreSQL DSN")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m plugins.hbllm_hf_trainer``."""
    args = _build_parser().parse_args(argv)
    config = HFDatasetConfig(
        dataset_name=args.dataset,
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
    )
    stats = run_hf_training(config)
    print(
        f"HF HCIR ingestion complete: dataset={stats.dataset_name} "
        f"docs={stats.docs_ingested} spans={stats.spans_indexed} "
        f"sentences={stats.sentences_scanned} props={stats.propositions_committed} "
        f"nodes={stats.concepts_created} world={stats.world_id} tenant={stats.tenant_id}"
    )
    return 0
