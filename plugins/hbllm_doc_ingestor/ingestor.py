"""Pure-HCIR Book, PDF, EPUB, and Web Article Knowledge Ingestor Plugin."""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.training.out_of_core_training import OutOfCoreTrainingCorpus
from plugins.hbllm_doc_ingestor.extractors import (
    SUPPORTED_EXTENSIONS,
    ExtractedDocument,
    extract_file_document,
    fetch_web_document,
)


@dataclass(frozen=True)
class DocumentIngestorConfig:
    """Configuration for ingesting books, files, and web articles into Pure-HCIR memory."""

    paths: tuple[str | Path, ...] = ()
    urls: tuple[str, ...] = ()
    recursive: bool = True
    max_docs: int = 1_000
    min_chars: int = 40
    max_chars: int = 500_000
    deduplicate: bool = True
    max_propositions: int = 50_000
    batch_size: int = 500
    audit_contradictions: bool = True
    world_id: str = "book_knowledge"
    tenant_id: str = "default"
    epistemic_modality: str = "factual"
    memory_dir: str | Path | None = None
    postgres_dsn: str | None = None
    web_timeout_seconds: float = 15.0
    web_max_bytes: int = 2_000_000


@dataclass(frozen=True)
class DocumentIngestStats:
    """Summary of a completed book/web knowledge ingestion & consolidation run."""

    docs_ingested: int
    spans_indexed: int
    sentences_scanned: int
    propositions_committed: int
    concepts_created: int
    contradictions_flagged: int
    world_id: str
    tenant_id: str


class DocumentKnowledgeIngestor:
    """Streams books (MD/TXT/HTML/EPUB/PDF) and web articles into Pure-HCIR memory."""

    def iter_documents(
        self,
        config: DocumentIngestorConfig,
        *,
        document_source: Iterable[ExtractedDocument | tuple[str, str]] | None = None,
    ) -> Iterator[tuple[str, str]]:
        """Yield ``(doc_id, markdown_text)`` pairs from files, URLs, or injected docs."""
        if document_source is not None:
            for idx, item in enumerate(document_source):
                if isinstance(item, ExtractedDocument):
                    if item.markdown_text.strip():
                        yield item.doc_id, item.markdown_text
                else:
                    doc_id, text = item
                    if str(text).strip():
                        yield str(doc_id) or f"doc_{idx}", str(text)
            return

        seen_paths: set[Path] = set()
        for raw_p in config.paths:
            p = Path(raw_p)
            if not p.exists():
                continue
            candidates: Iterable[Path]
            if p.is_file():
                candidates = (p,)
            elif config.recursive:
                candidates = sorted(p.rglob("*"))
            else:
                candidates = sorted(p.glob("*"))

            for cand in candidates:
                if not cand.is_file() or cand.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                resolved = cand.resolve()
                if resolved in seen_paths:
                    continue
                seen_paths.add(resolved)
                doc = extract_file_document(cand)
                if doc.markdown_text.strip():
                    yield doc.doc_id, doc.markdown_text

        for url in config.urls:
            doc = fetch_web_document(
                url,
                timeout=config.web_timeout_seconds,
                max_bytes=config.web_max_bytes,
            )
            if doc.markdown_text.strip():
                yield doc.doc_id, doc.markdown_text

    def ingest(
        self,
        config: DocumentIngestorConfig,
        *,
        system: Any | None = None,
        document_source: Iterable[ExtractedDocument | tuple[str, str]] | None = None,
    ) -> DocumentIngestStats:
        """Ingest books/web articles into out-of-core spans and consolidate HCIR knowledge."""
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
                self.iter_documents(config, document_source=document_source),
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
            return DocumentIngestStats(
                docs_ingested=ingest_summary.docs_ingested,
                spans_indexed=ingest_summary.spans_indexed,
                sentences_scanned=curriculum_stats.sentences_scanned,
                propositions_committed=total_props,
                concepts_created=curriculum_stats.nodes_committed,
                contradictions_flagged=curriculum_stats.contradictions_flagged,
                world_id=config.world_id,
                tenant_id=config.tenant_id,
            )
        finally:
            if owns_system:
                sys_obj.close()


def ingest_documents(
    config: DocumentIngestorConfig,
    *,
    system: Any | None = None,
    document_source: Iterable[ExtractedDocument | tuple[str, str]] | None = None,
) -> DocumentIngestStats:
    """Convenience wrapper to run a one-shot ``DocumentKnowledgeIngestor`` pipeline."""
    return DocumentKnowledgeIngestor().ingest(
        config,
        system=system,
        document_source=document_source,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m plugins.hbllm_doc_ingestor",
        description="Ingest textbooks (MD/TXT/HTML/EPUB/PDF) and web articles into Pure-HCIR memory.",
    )
    parser.add_argument(
        "--path",
        action="append",
        default=[],
        help="File or directory path to ingest (repeatable)",
    )
    parser.add_argument(
        "--url",
        action="append",
        default=[],
        help="Public HTTP(S) article URL to fetch & ingest (repeatable)",
    )
    parser.add_argument("--no-recursive", action="store_true", help="Do not recurse directories")
    parser.add_argument("--max-docs", type=int, default=1_000, help="Maximum documents to ingest")
    parser.add_argument(
        "--max-propositions", type=int, default=50_000, help="Maximum propositions to commit"
    )
    parser.add_argument("--world-id", default="book_knowledge", help="Target HCIR world_id")
    parser.add_argument("--tenant-id", default="default", help="Target tenant_id")
    parser.add_argument(
        "--epistemic-modality",
        default="factual",
        choices=("factual", "procedural", "fictional", "hypothetical", "observed", "external_data"),
        help="Epistemic origin modality controlling ADR 009 usage boundaries",
    )
    parser.add_argument("--memory-dir", default=None, help="Persistent directory or ':memory:'")
    parser.add_argument("--postgres-dsn", default=None, help="Optional PostgreSQL DSN")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``python -m plugins.hbllm_doc_ingestor``."""
    args = _build_parser().parse_args(argv)
    if not args.path and not args.url:
        raise SystemExit("Provide at least one --path or --url to ingest.")
    config = DocumentIngestorConfig(
        paths=tuple(args.path),
        urls=tuple(args.url),
        recursive=not args.no_recursive,
        max_docs=args.max_docs,
        max_propositions=args.max_propositions,
        world_id=args.world_id,
        tenant_id=args.tenant_id,
        epistemic_modality=args.epistemic_modality,
        memory_dir=args.memory_dir,
        postgres_dsn=args.postgres_dsn,
    )
    stats = ingest_documents(config)
    print(
        f"Document ingestion complete: docs={stats.docs_ingested} spans={stats.spans_indexed} "
        f"sentences={stats.sentences_scanned} props={stats.propositions_committed} "
        f"nodes={stats.concepts_created} contradictions={stats.contradictions_flagged} "
        f"world={stats.world_id} tenant={stats.tenant_id}"
    )
    return 0
