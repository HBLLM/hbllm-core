"""Out-of-Core Training Corpus & Verified SFT/DPO Dataset Builder (P0–P4 -> Training).

Extends the Large-Scale Input & Output HCIR pipeline to HBLLM training workflows:
1. Streaming JSONL / raw corpus ingestion into ``SQLiteSpanStore`` + ``HybridSpanIndex``
   (replacing full-corpus Python ``raw_texts_cache`` lists with bounded ``O(batch)`` reads).
2. Span-indexed hard-example replay for ``TrainingMemory`` and transactional HCIR
   entity/proposition graph construction during training.
3. Resumable out-of-core curriculum / mathematical theory consolidation.
4. Verified SFT (Alpaca) and DPO preference pair JSONL export directly from
   ``OutputCompiler`` contract/repair traces and ``ContextNavigatorOperator`` bundles.

Zero external LLM dependency in the core pipeline.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hbllm.hcir.language.reading_curriculum import (
    ReadingCurriculumIngestor,
    ReadingCurriculumStats,
)
from hbllm.hcir.memory.hierarchical_index import HierarchicalCorpusIndex
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    CompiledArtifactResult,
    OutputCompiler,
    export_dpo_preference_pairs,
    export_sft_examples,
)
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.stores.span_store import (
    InMemorySpanStore,
    ISpanStore,
    SQLiteSpanStore,
    ingest_text,
)
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.training.training_memory import TrainingMemory

logger = logging.getLogger(__name__)


_WS_RE = re.compile(r"\s+")
_HWS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _normalize_preserve_structure(text: str) -> str:
    unix = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HWS_RE.sub(" ", ln).strip() for ln in unix.split("\n")]
    return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()


@dataclass(frozen=True)
class OutOfCoreIngestSummary:
    """Bounded summary returned after streaming raw training files into ``ISpanStore``."""

    tenant_id: str
    docs_ingested: int
    spans_indexed: int
    span_refs: tuple[tuple[str, str], ...]


class OutOfCoreTrainingCorpus:
    """Out-of-core span-backed corpus manager for pre-training, replay, and curriculum sync."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        span_store: ISpanStore | None = None,
        tenant_id: str = "training",
        workspace: Any | None = None,
        hybrid_index: HybridSpanIndex | None = None,
        hierarchical_index: HierarchicalCorpusIndex | None = None,
    ) -> None:
        self._db_path = str(db_path) if db_path is not None else None
        self.tenant_id = tenant_id
        self._owns_span_store = span_store is None
        if span_store is not None:
            self.span_store = span_store
        else:
            self.span_store = (
                SQLiteSpanStore(db_path) if db_path is not None else InMemorySpanStore()
            )
        self.hybrid_index = hybrid_index or HybridSpanIndex(use_native=True)
        self.hierarchical_index = hierarchical_index or HierarchicalCorpusIndex(
            use_native_graph=True
        )
        self.navigator = ContextNavigatorOperator(
            span_store=self.span_store,
            hybrid_index=self.hybrid_index,
            hierarchical_index=self.hierarchical_index,
        )
        self.workspace: Any = workspace or HCIRWorkspaceState()
        self._span_refs: list[tuple[str, str]] = []

    @classmethod
    def from_cognitive_system(
        cls,
        system: Any,
        *,
        tenant_id: str | None = None,
    ) -> OutOfCoreTrainingCorpus:
        """Bind an ``OutOfCoreTrainingCorpus`` directly to a booted ``CognitiveSystem``."""
        services = getattr(system, "services", None)
        config = getattr(system, "config", None)
        tiered = getattr(system, "tiered_workspace", None)
        tid = tenant_id or getattr(config, "tenant_id", None) or "default"
        persistent_ws = (
            getattr(tiered, "persistent", None)
            if tiered is not None
            else getattr(system, "workspace", None)
        )
        return cls(
            span_store=getattr(services, "span_store", None) if services is not None else None,
            tenant_id=str(tid),
            workspace=persistent_ws,
            hybrid_index=getattr(services, "hybrid_span_index", None)
            if services is not None
            else None,
            hierarchical_index=(
                getattr(services, "hierarchical_corpus_index", None)
                if services is not None
                else None
            ),
        )

    @property
    def span_refs(self) -> tuple[tuple[str, str], ...]:
        """Lightweight ``(doc_id, span_id)`` cursor list (never holds full text payloads)."""
        return tuple(self._span_refs)

    def close(self) -> None:
        if self._owns_span_store:
            close_fn = getattr(self.span_store, "close", None)
            if callable(close_fn):
                close_fn()

    def rehydrate_span_refs(self) -> int:
        """Reload lightweight ``(doc_id, span_id)`` cursors and search index after restart."""
        self._span_refs.clear()
        loaded = 0
        for tid, did in self.span_store.list_all_documents():
            if tid != self.tenant_id:
                continue
            spans = self.span_store.list_document_spans(tid, did)
            for sp in spans:
                txt = self.span_store.read_span_text(tid, sp.span_id, include_overlap=True) or ""
                self.hybrid_index.upsert_span(
                    tenant_id=tid,
                    span_id=sp.span_id,
                    doc_id=sp.doc_id,
                    ordinal=sp.ordinal,
                    text=txt,
                    symbols=sp.symbols,
                    section_path=sp.section_path,
                )
                self._span_refs.append((sp.doc_id, sp.span_id))
                loaded += 1
        return loaded

    def ingest_document(
        self,
        *,
        doc_id: str,
        content: str | bytes,
        target_span_bytes: int = 4096,
        min_span_bytes: int = 1024,
        overlap_bytes: int = 128,
        build_hierarchy: bool = False,
    ) -> int:
        """Ingest one document cleanly into out-of-core storage and return span count."""
        ingest_text(
            self.span_store,
            content,
            tenant_id=self.tenant_id,
            doc_id=doc_id,
            target_span_bytes=target_span_bytes,
            min_span_bytes=min_span_bytes,
            overlap_bytes=overlap_bytes,
            hybrid_index=self.hybrid_index,
        )
        spans = self.span_store.list_document_spans(self.tenant_id, doc_id)
        for sp in spans:
            self._span_refs.append((sp.doc_id, sp.span_id))
        if build_hierarchy:
            self.hierarchical_index.build_from_span_store(
                self.span_store,
                tenant_id=self.tenant_id,
                doc_id=doc_id,
                use_discourse_propositions=len(spans) <= 200,
            )
        return len(spans)

    def ingest_documents_batch(
        self,
        docs: Sequence[tuple[str, str]],
        *,
        target_span_bytes: int = 4096,
        min_span_bytes: int = 1024,
        overlap_bytes: int = 128,
    ) -> int:
        """Ingest many ``(doc_id, text)`` documents in a single batched span/index transaction."""
        if not docs:
            return 0
        spans_added = 0
        with ExitStack() as stack:
            span_batch = getattr(self.span_store, "batch_write", None)
            if callable(span_batch):
                stack.enter_context(span_batch())
            idx_batch = getattr(self.hybrid_index, "batch_writes", None)
            if callable(idx_batch):
                stack.enter_context(idx_batch())
            for doc_id, content in docs:
                spans_added += self.ingest_document(
                    doc_id=doc_id,
                    content=content,
                    target_span_bytes=target_span_bytes,
                    min_span_bytes=min_span_bytes,
                    overlap_bytes=overlap_bytes,
                    build_hierarchy=False,
                )
        return spans_added

    def ingest_jsonl_files(
        self,
        jsonl_paths: Sequence[str | Path],
        *,
        max_docs: int = 100_000,
        target_span_bytes: int = 4096,
        min_span_bytes: int = 1024,
        overlap_bytes: int = 128,
        doc_prefix: str = "train_doc",
    ) -> OutOfCoreIngestSummary:
        """Stream JSONL ``{text|content}`` lines directly into ``ISpanStore`` without RAM cache."""
        docs_done = 0
        spans_done = 0
        for raw_p in jsonl_paths:
            path = Path(raw_p)
            if not path.is_file():
                continue
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if docs_done >= max_docs:
                        break
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        obj = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    text = str(obj.get("text") or obj.get("content") or "")
                    if not text.strip():
                        continue
                    doc_id = str(obj.get("doc_id") or f"{doc_prefix}_{docs_done}")
                    spans_done += self.ingest_document(
                        doc_id=doc_id,
                        content=text,
                        target_span_bytes=target_span_bytes,
                        min_span_bytes=min_span_bytes,
                        overlap_bytes=overlap_bytes,
                        build_hierarchy=False,
                    )
                    docs_done += 1
            if docs_done >= max_docs:
                break
        return OutOfCoreIngestSummary(
            tenant_id=self.tenant_id,
            docs_ingested=docs_done,
            spans_indexed=spans_done,
            span_refs=tuple(self._span_refs),
        )

    def ingest_stream_records(
        self,
        records: Iterable[tuple[str, str]],
        *,
        max_docs: int = 100_000,
        min_chars: int = 40,
        max_chars: int = 200_000,
        deduplicate: bool = True,
        target_span_bytes: int = 4096,
        min_span_bytes: int = 1024,
        overlap_bytes: int = 128,
        batch_size: int = 100,
        on_batch: Callable[[int, int], None] | None = None,
        preserve_structure: bool = True,
    ) -> OutOfCoreIngestSummary:
        """Stream normalized ``(doc_id, text)`` pairs into ``ISpanStore`` with filtering & dedup."""
        docs_done = 0
        spans_done = 0
        seen_digests: set[str] = set()
        step = max(1, int(batch_size))

        for raw_doc_id, raw_text in records:
            if docs_done >= max_docs:
                break
            normalized = (
                _normalize_preserve_structure(str(raw_text))
                if preserve_structure
                else _WS_RE.sub(" ", str(raw_text)).strip()
            )
            if len(normalized) < min_chars or len(normalized) > max_chars:
                continue
            if deduplicate:
                canon = _WS_RE.sub(" ", normalized).strip() if preserve_structure else normalized
                digest = hashlib.sha256(canon.encode("utf-8", errors="ignore")).hexdigest()
                if digest in seen_digests:
                    continue
                seen_digests.add(digest)
            doc_id = (
                str(raw_doc_id or f"stream_doc_{docs_done}").strip() or f"stream_doc_{docs_done}"
            )
            spans_done += self.ingest_document(
                doc_id=doc_id,
                content=normalized,
                target_span_bytes=target_span_bytes,
                min_span_bytes=min_span_bytes,
                overlap_bytes=overlap_bytes,
                build_hierarchy=False,
            )
            docs_done += 1
            if on_batch is not None and docs_done % step == 0:
                on_batch(docs_done, spans_done)

        if on_batch is not None and docs_done > 0 and docs_done % step != 0:
            on_batch(docs_done, spans_done)

        return OutOfCoreIngestSummary(
            tenant_id=self.tenant_id,
            docs_ingested=docs_done,
            spans_indexed=spans_done,
            span_refs=tuple(self._span_refs),
        )

    def read_span_pairs(
        self,
        refs: Sequence[tuple[str, str]],
        *,
        include_overlap: bool = False,
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """Materialize aligned ``(present_refs, present_texts)`` out-of-core."""
        if not refs:
            return [], []
        text_map = self.span_store.read_spans_text_batch(
            self.tenant_id,
            [span_id for _doc_id, span_id in refs],
            include_overlap=include_overlap,
        )
        present_refs: list[tuple[str, str]] = []
        present_texts: list[str] = []
        for doc_id, span_id in refs:
            txt = text_map.get(span_id)
            if txt:
                present_refs.append((doc_id, span_id))
                present_texts.append(txt)
        return present_refs, present_texts

    def read_span_batch(
        self,
        refs: Sequence[tuple[str, str]],
        *,
        include_overlap: bool = False,
    ) -> list[str]:
        """Materialize ONLY a bounded batch of spans from ``ISpanStore`` via single batch SQL."""
        _present_refs, present_texts = self.read_span_pairs(refs, include_overlap=include_overlap)
        return present_texts

    def iter_span_texts(
        self, *, batch_size: int = 16
    ) -> Iterator[tuple[list[tuple[str, str]], list[str]]]:
        """Stream ``(refs_batch, texts_batch)`` cleanly across all persisted spans."""
        step = max(1, int(batch_size))
        for start in range(0, len(self._span_refs), step):
            batch_refs = self._span_refs[start : start + step]
            yield self.read_span_pairs(batch_refs)

    def sample_hard_replay_texts(
        self,
        training_memory: TrainingMemory,
        *,
        top_k: int = 32,
    ) -> list[str]:
        """Fetch top hard-loss spans out-of-core via ``TrainingMemory.get_hard_span_refs``."""
        hard_refs = training_memory.get_hard_span_refs(top_k=top_k)
        return self.read_span_batch([(d_id, s_id) for d_id, s_id, _loss in hard_refs])

    def consolidate_curriculum_to_hcir(
        self,
        *,
        ontology_store: Any | None = None,
        grant: Any | None = None,
        max_propositions: int = 2000,
        batch_size: int = 500,
        resume_hashes: set[str] | None = None,
        audit_contradictions: bool = True,
        epistemic_modality: Any | None = None,
    ) -> ReadingCurriculumStats:
        """Run resumable out-of-core T4 reading consolidation over ingested spans."""
        ingestor = ReadingCurriculumIngestor()
        return ingestor.ingest_span_store(
            self.span_store,
            self.workspace,
            tenant_id=self.tenant_id,
            ontology_store=ontology_store,
            grant=grant,
            max_propositions=max_propositions,
            batch_size=max(1, int(batch_size)),
            resume_hashes=resume_hashes,
            audit_contradictions=audit_contradictions,
            epistemic_modality=epistemic_modality,
        )

    def generate_evidence_sft_examples(
        self,
        *,
        doc_id: str,
        queries: Sequence[str],
        task_mode: NavigatorTaskMode = NavigatorTaskMode.LOCAL,
    ) -> list[dict[str, Any]]:
        """Build bounded ``<=8k`` Alpaca SFT examples backed by ``ContextNavigatorOperator``."""
        examples: list[dict[str, Any]] = []
        for q in queries:
            bundle, _budget_exhausted = self.navigator.navigate(
                tenant_id=self.tenant_id,
                doc_id=doc_id,
                query=q,
                mode=task_mode,
            )
            brief = bundle.render_compact_brief(max_chars=6000)
            cited = [
                f"{item.span_id} (doc={item.doc_id}, ord={item.ordinal})"
                for item in bundle.items[:6]
            ]
            answer_lines = [
                f"- {item.text_excerpt.strip()}"
                for item in bundle.items[:5]
                if item.text_excerpt.strip()
            ]
            if not answer_lines:
                continue
            examples.append(
                {
                    "instruction": q,
                    "input": brief,
                    "output": (
                        f"Grounded evidence for `{q}`:\n"
                        + "\n".join(answer_lines)
                        + "\nSources: "
                        + ", ".join(cited)
                    ),
                    "metadata": {
                        "doc_id": doc_id,
                        "tenant_id": self.tenant_id,
                        "mode": task_mode.value,
                        "span_ids": [item.span_id for item in bundle.items],
                    },
                }
            )
        return examples


def compile_verified_training_datasets(
    blueprint: ArtifactBlueprint,
    *,
    compiler: OutputCompiler | None = None,
    span_store: ISpanStore | None = None,
    workspace: HCIRWorkspaceState | None = None,
    output_dir: str | Path | None = None,
    keep_in_memory: bool = True,
) -> tuple[CompiledArtifactResult, list[dict[str, Any]], list[dict[str, Any]]]:
    """Compile an ``ArtifactBlueprint`` with repair-trace capture and export SFT + DPO datasets."""
    comp = compiler or OutputCompiler(record_training_traces=True)
    res = comp.compile_blueprint(
        blueprint,
        workspace=workspace,
        span_store=span_store,
        keep_in_memory=keep_in_memory,
        record_training_traces=True,
    )
    sft_rows = export_sft_examples(res, span_store=span_store)
    dpo_rows = export_dpo_preference_pairs(res, span_store=span_store)

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "sft_verified.jsonl").open("w", encoding="utf-8") as f_sft:
            for row in sft_rows:
                f_sft.write(json.dumps(row, ensure_ascii=False) + "\n")
        with (out / "dpo_repairs.jsonl").open("w", encoding="utf-8") as f_dpo:
            for row in dpo_rows:
                f_dpo.write(json.dumps(row, ensure_ascii=False) + "\n")
    return res, sft_rows, dpo_rows


__all__ = [
    "OutOfCoreIngestSummary",
    "OutOfCoreTrainingCorpus",
    "compile_verified_training_datasets",
]
