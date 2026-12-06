"""Parallel multi-worker, resumable full-scale Hugging Face trainer for Pure-HCIR.

Combines three stages for high-throughput training on modest-RAM hardware:
1. Async HTTP/Parquet row prefetching (`datasets-server` REST with seamless
   ``datasets.load_dataset(..., streaming=True).skip(offset)`` continuation).
2. Stateless multi-process CPU proposition extraction (``ProcessPoolExecutor``).
3. Single-writer atomic persistence to out-of-core ``SQLiteSpanStore``,
   disk-backed ``HybridSpanIndex``, ``TieredWorkspace.persistent``, SQLite dedup
   hash registry, and per-chunk JSON resume checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import re
import signal
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hcir.language.reading_curriculum import (
    ExtractedProposition,
    ProceduralDefinition,
    commit_propositions,
    compile_procedural_definitions_to_ops,
    extract_procedural_definitions,
    extract_propositions_from_text,
)
from hbllm.persistence.sqlite_profiles import open_connection
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from hbllm.training.out_of_core_training import OutOfCoreTrainingCorpus
from plugins.hbllm_hf_trainer.gpu_encoder import GPUBatchDenseEncoder
from plugins.hbllm_hf_trainer.hardware import HardwareProfile, detect_hardware_profile
from plugins.hbllm_hf_trainer.presets import (
    FULL_WEB_CURRICULUM_PRESETS,
    HF_DATASET_PRESETS,
    adapt_hf_row,
)
from plugins.hbllm_hf_trainer.trainer import (
    _passes_language_filter,
    _passes_score_filter,
    config_from_preset,
)

_WS_RE = re.compile(r"\s+")
_HWS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")

_WORKER_INITIALIZED = False


def _normalize_doc_text(text: str) -> str:
    unix = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_HWS_RE.sub(" ", ln).strip() for ln in unix.split("\n")]
    return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()


def _try_rust_batch_propositions(
    docs: Sequence[tuple[str, str]],
    *,
    include_extended: bool = True,
) -> list[ExtractedProposition] | None:
    """Extract propositions in parallel via GIL-free Rust ``rayon`` when available."""
    try:
        import hbllm_concept_extract

        batch_fn = getattr(hbllm_concept_extract, "extract_propositions_batch", None)
        if not callable(batch_fn):
            return None
        raw_per_doc = batch_fn([(did, txt) for did, txt in docs], include_extended)
    except Exception:
        return None

    out: list[ExtractedProposition] = []
    for (did, _txt), items in zip(docs, raw_per_doc):
        for subj, rel, obj, sent, polarity, mods, p_idx, s_idx in items:
            out.append(
                ExtractedProposition(
                    subject=str(subj),
                    relation=str(rel),
                    obj=str(obj),
                    source_file=str(did),
                    sentence=str(sent),
                    polarity=bool(polarity),
                    modifiers=tuple((str(k), str(v)) for k, v in mods),
                    paragraph_idx=int(p_idx),
                    sentence_idx=int(s_idx),
                )
            )
    return out


def _extract_worker_task(
    payload: tuple[str, str, bool],
) -> tuple[str, list[ExtractedProposition], list[ProceduralDefinition]]:
    """Stateless worker entry point executed inside ``ProcessPoolExecutor``."""
    global _WORKER_INITIALIZED
    doc_id, text, want_proc = payload
    if not _WORKER_INITIALIZED:
        _WORKER_INITIALIZED = True
    props = extract_propositions_from_text(
        text,
        source_file=doc_id,
        include_extended=True,
    )
    proc_defs = (
        extract_procedural_definitions(text, source_file=doc_id)
        if want_proc or "step" in text[:200].lower()
        else []
    )
    return doc_id, props, proc_defs


@dataclass(frozen=True)
class ParallelDatasetStats:
    """Summary of one dataset processed by :class:`ParallelHFTrainer`."""

    preset_name: str
    dataset_name: str
    docs_ingested: int
    spans_indexed: int
    propositions_committed: int
    nodes_committed: int
    raw_rows_scanned: int
    completed: bool
    elapsed_ms: float


@dataclass(frozen=True)
class ParallelTrainingReport:
    """Aggregate report returned by :class:`ParallelHFTrainer`."""

    world_id: str
    tenant_id: str
    memory_dir: str | None
    total_docs_ingested: int
    total_spans_indexed: int
    total_propositions_committed: int
    total_concepts_created: int
    elapsed_ms: float
    interrupted: bool = False
    per_dataset: list[ParallelDatasetStats] = field(default_factory=list)


class _DedupHashStore:
    """Constant-RAM SQLite (or in-memory) seen-document digest tracker."""

    def __init__(self, db_path: Path | None) -> None:
        self._mem: set[str] | None = set() if db_path is None else None
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = open_connection(db_path, profile="semantic_memory")
            self._conn.execute("CREATE TABLE IF NOT EXISTS seen_hashes (digest TEXT PRIMARY KEY)")
            self._conn.commit()

    def filter_new(self, items: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Return ``(doc_id, text)`` pairs not seen before and record them."""
        if not items:
            return []
        digests = [
            hashlib.sha256(
                _WS_RE.sub(" ", txt).strip().encode("utf-8", errors="ignore")
            ).hexdigest()
            for _, txt in items
        ]
        fresh: list[tuple[str, str]] = []
        if self._mem is not None:
            for (did, txt), dig in zip(items, digests):
                if dig in self._mem:
                    continue
                self._mem.add(dig)
                fresh.append((did, txt))
            return fresh

        assert self._conn is not None
        to_insert: list[tuple[str]] = []
        seen_batch: set[str] = set()
        for (did, txt), dig in zip(items, digests):
            if dig in seen_batch:
                continue
            cur = self._conn.execute(
                "SELECT 1 FROM seen_hashes WHERE digest = ? LIMIT 1",
                (dig,),
            )
            if cur.fetchone() is not None:
                continue
            seen_batch.add(dig)
            to_insert.append((dig,))
            fresh.append((did, txt))
        if to_insert:
            self._conn.executemany(
                "INSERT OR IGNORE INTO seen_hashes (digest) VALUES (?)",
                to_insert,
            )
            self._conn.commit()
        return fresh

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None


class _CheckpointManager:
    """Atomic JSON resume checkpoint persisted under ``memory_dir``."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.state: dict[str, Any] = {"datasets": {}}
        if self.path is not None and self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("datasets"), dict):
                    self.state = loaded
            except (OSError, json.JSONDecodeError):
                pass

    def get_dataset(self, preset_name: str) -> dict[str, Any]:
        entry = self.state["datasets"].get(preset_name)
        if not isinstance(entry, dict):
            entry = {
                "raw_row_offset": 0,
                "docs_ingested": 0,
                "spans_indexed": 0,
                "propositions_committed": 0,
                "nodes_committed": 0,
                "completed": False,
            }
            self.state["datasets"][preset_name] = entry
        return entry

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)


def _iter_resumable_rows(
    dataset_name: str,
    subset: str | None,
    split: str,
    *,
    start_offset: int = 0,
    streaming_backend: str = "auto",
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Stream ``(row_index, row_dict)`` resuming seamlessly from ``start_offset``."""
    offset = max(0, int(start_offset))
    if streaming_backend in ("auto", "datasets_server"):
        import httpx

        url = "https://datasets-server.huggingface.co/rows"
        subset_param = subset or "default"
        try:
            with httpx.Client(timeout=20.0, follow_redirects=True) as client:
                while True:
                    resp: httpx.Response | None = None
                    for attempt in range(3):
                        resp = client.get(
                            url,
                            params={
                                "dataset": dataset_name,
                                "config": subset_param,
                                "split": split,
                                "offset": offset,
                                "length": 100,
                            },
                        )
                        if resp.status_code not in (429, 500, 502, 503, 504):
                            break
                        time.sleep(0.5 * (attempt + 1))
                    if resp is None or resp.status_code >= 400:
                        break
                    batch = resp.json().get("rows") or []
                    if not batch:
                        return
                    for item in batch:
                        row = item.get("row") if isinstance(item, dict) else None
                        if isinstance(row, dict):
                            yield offset, row
                        offset += 1
                    if len(batch) < 100:
                        return
        except (httpx.HTTPError, ValueError):
            if streaming_backend == "datasets_server":
                raise

    if streaming_backend == "datasets_server":
        return

    from datasets import load_dataset

    ds = load_dataset(dataset_name, subset, split=split, streaming=True)
    if offset > 0:
        ds = ds.skip(offset)
    cur_idx = offset
    for row in ds:
        if isinstance(row, dict):
            yield cur_idx, row
        cur_idx += 1


class ParallelHFTrainer:
    """Multi-worker, checkpointed full-scale Hugging Face trainer for Pure-HCIR."""

    def __init__(
        self,
        *,
        workers: int | None = None,
        chunk_docs: int | None = None,
        max_persistent_nodes: int | None = None,
        max_chars: int = 25_000,
        dense_mode: str = "auto",
        dense_model: str | None = None,
        install_signal_handlers: bool = False,
        hardware_profile: HardwareProfile | None = None,
    ) -> None:
        self.hardware = hardware_profile or detect_hardware_profile()
        self.workers = max(
            1, int(workers) if workers is not None else self.hardware.recommended_workers
        )
        self.chunk_docs = max(
            1, int(chunk_docs) if chunk_docs is not None else self.hardware.recommended_chunk_docs
        )
        self.max_persistent_nodes = max(
            0,
            int(max_persistent_nodes)
            if max_persistent_nodes is not None
            else self.hardware.recommended_max_persistent_nodes,
        )
        self.prefetch_depth = max(4, min(32, self.workers * 2))
        self.max_chars = max(200, int(max_chars))
        self.dense_mode = dense_mode
        self.dense_model = dense_model
        self.install_signal_handlers = install_signal_handlers
        self._stop_requested = False

    def _maybe_attach_dense_encoder(self, corpus: OutOfCoreTrainingCorpus) -> str:
        use_dense = (
            self.dense_mode == "on"
            or bool(self.dense_model)
            or (self.dense_mode == "auto" and self.hardware.gpu_backend == "cuda")
        )
        if not use_dense:
            return "off"
        if getattr(corpus.hybrid_index, "_dense_encoder", None) is not None:
            return "external"
        encoder = GPUBatchDenseEncoder(
            device=self.hardware.gpu_backend,
            model_name=self.dense_model,
            batch_size=max(32, min(512, self.chunk_docs * 2)),
        )
        corpus.hybrid_index.attach_dense_encoder(encoder)
        return f"{encoder.device}{':' + self.dense_model if self.dense_model else ':sketch256'}"

    def _request_stop(self, *_args: Any) -> None:
        self._stop_requested = True

    def train_full(
        self,
        *,
        presets: Sequence[str] = FULL_WEB_CURRICULUM_PRESETS,
        max_docs_per_dataset: int | None = None,
        world_id: str = "hf_full_brain",
        tenant_id: str = "default",
        memory_dir: str | Path | None = "data/hf_trained_brain",
        postgres_dsn: str | None = None,
        streaming_backend: str = "auto",
        resume: bool = True,
        system: Any | None = None,
        record_sources: Sequence[Iterable[dict[str, Any]] | None] | None = None,
        on_chunk_done: Callable[[ParallelDatasetStats], None] | None = None,
    ) -> ParallelTrainingReport:
        """Run multi-worker resumable training across all configured HF presets."""
        t_start = time.perf_counter()
        self._stop_requested = False
        prev_int = prev_term = None
        if self.install_signal_handlers and threading.current_thread() is threading.main_thread():
            prev_int = signal.signal(signal.SIGINT, self._request_stop)
            prev_term = signal.signal(signal.SIGTERM, self._request_stop)

        mem_path = None if memory_dir in (None, ":memory:") else Path(str(memory_dir))
        ckpt = _CheckpointManager(mem_path / "hf_training_checkpoint.json" if mem_path else None)
        dedup = _DedupHashStore(mem_path / "hf_seen_hashes.sqlite" if mem_path else None)

        owns_system = system is None
        sys_obj = (
            build_cognitive_system(
                CognitiveSystemConfig(
                    world_id=world_id,
                    tenant_id=tenant_id,
                    memory_dir=None if mem_path is None else str(mem_path),
                    enable_grounding=False,
                    enable_brain_llm=False,
                    enable_logging=False,
                    max_events_per_store=25_000,
                    sqlite_synchronous_full=False,
                    postgres_dsn=postgres_dsn,
                )
            )
            if system is None
            else system
        )

        per_dataset: list[ParallelDatasetStats] = []
        cap_logged = False
        try:
            corpus = OutOfCoreTrainingCorpus.from_cognitive_system(sys_obj, tenant_id=tenant_id)
            dense_desc = self._maybe_attach_dense_encoder(corpus)
            print(
                f"[hf-parallel] hardware: cpus={self.hardware.logical_cpus} "
                f"ram={self.hardware.total_ram_gb}GiB "
                f"gpu={self.hardware.gpu_backend}({self.hardware.gpu_name}) "
                f"workers={self.workers} chunk_docs={self.chunk_docs} "
                f"prefetch={self.prefetch_depth} "
                f"max_persistent_nodes={self.max_persistent_nodes} dense={dense_desc}",
                flush=True,
            )
            target_ws = sys_obj.tiered_workspace.persistent
            ontology_store = getattr(sys_obj.services, "ontology_store", None)
            grant = sys_obj.tiered_workspace.system_grant
            sources = list(record_sources) if record_sources is not None else [None] * len(presets)

            with ProcessPoolExecutor(max_workers=self.workers) as pool:
                for preset_name, src_override in zip(presets, sources):
                    if self._stop_requested:
                        break
                    if preset_name not in HF_DATASET_PRESETS:
                        raise ValueError(f"Unknown HF dataset preset {preset_name!r}")

                    ds_state = ckpt.get_dataset(preset_name)
                    if resume and ds_state.get("completed") and src_override is None:
                        per_dataset.append(
                            ParallelDatasetStats(
                                preset_name=preset_name,
                                dataset_name=HF_DATASET_PRESETS[preset_name].dataset_name,
                                docs_ingested=int(ds_state["docs_ingested"]),
                                spans_indexed=int(ds_state["spans_indexed"]),
                                propositions_committed=int(ds_state["propositions_committed"]),
                                nodes_committed=int(ds_state["nodes_committed"]),
                                raw_rows_scanned=int(ds_state["raw_row_offset"]),
                                completed=True,
                                elapsed_ms=0.0,
                            )
                        )
                        continue

                    cfg = config_from_preset(
                        preset_name,
                        max_docs=max_docs_per_dataset or 100_000_000,
                        max_chars=self.max_chars,
                        world_id=world_id,
                        tenant_id=tenant_id,
                        streaming_backend=streaming_backend,
                        start_offset=int(ds_state.get("raw_row_offset", 0)) if resume else 0,
                    )

                    ds_t0 = time.perf_counter()
                    docs_cap = (
                        max_docs_per_dataset
                        if max_docs_per_dataset and max_docs_per_dataset > 0
                        else None
                    )
                    docs_left = (
                        max(0, docs_cap - int(ds_state["docs_ingested"]))
                        if (docs_cap is not None and resume)
                        else docs_cap
                    )
                    if docs_left == 0:
                        ds_state["completed"] = True
                        ckpt.save()
                        continue

                    row_iter: Iterator[tuple[int, dict[str, Any]]]
                    if src_override is not None:
                        row_iter = (
                            (i, r) for i, r in enumerate(src_override) if isinstance(r, dict)
                        )
                    else:
                        row_iter = _iter_resumable_rows(
                            cfg.dataset_name,
                            cfg.subset,
                            cfg.split,
                            start_offset=cfg.start_offset,
                            streaming_backend=cfg.streaming_backend,
                        )

                    # Async producer prefetches + adapts row chunks in parallel with CPU pool.
                    chunk_q: queue.Queue[
                        tuple[int, list[tuple[str, str]]] | BaseException | None
                    ] = queue.Queue(maxsize=self.prefetch_depth)
                    producer_stop = threading.Event()

                    def _producer(
                        _iter: Iterator[tuple[int, dict[str, Any]]] = row_iter,
                        _cfg: Any = cfg,
                        _cap: int | None = docs_left,
                        _q: queue.Queue[Any] = chunk_q,
                        _stop: threading.Event = producer_stop,
                    ) -> None:
                        buf: list[tuple[str, str]] = []
                        produced = 0
                        last_off = _cfg.start_offset
                        prefix = _cfg.dataset_name.replace("/", "_")
                        try:
                            for row_idx, row in _iter:
                                if _stop.is_set() or self._stop_requested:
                                    break
                                last_off = row_idx + 1
                                if not _passes_score_filter(
                                    row,
                                    score_field=_cfg.min_score_field,
                                    min_score=_cfg.min_score,
                                ):
                                    continue
                                if not _passes_language_filter(
                                    row,
                                    language_field=_cfg.language_field,
                                    language_filter=_cfg.language_filter,
                                ):
                                    continue
                                for did, raw_txt in adapt_hf_row(
                                    row,
                                    doc_prefix=prefix,
                                    row_index=row_idx,
                                    text_field=_cfg.text_field,
                                    id_field=_cfg.id_field,
                                    title_field=_cfg.title_field,
                                    record_adapter=_cfg.record_adapter,
                                ):
                                    norm = _normalize_doc_text(raw_txt)
                                    if len(norm) < _cfg.min_chars or len(norm) > _cfg.max_chars:
                                        continue
                                    buf.append((did, norm))
                                    produced += 1
                                    if len(buf) >= self.chunk_docs:
                                        _q.put((last_off, buf))
                                        buf = []
                                    if _cap is not None and produced >= _cap:
                                        break
                                if _cap is not None and produced >= _cap:
                                    break
                            if buf:
                                _q.put((last_off, buf))
                        except BaseException as exc:
                            _q.put(exc)
                        finally:
                            _q.put(None)

                    prod_thread = threading.Thread(target=_producer, daemon=True)
                    prod_thread.start()

                    reached_eof = True
                    try:
                        while True:
                            item = chunk_q.get()
                            if item is None:
                                break
                            if isinstance(item, BaseException):
                                raise item
                            next_offset, raw_docs = item
                            fresh_docs = dedup.filter_new(raw_docs)

                            spans_added = 0
                            props_added = 0
                            nodes_added = 0

                            if fresh_docs:
                                spans_added += corpus.ingest_documents_batch(fresh_docs)

                                graph_nodes = target_ws.graph.node_count
                                if graph_nodes < self.max_persistent_nodes:
                                    want_proc = cfg.epistemic_modality == "procedural"
                                    pending_props: list[ExtractedProposition] = []
                                    pending_proc: list[ProceduralDefinition] = []
                                    rust_props = _try_rust_batch_propositions(
                                        fresh_docs, include_extended=True
                                    )
                                    if rust_props is not None:
                                        pending_props.extend(rust_props)
                                        for did, norm_txt in fresh_docs:
                                            if want_proc or "step" in norm_txt[:200].lower():
                                                proc_defs = extract_procedural_definitions(
                                                    norm_txt, source_file=did
                                                )
                                                if proc_defs:
                                                    pending_proc.extend(proc_defs)
                                    else:
                                        worker_payloads = [
                                            (did, norm_txt, want_proc)
                                            for did, norm_txt in fresh_docs
                                        ]
                                        for _did, extracted, proc_defs in pool.map(
                                            _extract_worker_task, worker_payloads
                                        ):
                                            pending_props.extend(extracted)
                                            if proc_defs:
                                                pending_proc.extend(proc_defs)
                                    if pending_proc and str(cfg.epistemic_modality) not in (
                                        "fictional",
                                        "external_data",
                                        "hypothetical",
                                    ):
                                        proc_ops = compile_procedural_definitions_to_ops(
                                            pending_proc,
                                            existing_graph=target_ws.graph,
                                            tenant_id=tenant_id,
                                            author="hf_parallel_trainer",
                                        )
                                        if proc_ops:
                                            proc_res = target_ws.commit_operations(
                                                proc_ops,
                                                author="hf_parallel_trainer",
                                                grant=grant,
                                                tenant_id=tenant_id,
                                            )
                                            if proc_res.is_committed:
                                                nodes_added += len(proc_ops)
                                    if pending_props:
                                        nc, _ec, _hc = commit_propositions(
                                            pending_props,
                                            target_ws,
                                            ontology_store=ontology_store,
                                            grant=grant,
                                            author="hf_parallel_trainer",
                                            batch_size=500,
                                            link_temporal_events=True,
                                            epistemic_modality=cfg.epistemic_modality,
                                        )
                                        props_added += len(pending_props)
                                        nodes_added += nc
                                elif not cap_logged:
                                    cap_logged = True
                                    print(
                                        f"[hf-parallel] persistent graph reached {graph_nodes} nodes "
                                        f"(cap={self.max_persistent_nodes}); continuing out-of-core "
                                        f"spans.db + span_index.db training cleanly.",
                                        flush=True,
                                    )

                            ds_state["raw_row_offset"] = next_offset
                            ds_state["docs_ingested"] += len(fresh_docs)
                            ds_state["spans_indexed"] += spans_added
                            ds_state["propositions_committed"] += props_added
                            ds_state["nodes_committed"] += nodes_added
                            ckpt.save()

                            if on_chunk_done is not None:
                                on_chunk_done(
                                    ParallelDatasetStats(
                                        preset_name=preset_name,
                                        dataset_name=cfg.dataset_name,
                                        docs_ingested=int(ds_state["docs_ingested"]),
                                        spans_indexed=int(ds_state["spans_indexed"]),
                                        propositions_committed=int(
                                            ds_state["propositions_committed"]
                                        ),
                                        nodes_committed=int(ds_state["nodes_committed"]),
                                        raw_rows_scanned=int(ds_state["raw_row_offset"]),
                                        completed=False,
                                        elapsed_ms=round((time.perf_counter() - ds_t0) * 1000.0, 2),
                                    )
                                )

                            if self._stop_requested:
                                reached_eof = False
                                producer_stop.set()
                                break
                    finally:
                        producer_stop.set()
                        prod_thread.join(timeout=5.0)

                    if reached_eof and not self._stop_requested:
                        ds_state["completed"] = True
                        ckpt.save()

                    per_dataset.append(
                        ParallelDatasetStats(
                            preset_name=preset_name,
                            dataset_name=cfg.dataset_name,
                            docs_ingested=int(ds_state["docs_ingested"]),
                            spans_indexed=int(ds_state["spans_indexed"]),
                            propositions_committed=int(ds_state["propositions_committed"]),
                            nodes_committed=int(ds_state["nodes_committed"]),
                            raw_rows_scanned=int(ds_state["raw_row_offset"]),
                            completed=bool(ds_state["completed"]),
                            elapsed_ms=round((time.perf_counter() - ds_t0) * 1000.0, 2),
                        )
                    )

            return ParallelTrainingReport(
                world_id=world_id,
                tenant_id=tenant_id,
                memory_dir=None if mem_path is None else str(mem_path),
                total_docs_ingested=sum(s.docs_ingested for s in per_dataset),
                total_spans_indexed=sum(s.spans_indexed for s in per_dataset),
                total_propositions_committed=sum(s.propositions_committed for s in per_dataset),
                total_concepts_created=sum(s.nodes_committed for s in per_dataset),
                elapsed_ms=round((time.perf_counter() - t_start) * 1000.0, 2),
                interrupted=self._stop_requested,
                per_dataset=per_dataset,
            )
        finally:
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)
            dedup.close()
            if owns_system:
                sys_obj.close()
