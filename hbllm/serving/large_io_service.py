"""Serving coordinator routing large inputs & outputs natively through P0–P3 HCIR.

Operates cleanly in both ``no_llm`` deterministic mode (default, 0 LLM tokens)
and ``bounded_llm`` mode (when an optional ``CognitionProvider`` such as
``plugins.llm_scaffold.BoundedLLMTransducerProvider`` is attached via dependency injection).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

from hbllm.hcir.memory.hierarchical_index import CandidateClaimExtractor, HierarchicalCorpusIndex

logger = logging.getLogger(__name__)
from hbllm.hcir.planning.contract_registry import ContractRegistry
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    CompiledArtifactResult,
    OutputCompiler,
    UnitSynthesizer,
    UnitVerifier,
    stream_serialize,
)
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.mathematical_corpus_bridge import MathematicalCorpusEngine
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.reasoning.quantitative_conflicts import (
    AcceptanceTolerancePolicy,
    CollectionConflictAnalyzer,
    ConflictClassification,
    index_collection_claims,
    index_document_claims,
)
from hbllm.hcir.stores.claim_store import (
    IClaimStore,
    InMemoryClaimStore,
    PostgresClaimStore,
    SQLiteClaimStore,
)
from hbllm.hcir.stores.evidence_audit_store import (
    IEvidenceAuditStore,
    InMemoryEvidenceAuditStore,
    PostgresEvidenceAuditStore,
    SQLiteEvidenceAuditStore,
)
from hbllm.hcir.stores.hybrid_span_index import DenseVectorIndex, HybridSpanIndex
from hbllm.hcir.stores.postgres_span_store import PostgresSpanStore
from hbllm.hcir.stores.span_store import (
    ApprovalStatus,
    DocumentManifest,
    InMemorySpanStore,
    ISpanStore,
    SQLiteSpanStore,
    ingest_stream,
    ingest_text,
)
from hbllm.runtime.providers.cognition import CognitionProvider, CognitionRequest

_TRAILING_QUERY_RE = re.compile(
    r"(?:\n|^)(?:question|query|task|prompt)\s*:\s*(.{3,500})\s*$",
    re.IGNORECASE | re.DOTALL,
)


def _is_postgres_dsn(value: str | Path | None) -> bool:
    if value is None:
        return False
    return os.fspath(value).strip().lower().startswith(("postgres://", "postgresql://"))


class LargeIOService:
    """Unified out-of-core large-I/O pipeline coordinator for serving endpoints."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        span_store: ISpanStore | None = None,
        claim_store: IClaimStore | None = None,
        audit_store: IEvidenceAuditStore | None = None,
        hybrid_index: HybridSpanIndex | None = None,
        hierarchical_index: HierarchicalCorpusIndex | None = None,
        workspace: Any | None = None,
        cognition_provider: CognitionProvider | None = None,
        unit_synthesizer: UnitSynthesizer | None = None,
        candidate_extractor: CandidateClaimExtractor | None = None,
        verifiers: Sequence[UnitVerifier] = (),
        dense_encoder: DenseVectorIndex | None = None,
        auto_threshold_chars: int = 32_000,
        rehydrate_on_boot: bool = True,
    ) -> None:
        self._db_path = os.fspath(db_path) if db_path is not None else None
        self._owns_span_store = span_store is None
        self._owns_claim_store = claim_store is None
        self._owns_audit_store = audit_store is None
        if span_store is not None:
            self.span_store = span_store
        elif self._db_path is not None:
            if _is_postgres_dsn(self._db_path):
                self.span_store = PostgresSpanStore(dsn=self._db_path)
            else:
                self.span_store = SQLiteSpanStore(self._db_path)
        else:
            self.span_store = InMemorySpanStore()
        if claim_store is not None:
            self.claim_store: IClaimStore = claim_store
        elif self._db_path is not None:
            if _is_postgres_dsn(self._db_path):
                self.claim_store = PostgresClaimStore(dsn=self._db_path)
            else:
                self.claim_store = SQLiteClaimStore(self._db_path)
        else:
            self.claim_store = InMemoryClaimStore()
        if audit_store is not None:
            self.audit_store: IEvidenceAuditStore = audit_store
        elif self._db_path is not None:
            if _is_postgres_dsn(self._db_path):
                self.audit_store = PostgresEvidenceAuditStore(dsn=self._db_path)
            else:
                self.audit_store = SQLiteEvidenceAuditStore(self._db_path)
        else:
            self.audit_store = InMemoryEvidenceAuditStore()
        self.hybrid_index = hybrid_index or HybridSpanIndex(
            use_native=True, dense_encoder=dense_encoder
        )
        if hybrid_index is not None and dense_encoder is not None:
            self.hybrid_index.attach_dense_encoder(dense_encoder)
        self.hierarchical_index = hierarchical_index or HierarchicalCorpusIndex(
            use_native_graph=True
        )
        self._workspace = workspace
        self._lock = threading.RLock()
        self._doc_owners: dict[tuple[str, str], str] = {}
        self._doc_visibility: dict[tuple[str, str], str] = {}
        self._doc_tombstones: set[tuple[str, str]] = set()
        self._owner_db_path: str | None = self._resolve_owner_db_path()
        self._init_owner_store()
        self.navigator = ContextNavigatorOperator(
            span_store=self.span_store,
            hybrid_index=self.hybrid_index,
            hierarchical_index=self.hierarchical_index,
        )
        self._cognition_provider = cognition_provider
        self._unit_synthesizer = unit_synthesizer
        self._candidate_extractor = candidate_extractor
        self._verifiers = tuple(verifiers)
        self.auto_threshold_chars = max(1024, int(auto_threshold_chars))
        self.rehydrated_documents: int = 0
        has_persisted_store = isinstance(self.span_store, PostgresSpanStore) or (
            isinstance(self.span_store, SQLiteSpanStore)
            and (self._db_path is None or str(self._db_path) != ":memory:")
        )
        if rehydrate_on_boot and (
            has_persisted_store or (db_path is not None and str(db_path) != ":memory:")
        ):
            self.rehydrated_documents = self.rehydrate_from_store()

    def _resolve_owner_db_path(self) -> str | None:
        raw = self._db_path or getattr(self.span_store, "_db_path", None)
        if isinstance(raw, str) and raw and raw != ":memory:" and not _is_postgres_dsn(raw):
            return raw
        return None

    def _init_owner_store(self) -> None:
        if not self._owner_db_path:
            return
        from hbllm.persistence.sqlite_profiles import open_connection

        Path(self._owner_db_path).parent.mkdir(parents=True, exist_ok=True)
        with closing(
            open_connection(self._owner_db_path, profile="event_log", isolation_level=None)
        ) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS large_io_doc_owners (
                    tenant_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    owner_principal_id TEXT NOT NULL,
                    visibility TEXT NOT NULL DEFAULT 'private',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, doc_id)
                )
                """
            )
            cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(large_io_doc_owners)").fetchall()
            }
            if "visibility" not in cols:
                conn.execute(
                    "ALTER TABLE large_io_doc_owners ADD COLUMN visibility TEXT NOT NULL DEFAULT 'private'"
                )
            for row in conn.execute(
                "SELECT tenant_id, doc_id, owner_principal_id, visibility FROM large_io_doc_owners"
            ).fetchall():
                key = (str(row[0]), str(row[1]))
                self._doc_owners[key] = str(row[2])
                self._doc_visibility[key] = str(row[3] or "private")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS large_io_doc_tombstones (
                    tenant_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    forgotten_by TEXT NOT NULL,
                    forgotten_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, doc_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS large_io_derived_work (
                    tenant_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    revision_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    generation INTEGER NOT NULL DEFAULT 0,
                    project_id TEXT NOT NULL DEFAULT 'default',
                    collection_id TEXT NOT NULL DEFAULT 'default',
                    rebuild_collection_graph INTEGER NOT NULL DEFAULT 0,
                    kind TEXT NOT NULL DEFAULT 'collection',
                    status TEXT NOT NULL DEFAULT 'pending',
                    last_error TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (tenant_id, doc_id)
                )
                """
            )
            dw_cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(large_io_derived_work)").fetchall()
            }
            if "generation" not in dw_cols:
                conn.execute(
                    "ALTER TABLE large_io_derived_work "
                    "ADD COLUMN generation INTEGER NOT NULL DEFAULT 0"
                )
            for trow in conn.execute(
                "SELECT tenant_id, doc_id FROM large_io_doc_tombstones"
            ).fetchall():
                self._doc_tombstones.add((str(trow[0]), str(trow[1])))

    def _claim_or_verify_owner(
        self,
        tenant_id: str,
        doc_id: str,
        principal_id: str,
        *,
        allow_claim: bool,
    ) -> None:
        """Enforce durable principal ownership across restarts and concurrent handles (CU-R04)."""
        clean_pid = str(principal_id or "").strip()
        dkey = (tenant_id, doc_id)
        if isinstance(self.span_store, PostgresSpanStore) and clean_pid:
            raise PermissionError(
                "Durable principal ownership requires SQLite owner store; "
                "Postgres owner table unsupported in local_single_writer profile"
            )
        if self._owner_db_path:
            from hbllm.persistence.sqlite_profiles import open_connection

            with closing(
                open_connection(self._owner_db_path, profile="event_log", isolation_level=None)
            ) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT owner_principal_id FROM large_io_doc_owners "
                        "WHERE tenant_id = ? AND doc_id = ?",
                        (tenant_id, doc_id),
                    ).fetchone()
                    existing_owner = str(row[0]) if row is not None else ""
                    if existing_owner and clean_pid != existing_owner:
                        conn.execute("COMMIT")
                        raise PermissionError(
                            "Cross-principal document overwrite denied"
                            if allow_claim
                            else "Cross-principal document read denied"
                        )
                    if not existing_owner and clean_pid:
                        legacy_manifest = self.span_store.get_document_manifest(tenant_id, doc_id)
                        if legacy_manifest is not None:
                            conn.execute("COMMIT")
                            raise PermissionError(
                                "Legacy unowned document cannot be claimed or read "
                                "by principal without explicit migration"
                            )
                        if allow_claim:
                            conn.execute(
                                "INSERT INTO large_io_doc_owners "
                                "(tenant_id, doc_id, owner_principal_id, updated_at) "
                                "VALUES (?, ?, ?, ?)",
                                (tenant_id, doc_id, clean_pid, time.time()),
                            )
                            existing_owner = clean_pid
                    conn.execute("COMMIT")
                except PermissionError:
                    raise
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            if existing_owner:
                with self._lock:
                    self._doc_owners[dkey] = existing_owner
            return
        with self._lock:
            existing_owner = self._doc_owners.get(dkey, "")
            if existing_owner and clean_pid != existing_owner:
                raise PermissionError(
                    "Cross-principal document overwrite denied"
                    if allow_claim
                    else "Cross-principal document read denied"
                )
            if not existing_owner and clean_pid:
                legacy_manifest = self.span_store.get_document_manifest(tenant_id, doc_id)
                if legacy_manifest is not None:
                    raise PermissionError(
                        "Legacy unowned document cannot be claimed or read "
                        "by principal without explicit migration"
                    )
                if allow_claim:
                    self._doc_owners[dkey] = clean_pid

    @classmethod
    def from_cognitive_system(
        cls,
        system: Any,
        *,
        cognition_provider: CognitionProvider | None = None,
        dense_encoder: DenseVectorIndex | None = None,
        auto_threshold_chars: int | None = None,
    ) -> LargeIOService:
        """Bind a ``LargeIOService`` onto an existing ``CognitiveSystem``'s kernel stores."""
        services = getattr(system, "services", None)
        raw_thresh = os.getenv("HBLLM_LARGE_IO_THRESHOLD_CHARS", "").strip()
        threshold = int(raw_thresh) if raw_thresh.isdigit() else (auto_threshold_chars or 32_000)
        return cls(
            span_store=getattr(services, "span_store", None),
            hybrid_index=getattr(services, "hybrid_span_index", None),
            hierarchical_index=getattr(services, "hierarchical_corpus_index", None),
            workspace=getattr(system, "workspace", None),
            cognition_provider=cognition_provider,
            dense_encoder=dense_encoder,
            auto_threshold_chars=threshold,
            rehydrate_on_boot=True,
        )

    @classmethod
    def from_env(
        cls,
        *,
        data_dir: str | Path | None = None,
        cognition_provider: CognitionProvider | None = None,
        dense_encoder: DenseVectorIndex | None = None,
        auto_threshold_chars: int | None = None,
    ) -> LargeIOService:
        """Instantiate ``LargeIOService`` configured via environment / server ``data_dir``."""
        raw_db = os.getenv("HBLLM_LARGE_IO_DB", "").strip()
        resolved_db: str | Path | None = raw_db if raw_db else None
        if resolved_db is None:
            raw_pg = os.getenv("HBLLM_DATABASE_URL", "").strip()
            if _is_postgres_dsn(raw_pg):
                resolved_db = raw_pg
            elif data_dir is not None:
                resolved_db = Path(data_dir) / "large_io_spans.db"
        raw_thresh = os.getenv("HBLLM_LARGE_IO_THRESHOLD_CHARS", "").strip()
        threshold = int(raw_thresh) if raw_thresh.isdigit() else (auto_threshold_chars or 32_000)
        return cls(
            db_path=resolved_db,
            cognition_provider=cognition_provider,
            dense_encoder=dense_encoder,
            auto_threshold_chars=threshold,
        )

    def rehydrate_from_store(self) -> int:
        """Rebuild hybrid, hierarchy, claim, and collection state from persisted span stores."""
        reloaded = 0
        seen_collections: set[tuple[str, str, str]] = set()
        for tenant_id, doc_id in self.span_store.list_all_documents():
            spans = self.span_store.list_document_spans(tenant_id, doc_id)
            for sp in spans:
                ctx_text = (
                    self.span_store.read_span_text(tenant_id, sp.span_id, include_overlap=True)
                    or ""
                )
                self.hybrid_index.upsert_span(
                    tenant_id=tenant_id,
                    span_id=sp.span_id,
                    doc_id=sp.doc_id,
                    ordinal=sp.ordinal,
                    text=ctx_text,
                    symbols=sp.symbols,
                    section_path=sp.section_path,
                )
            self.hierarchical_index.build_from_span_store(
                self.span_store,
                tenant_id=tenant_id,
                doc_id=doc_id,
                candidate_extractor=self._candidate_extractor,
                use_discourse_propositions=len(spans) <= 200,
            )
            manifest = self.span_store.get_document_manifest(tenant_id, doc_id)
            if manifest is not None:
                seen_collections.add((tenant_id, manifest.project_id, manifest.collection_id))
            reloaded += 1

        for tenant_id, project_id, collection_id in sorted(seen_collections):
            existing_cols = {
                (c["project_id"], c["collection_id"])
                for c in self.audit_store.list_collections(tenant_id, project_id=project_id)
            }
            if (project_id, collection_id) not in existing_cols:
                now_ts = time.time()
                self.audit_store.upsert_collection(
                    tenant_id,
                    project_id,
                    collection_id,
                    collection_id,
                    {},
                    now_ts,
                    now_ts,
                )
            self.hierarchical_index.build_collection_from_span_store(
                self.span_store,
                tenant_id=tenant_id,
                project_id=project_id,
                collection_id=collection_id,
            )
            index_collection_claims(
                self.span_store,
                self.claim_store,
                tenant_id=tenant_id,
                project_id=project_id,
                collection_id=collection_id,
            )
        self.recover_pending_derived_work()
        return reloaded

    def _clear_derived_work(
        self,
        tenant_id: str,
        doc_id: str,
        revision_id: str,
        content_hash: str,
    ) -> None:
        """Delete a pending derived-work marker only if it still matches this generation."""
        if not self._owner_db_path:
            return
        from hbllm.persistence.sqlite_profiles import open_connection

        with closing(
            open_connection(self._owner_db_path, profile="event_log", isolation_level=None)
        ) as conn:
            conn.execute(
                "DELETE FROM large_io_derived_work "
                "WHERE tenant_id = ? AND doc_id = ? AND revision_id = ? AND content_hash = ?",
                (tenant_id, doc_id, revision_id, content_hash),
            )

    def _record_derived_work_error(
        self,
        tenant_id: str,
        doc_id: str,
        revision_id: str,
        content_hash: str,
        error: Exception,
    ) -> None:
        """Record the latest post-commit derived-work failure without clearing the pending row."""
        if not self._owner_db_path:
            return
        from hbllm.persistence.sqlite_profiles import open_connection

        with closing(
            open_connection(self._owner_db_path, profile="event_log", isolation_level=None)
        ) as conn:
            conn.execute(
                "UPDATE large_io_derived_work SET last_error = ?, updated_at = ? "
                "WHERE tenant_id = ? AND doc_id = ? AND revision_id = ? AND content_hash = ?",
                (str(error)[:500], time.time(), tenant_id, doc_id, revision_id, content_hash),
            )

    def get_pending_derived_work(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        """List durable pending post-commit derived-work items."""
        if not self._owner_db_path:
            return []
        from hbllm.persistence.sqlite_profiles import open_connection

        with closing(
            open_connection(self._owner_db_path, profile="event_log", isolation_level=None)
        ) as conn:
            dw_cols = {
                str(r[1])
                for r in conn.execute("PRAGMA table_info(large_io_derived_work)").fetchall()
            }
            gen_expr = "generation" if "generation" in dw_cols else "0"
            if tenant_id is not None:
                rows = conn.execute(
                    f"SELECT tenant_id, doc_id, revision_id, content_hash, project_id, "  # nosec B608
                    f"collection_id, rebuild_collection_graph, kind, status, last_error, "
                    f"updated_at, {gen_expr} "
                    f"FROM large_io_derived_work WHERE status = 'pending' AND tenant_id = ? "
                    f"ORDER BY updated_at ASC",
                    (tenant_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT tenant_id, doc_id, revision_id, content_hash, project_id, "  # nosec B608
                    f"collection_id, rebuild_collection_graph, kind, status, last_error, "
                    f"updated_at, {gen_expr} "
                    f"FROM large_io_derived_work WHERE status = 'pending' "
                    f"ORDER BY updated_at ASC"
                ).fetchall()
        return [
            {
                "tenant_id": str(r[0]),
                "doc_id": str(r[1]),
                "revision_id": str(r[2]),
                "content_hash": str(r[3]),
                "project_id": str(r[4]),
                "collection_id": str(r[5]),
                "rebuild_collection_graph": bool(r[6]),
                "kind": str(r[7]),
                "status": str(r[8]),
                "last_error": str(r[9]),
                "updated_at": float(r[10]),
                "generation": int(r[11] or 0),
            }
            for r in rows
        ]

    def _is_generation_current(
        self,
        tenant_id: str,
        doc_id: str,
        revision_id: str,
        content_hash: str,
    ) -> bool:
        """Return True only if *(revision_id, content_hash)* is still the live unforgotten doc."""
        if (tenant_id, doc_id) in self._doc_tombstones:
            return False
        live = self.span_store.get_document_manifest(tenant_id, doc_id)
        return (
            live is not None
            and live.revision_id == revision_id
            and live.content_hash == content_hash
        )

    def _get_doc_generation(self, tenant_id: str, doc_id: str) -> int | None:
        getter = getattr(self.span_store, "get_doc_generation", None)
        if not callable(getter):
            return None
        val = getter(tenant_id, doc_id)
        return int(val) if val is not None and int(val) > 0 else None

    def _index_remove_document(
        self,
        tenant_id: str,
        doc_id: str,
        doc_generation: int | None = None,
    ) -> None:
        if doc_generation is not None and isinstance(self.hybrid_index, HybridSpanIndex):
            self.hybrid_index.remove_document(tenant_id, doc_id, doc_generation=doc_generation)
        else:
            self.hybrid_index.remove_document(tenant_id, doc_id)

    def _index_upsert_span(
        self,
        *,
        tenant_id: str,
        span_id: str,
        doc_id: str,
        ordinal: int,
        text: str,
        symbols: Sequence[str] = (),
        section_path: Sequence[str] | None = (),
        doc_generation: int | None = None,
    ) -> None:
        if doc_generation is not None and isinstance(self.hybrid_index, HybridSpanIndex):
            self.hybrid_index.upsert_span(
                tenant_id=tenant_id,
                span_id=span_id,
                doc_id=doc_id,
                ordinal=ordinal,
                text=text,
                symbols=symbols,
                section_path=section_path,
                doc_generation=doc_generation,
            )
        else:
            self.hybrid_index.upsert_span(
                tenant_id=tenant_id,
                span_id=span_id,
                doc_id=doc_id,
                ordinal=ordinal,
                text=text,
                symbols=symbols,
                section_path=section_path,
            )

    def recover_pending_derived_work(self, tenant_id: str | None = None) -> dict[str, int]:
        """Idempotently replay durable pending derived work for the live document generation."""
        pending = self.get_pending_derived_work(tenant_id=tenant_id)
        recovered = 0
        superseded = 0
        failed = 0
        for item in pending:
            t_id = item["tenant_id"]
            d_id = item["doc_id"]
            rev_id = item["revision_id"]
            c_hash = item["content_hash"]
            proj_id = item["project_id"]
            col_id = item["collection_id"]
            doc_gen: int | None = int(item.get("generation", 0)) or self._get_doc_generation(
                t_id, d_id
            )
            live = self.span_store.get_document_manifest(t_id, d_id)
            if (
                live is None
                or (t_id, d_id) in self._doc_tombstones
                or live.revision_id != rev_id
                or live.content_hash != c_hash
            ):
                # Stale generation or forgotten document — drop without mutating live indexes.
                self._clear_derived_work(t_id, d_id, rev_id, c_hash)
                superseded += 1
                continue
            try:
                is_stale = False
                if item["kind"] == "standalone":
                    self._index_remove_document(t_id, d_id, doc_generation=doc_gen)
                    self.hierarchical_index.remove_document(t_id, d_id)
                    for sp in self.span_store.list_document_spans(t_id, d_id):
                        if not self._is_generation_current(t_id, d_id, rev_id, c_hash):
                            is_stale = True
                            break
                        txt = self.span_store.read_span_bytes(
                            t_id, sp.span_id, include_overlap=True
                        )
                        if txt is not None:
                            if not self._is_generation_current(t_id, d_id, rev_id, c_hash):
                                is_stale = True
                                break
                            self._index_upsert_span(
                                tenant_id=t_id,
                                span_id=sp.span_id,
                                doc_id=d_id,
                                ordinal=sp.ordinal,
                                text=txt.decode("utf-8", errors="replace"),
                                symbols=sp.symbols,
                                section_path=sp.section_path,
                                doc_generation=doc_gen,
                            )
                    if not is_stale and self._is_generation_current(t_id, d_id, rev_id, c_hash):
                        self.hierarchical_index.build_from_span_store(
                            self.span_store,
                            tenant_id=t_id,
                            doc_id=d_id,
                            workspace=self._workspace,
                            candidate_extractor=self._candidate_extractor,
                            use_discourse_propositions=live.span_count <= 200,
                        )
                    else:
                        is_stale = True
                else:
                    self.claim_store.delete_document_claims(t_id, d_id)
                    self._index_remove_document(t_id, d_id, doc_generation=doc_gen)
                    self.hierarchical_index.remove_document(t_id, d_id)
                    for sp in self.span_store.list_document_spans(t_id, d_id):
                        if not self._is_generation_current(t_id, d_id, rev_id, c_hash):
                            is_stale = True
                            break
                        txt = self.span_store.read_span_bytes(
                            t_id, sp.span_id, include_overlap=True
                        )
                        if txt is not None:
                            if not self._is_generation_current(t_id, d_id, rev_id, c_hash):
                                is_stale = True
                                break
                            self._index_upsert_span(
                                tenant_id=t_id,
                                span_id=sp.span_id,
                                doc_id=d_id,
                                ordinal=sp.ordinal,
                                text=txt.decode("utf-8", errors="replace"),
                                symbols=sp.symbols,
                                section_path=sp.section_path,
                                doc_generation=doc_gen,
                            )
                    if not is_stale and self._is_generation_current(t_id, d_id, rev_id, c_hash):
                        col_manifests = self.span_store.list_documents(
                            t_id,
                            project_id=proj_id,
                            collection_id=col_id,
                            include_superseded=True,
                        )
                        index_document_claims(
                            self.span_store,
                            self.claim_store,
                            tenant_id=t_id,
                            doc_id=d_id,
                            doc_ids_in_collection=frozenset(m.doc_id for m in col_manifests),
                        )
                        if item["rebuild_collection_graph"] and self._is_generation_current(
                            t_id, d_id, rev_id, c_hash
                        ):
                            self.hierarchical_index.build_collection_from_span_store(
                                self.span_store,
                                tenant_id=t_id,
                                project_id=proj_id,
                                collection_id=col_id,
                                candidate_extractor=self._candidate_extractor,
                            )
                    else:
                        is_stale = True
                self._clear_derived_work(t_id, d_id, rev_id, c_hash)
                if is_stale or not self._is_generation_current(t_id, d_id, rev_id, c_hash):
                    superseded += 1
                else:
                    recovered += 1
            except Exception as exc:
                self._record_derived_work_error(t_id, d_id, rev_id, c_hash, exc)
                failed += 1
        return {"recovered": recovered, "superseded": superseded, "failed": failed}

    def attach_verifiers(self, verifiers: Sequence[UnitVerifier]) -> None:
        self._verifiers = tuple(verifiers)

    def attach_dense_encoder(
        self,
        dense_encoder: DenseVectorIndex,
        *,
        reindex_existing: bool = False,
    ) -> int:
        """Attach an optional ``DenseVectorIndex`` plugin cleanly after boot."""
        self.hybrid_index.attach_dense_encoder(dense_encoder)
        if not reindex_existing:
            return 0
        reindexed = 0
        for tenant_id, doc_id in self.span_store.list_all_documents():
            for sp in self.span_store.list_document_spans(tenant_id, doc_id):
                ctx_text = (
                    self.span_store.read_span_text(tenant_id, sp.span_id, include_overlap=True)
                    or ""
                )
                self.hybrid_index.upsert_span(
                    tenant_id=tenant_id,
                    span_id=sp.span_id,
                    doc_id=sp.doc_id,
                    ordinal=sp.ordinal,
                    text=ctx_text,
                    symbols=sp.symbols,
                    section_path=sp.section_path,
                )
                reindexed += 1
        return reindexed

    def close(self) -> None:
        if self._owns_span_store and isinstance(
            self.span_store, (SQLiteSpanStore, PostgresSpanStore)
        ):
            self.span_store.close()
        if self._owns_claim_store and isinstance(
            self.claim_store, (SQLiteClaimStore, PostgresClaimStore)
        ):
            self.claim_store.close()
        if self._owns_audit_store and isinstance(
            self.audit_store, (SQLiteEvidenceAuditStore, PostgresEvidenceAuditStore)
        ):
            self.audit_store.close()

    @property
    def cognition_provider(self) -> CognitionProvider | None:
        return self._cognition_provider

    def attach_transducer(
        self,
        *,
        cognition_provider: CognitionProvider | None = None,
        unit_synthesizer: UnitSynthesizer | None = None,
        candidate_extractor: CandidateClaimExtractor | None = None,
    ) -> None:
        """Attach optional bounded transducer hooks without altering core HCIR."""
        if cognition_provider is not None:
            self._cognition_provider = cognition_provider
        if unit_synthesizer is not None:
            self._unit_synthesizer = unit_synthesizer
        if candidate_extractor is not None:
            self._candidate_extractor = candidate_extractor

    def should_route_large_io(self, text: str, *, metadata: dict[str, Any] | None = None) -> bool:
        if metadata and (metadata.get("doc_id") or metadata.get("force_large_io")):
            return True
        return len(text) >= self.auto_threshold_chars

    def ingest_document(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        content: str | bytes | Iterable[str | bytes],
        target_span_bytes: int = 6144,
        min_span_bytes: int = 2048,
        overlap_bytes: int = 256,
        max_spans_per_section: int = 12,
        workspace: Any | None = None,
        candidate_extractor: CandidateClaimExtractor | None = None,
        principal_id: str = "",
    ) -> dict[str, Any]:
        """Stream input into P0 VerbatimSpanStore + HybridSpanIndex + P1 HierarchicalCorpusIndex."""
        if (tenant_id, doc_id) in self._doc_tombstones:
            raise ValueError(
                f"Document '{doc_id}' was previously forgotten; ingest under a new doc_id"
            )
        existing = self.span_store.get_document_manifest(tenant_id, doc_id)
        if existing is not None:
            self._claim_or_verify_owner(tenant_id, doc_id, principal_id, allow_claim=False)
            if existing.is_immutable:
                raise ValueError(
                    f"Document '{doc_id}' (revision '{existing.revision_id}') is immutable "
                    f"with status '{existing.approval_status.value}'; ingest a new doc_id/revision instead"
                )
        else:
            self._claim_or_verify_owner(tenant_id, doc_id, principal_id, allow_claim=True)
        resolved_ws = workspace if workspace is not None else self._workspace

        # Stage the full input stream under an isolated ID so interruption/failure never deletes live data.
        stage_doc_id = f"__stage_{uuid.uuid4().hex[:10]}_{doc_id}"
        try:
            if isinstance(content, (str, bytes)):
                ingest_text(
                    self.span_store,
                    content,
                    tenant_id=tenant_id,
                    doc_id=stage_doc_id,
                    target_span_bytes=target_span_bytes,
                    min_span_bytes=min_span_bytes,
                    overlap_bytes=overlap_bytes,
                )
            else:
                ingest_stream(
                    self.span_store,
                    content,
                    tenant_id=tenant_id,
                    doc_id=stage_doc_id,
                    target_span_bytes=target_span_bytes,
                    min_span_bytes=min_span_bytes,
                    overlap_bytes=overlap_bytes,
                )
            same_db_doc = (
                bool(self._owner_db_path)
                and getattr(self.span_store, "_db_path", None) == self._owner_db_path
            )
            swap_kwargs_doc: dict[str, Any] = {
                "expect_absent": existing is None,
                "expected_revision_id": existing.revision_id if existing is not None else None,
                "expected_content_hash": existing.content_hash if existing is not None else None,
                "expected_approval_status": existing.approval_status
                if existing is not None
                else None,
            }
            if same_db_doc:
                swap_kwargs_doc["pending_derived_work"] = {
                    "kind": "standalone",
                    "project_id": "default",
                    "collection_id": "default",
                    "rebuild_collection_graph": False,
                }
            manifest = self.span_store.swap_document_from_stage(
                tenant_id,
                stage_doc_id,
                doc_id,
                **swap_kwargs_doc,
            )
        finally:
            self.span_store.delete_document(tenant_id, stage_doc_id)

        # Refresh secondary indexes only AFTER the atomic span-store swap commits.
        # On failure, preserve the committed manifest and durable pending marker for recovery.
        doc_gen = self._get_doc_generation(tenant_id, doc_id)
        try:
            self._index_remove_document(tenant_id, doc_id, doc_generation=doc_gen)
            self.hierarchical_index.remove_document(tenant_id, doc_id)
            for sp in self.span_store.list_document_spans(tenant_id, doc_id):
                txt = self.span_store.read_span_bytes(tenant_id, sp.span_id, include_overlap=True)
                if txt is not None:
                    self._index_upsert_span(
                        tenant_id=tenant_id,
                        span_id=sp.span_id,
                        doc_id=doc_id,
                        ordinal=sp.ordinal,
                        text=txt.decode("utf-8", errors="replace"),
                        symbols=sp.symbols,
                        section_path=sp.section_path,
                        doc_generation=doc_gen,
                    )

            ext = (
                candidate_extractor
                if candidate_extractor is not None
                else self._candidate_extractor
            )
            cmap = self.hierarchical_index.build_from_span_store(
                self.span_store,
                tenant_id=tenant_id,
                doc_id=doc_id,
                workspace=resolved_ws,
                max_spans_per_section=max_spans_per_section,
                min_spans_per_section=max(1, min(4, max_spans_per_section // 2)),
                candidate_extractor=ext,
                use_discourse_propositions=manifest.span_count <= 200,
            )
        except Exception as exc:
            self._record_derived_work_error(
                tenant_id, doc_id, manifest.revision_id, manifest.content_hash, exc
            )
            raise
        if same_db_doc:
            self._clear_derived_work(tenant_id, doc_id, manifest.revision_id, manifest.content_hash)
        return {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "span_count": manifest.span_count,
            "total_bytes": manifest.total_bytes,
            "total_tokens_est": manifest.total_tokens_est,
            "content_hash": manifest.content_hash,
            "section_count": cmap.total_sections,
            "symbol_count": len(cmap.symbol_to_sections),
            "claim_count": cmap.claim_count,
            "contradiction_count": len(cmap.contradiction_pairs),
        }

    async def query_document(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        query: str,
        mode: NavigatorTaskMode | str = NavigatorTaskMode.LOCAL,
        top_k: int = 8,
        max_bundle_tokens: int = 4096,
        enum_pattern: str | None = None,
        agg_pattern: str | None = None,
        audit_rules: Sequence[tuple[str, str]] = (),
        seed_symbols: Sequence[str] = (),
        use_transducer: bool = False,
        principal_id: str = "",
    ) -> dict[str, Any]:
        """Navigate *doc_id* via P2 ContextNavigatorOperator and optionally realize via provider."""
        self._claim_or_verify_owner(tenant_id, doc_id, principal_id, allow_claim=False)
        nav_mode = (
            mode if isinstance(mode, NavigatorTaskMode) else NavigatorTaskMode(str(mode).lower())
        )
        bundle, budget_exhausted = self.navigator.navigate(
            tenant_id=tenant_id,
            doc_id=doc_id,
            query=query,
            mode=nav_mode,
            top_k=top_k,
            max_bundle_tokens=max_bundle_tokens,
            enum_pattern=enum_pattern,
            agg_pattern=agg_pattern,
            audit_rules=audit_rules,
            seed_symbols=seed_symbols,
        )

        brief = bundle.render_compact_brief(max_chars=4000)
        answer_text = brief
        tokens_used = 0
        provider_id = "pure-hcir"
        confidence = (
            max(0.5, min(0.99, 0.5 + 0.49 * bundle.coverage_score))
            if bundle.items
            or bundle.enumerated_records
            or bundle.aggregated_metrics
            or bundle.contradictions
            else 0.0
        )

        if use_transducer and self._cognition_provider is not None:
            req = CognitionRequest(
                intent="realize_evidence",
                cognitive_state_summary={
                    "query": query,
                    "doc_id": doc_id,
                    "task_mode": nav_mode.value,
                    "coverage_score": bundle.coverage_score,
                    "completeness_satisfied": bundle.completeness_satisfied,
                    "aggregated_metrics": bundle.aggregated_metrics,
                    "enumerated_count": len(bundle.enumerated_records),
                    "enumerated_sample": list(bundle.enumerated_records[:16]),
                    "contradictions": [c.reason for c in bundle.contradictions[:8]],
                    "brief": brief,
                },
                evidence_refs=[it.span_id for it in bundle.items],
                constraints=["Stay grounded in cited evidence spans and verified aggregates."],
                reasoning_budget_tokens=min(8192, max_bundle_tokens + 2048),
            )
            thought = await self._cognition_provider.reason(req)
            if thought.conclusion:
                answer_text = thought.conclusion
            tokens_used = int(thought.tokens_used)
            provider_id = thought.provider_id or "bounded-transducer"
            if thought.confidence > 0:
                confidence = thought.confidence

        return {
            "tenant_id": tenant_id,
            "doc_id": doc_id,
            "mode": nav_mode.value,
            "answer": answer_text,
            "confidence": confidence,
            "provider_used": provider_id,
            "llm_tokens_used": tokens_used,
            "budget_exhausted": budget_exhausted,
            "bundle": bundle,
        }

    async def process_large_turn(
        self,
        *,
        tenant_id: str,
        text: str,
        session_id: str = "default",
        doc_id: str | None = None,
        principal_id: str | None = None,
        read_only: bool = False,
        mode: NavigatorTaskMode | str = NavigatorTaskMode.LOCAL,
        use_transducer: bool = False,
        attributed_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Auto-route an oversized chat/API prompt natively through P0–P2 (+ optional P4)."""
        body = text
        query = "Summarize key definitions, facts, and contradictions."
        tail_offset = max(0, len(text) - 1200)
        tail = text[tail_offset:]
        m = _TRAILING_QUERY_RE.search(tail)
        if m and len(text) > 400:
            query = m.group(1).strip()
            candidate_body = text[: tail_offset + m.start()].rstrip()
            if candidate_body:
                body = candidate_body

        full_sha256 = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
        # CU-R04: Genuinely consume attributed_history with explicit untrusted provenance tags.
        history_block_lines: list[str] = []
        used_history_count = 0
        if attributed_history:
            for idx, item in enumerate(attributed_history):
                if not isinstance(item, dict):
                    continue
                content = str(item.get("content") or "").strip()
                if not content:
                    continue
                role = str(item.get("role") or "user").strip().lower()
                if role not in ("user", "assistant", "system", "tool"):
                    role = "user"
                history_block_lines.append(
                    f"[ATTRIBUTED_HISTORY idx={idx} role={role} trust=user_supplied_untrusted] {content}"
                )
                used_history_count += 1
        eff_body = body
        if history_block_lines:
            eff_body = "\n".join(history_block_lines) + "\n\n" + body
        eff_body_sha256 = hashlib.sha256(eff_body.encode("utf-8", errors="replace")).hexdigest()
        # Scope doc_id by principal + effective context digest so different principals/histories never collide!
        pid_tag = (principal_id or "anon").strip() or "anon"
        resolved_doc_id = doc_id or f"turn_{session_id}_{pid_tag}_{eff_body_sha256[:16]}"
        eff_query = query
        if history_block_lines and len(query.split()) <= 10:
            last_hist = history_block_lines[-1][:200]
            eff_query = f"{query} ({last_hist})"

        target_svc: LargeIOService = self
        if read_only:
            from hbllm.hcir.stores import InMemorySpanStore

            target_svc = LargeIOService(
                span_store=InMemorySpanStore(),
                cognition_provider=self._cognition_provider,
                unit_synthesizer=self._unit_synthesizer,
                verifiers=self._verifiers,
            )

        ingest_info = target_svc.ingest_document(
            tenant_id=tenant_id,
            doc_id=resolved_doc_id,
            content=eff_body,
            principal_id=principal_id or "",
        )
        ingest_info["principal_id"] = principal_id
        ingest_info["original_content_sha256"] = full_sha256
        ingest_info["effective_body_sha256"] = eff_body_sha256
        query_res = await target_svc.query_document(
            tenant_id=tenant_id,
            doc_id=resolved_doc_id,
            query=eff_query,
            mode=mode,
            use_transducer=use_transducer,
            principal_id=principal_id or "",
        )
        query_res["ingest"] = ingest_info
        query_res["content_sha256"] = full_sha256
        query_res["original_content_sha256"] = full_sha256
        query_res["effective_body_sha256"] = eff_body_sha256
        query_res["doc_id"] = resolved_doc_id
        query_res["principal_id"] = principal_id
        query_res["persisted"] = not read_only
        query_res["attributed_history_count"] = used_history_count
        query_res["attributed_history_trust"] = (
            "user_supplied_untrusted" if used_history_count else "none"
        )
        query_res["status"] = "success" if str(query_res.get("answer") or "").strip() else "unknown"
        return query_res

    def compile_blueprint(
        self,
        blueprint: ArtifactBlueprint,
        *,
        contract_registry: ContractRegistry | None = None,
        workspace: Any | None = None,
        verifiers: Sequence[UnitVerifier] = (),
        use_transducer: bool = False,
        keep_in_memory: bool = True,
    ) -> CompiledArtifactResult:
        """Execute Phase P3 verified DAG compilation with optional bounded synthesizer."""
        synth = (
            self._unit_synthesizer
            if (use_transducer and self._unit_synthesizer is not None)
            else None
        )
        active_verifiers = tuple(verifiers) if verifiers else self._verifiers
        compiler = OutputCompiler(
            contract_registry=contract_registry,
            synthesizer=synth,
            verifiers=active_verifiers,
            max_workers=4,
            max_repairs_per_unit=2,
        )
        resolved_ws = workspace if workspace is not None else self._workspace
        return compiler.compile_blueprint(
            blueprint,
            workspace=resolved_ws,
            span_store=self.span_store,
            keep_in_memory=keep_in_memory,
        )

    def stream_compiled(
        self,
        result: CompiledArtifactResult,
        *,
        serializer_format: ArtifactFormat | None = None,
    ) -> Iterator[str]:
        return stream_serialize(
            result, span_store=self.span_store, serializer_format=serializer_format
        )

    def discover_math_theories(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        workspace: Any | None = None,
        discover_theories: bool = True,
        max_proofs: int = 12,
        max_vars: int = 3,
        compile_report: bool = False,
    ) -> dict[str, Any]:
        """Sweep *doc_id* out-of-core for math examples/axioms/conjectures and synthesize/prove laws."""
        engine = MathematicalCorpusEngine()
        res = engine.discover_from_corpus(
            self.span_store,
            tenant_id=tenant_id,
            doc_id=doc_id,
            navigator=self.navigator,
            workspace=workspace or self._workspace,
            discover_theories=discover_theories,
            max_proofs=max_proofs,
            max_vars=max_vars,
            compile_report=compile_report,
            report_span_store=self.span_store if compile_report else None,
        )
        out: dict[str, Any] = {
            "tenant_id": res.tenant_id,
            "doc_id": res.doc_id,
            "examples_scanned": res.examples_scanned,
            "axioms_scanned": res.axioms_scanned,
            "conjectures_scanned": res.conjectures_scanned,
            "synthesized_operators": list(res.synthesized_operators),
            "proved_theorems": list(res.proved_theorems),
            "falsified_conjectures": list(res.falsified_conjectures),
            "empirical_conjectures": list(res.empirical_conjectures),
            "nodes_committed": res.nodes_committed,
        }
        if res.report_result is not None:
            out["report_passed"] = res.report_result.passed
            out["report_text"] = "".join(self.stream_compiled(res.report_result))
        return out

    # ─── Multi-Document Evidence Collections & Replay (Phase 3B) ──────────────

    @staticmethod
    def _check_project_auth(
        project_id: str,
        authorized_project_ids: Sequence[str] | None,
    ) -> None:
        if authorized_project_ids is not None and project_id not in authorized_project_ids:
            raise PermissionError(f"Project '{project_id}' is not authorized for caller")

    @staticmethod
    def _resolve_page_number(doc_metadata: Mapping[str, Any], byte_start: int) -> int | None:
        raw_bounds = doc_metadata.get("page_boundaries")
        if not isinstance(raw_bounds, Sequence) or isinstance(raw_bounds, (str, bytes)):
            return None
        for entry in raw_bounds:
            if not isinstance(entry, Mapping):
                continue
            try:
                p_num = int(entry["page"])
                b0 = int(entry["byte_start"])
                b1 = int(entry["byte_end"])
            except (KeyError, TypeError, ValueError):
                continue
            if b0 <= byte_start <= b1:
                return p_num
        return None

    def register_collection(
        self,
        *,
        tenant_id: str,
        project_id: str = "default",
        collection_id: str,
        name: str = "",
        metadata: Mapping[str, Any] | None = None,
        authorized_project_ids: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Register or update metadata for a tenant/project evidence collection."""
        self._check_project_auth(project_id, authorized_project_ids)
        clean_cid = str(collection_id).strip()
        if not clean_cid:
            raise ValueError("collection_id must be a non-empty string")
        clean_pid = str(project_id or "default").strip() or "default"
        now_ts = time.time()
        existing_map = {
            (c["project_id"], c["collection_id"]): c
            for c in self.audit_store.list_collections(tenant_id, project_id=clean_pid)
        }
        existing = existing_map.get((clean_pid, clean_cid))
        record = self.audit_store.upsert_collection(
            tenant_id,
            clean_pid,
            clean_cid,
            str(name or (existing["name"] if existing else clean_cid)),
            dict(metadata)
            if metadata is not None
            else dict(existing["metadata"] if existing else {}),
            float(existing["created_at"]) if existing else now_ts,
            now_ts,
        )
        docs = self.span_store.list_documents(
            tenant_id,
            project_id=clean_pid,
            collection_id=clean_cid,
            authorized_project_ids=authorized_project_ids,
            include_superseded=True,
        )
        return {**record, "document_count": len(docs)}

    def list_collections(
        self,
        *,
        tenant_id: str,
        project_id: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """List authorized evidence collections for *tenant_id* (optionally filtered by *project_id*)."""
        if project_id is not None:
            self._check_project_auth(project_id, authorized_project_ids)
        manifests = self.span_store.list_documents(
            tenant_id,
            project_id=project_id,
            authorized_project_ids=authorized_project_ids,
            include_superseded=True,
        )
        counts: dict[tuple[str, str], int] = {}
        for m in manifests:
            pk = (m.project_id, m.collection_id)
            counts[pk] = counts.get(pk, 0) + 1

        merged: dict[tuple[str, str], dict[str, Any]] = {}
        for rec in self.audit_store.list_collections(
            tenant_id,
            project_id=project_id,
            authorized_project_ids=authorized_project_ids,
        ):
            pk = (rec["project_id"], rec["collection_id"])
            merged[pk] = {**rec, "document_count": counts.get(pk, 0)}
        for (p_id, c_id), cnt in counts.items():
            if (p_id, c_id) not in merged:
                merged[(p_id, c_id)] = {
                    "tenant_id": tenant_id,
                    "project_id": p_id,
                    "collection_id": c_id,
                    "name": c_id,
                    "metadata": {},
                    "document_count": cnt,
                }
        return [merged[k] for k in sorted(merged)]

    @staticmethod
    def _manifest_to_dict(m: DocumentManifest) -> dict[str, Any]:
        return {
            "tenant_id": m.tenant_id,
            "doc_id": m.doc_id,
            "project_id": m.project_id,
            "collection_id": m.collection_id,
            "revision_id": m.revision_id,
            "doc_lineage_id": m.effective_lineage_id,
            "effective_from": m.effective_from,
            "effective_until": m.effective_until,
            "approval_status": m.approval_status.value,
            "approved_at": m.approved_at,
            "supersedes_doc_id": m.supersedes_doc_id,
            "amends_doc_id": m.amends_doc_id,
            "amended_clauses": list(m.amended_clauses),
            "span_count": m.span_count,
            "total_bytes": m.total_bytes,
            "total_chars": m.total_chars,
            "total_tokens_est": m.total_tokens_est,
            "content_hash": m.content_hash,
            "ingested_at": m.ingested_at,
            "doc_metadata": dict(m.doc_metadata),
        }

    def _set_doc_visibility(self, tenant_id: str, doc_id: str, visibility: str) -> None:
        vis = "public" if str(visibility or "").strip().lower() == "public" else "private"
        if self._owner_db_path:
            from hbllm.persistence.sqlite_profiles import open_connection

            with closing(
                open_connection(self._owner_db_path, profile="event_log", isolation_level=None)
            ) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(
                        "UPDATE large_io_doc_owners SET visibility = ?, updated_at = ? "
                        "WHERE tenant_id = ? AND doc_id = ?",
                        (vis, time.time(), tenant_id, doc_id),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        with self._lock:
            self._doc_visibility[(tenant_id, doc_id)] = vis

    def _get_owned_doc_ids(self, tenant_id: str, principal_id: str) -> set[str]:
        """Return doc_ids owned by *principal_id* or explicitly marked visibility='public'."""
        clean_pid = str(principal_id or "").strip()
        if not clean_pid:
            return set()
        if isinstance(self.span_store, PostgresSpanStore):
            raise PermissionError(
                "Durable principal ownership requires SQLite owner store; "
                "Postgres owner table unsupported in local_single_writer profile"
            )
        if self._owner_db_path:
            from hbllm.persistence.sqlite_profiles import open_connection

            with closing(
                open_connection(self._owner_db_path, profile="event_log", isolation_level=None)
            ) as conn:
                rows = conn.execute(
                    "SELECT doc_id FROM large_io_doc_owners "
                    "WHERE tenant_id = ? AND (owner_principal_id = ? OR visibility = 'public')",
                    (tenant_id, clean_pid),
                ).fetchall()
            return {str(r[0]) for r in rows}
        with self._lock:
            return {
                doc_id
                for (tid, doc_id), owner in self._doc_owners.items()
                if tid == tenant_id
                and (owner == clean_pid or self._doc_visibility.get((tid, doc_id)) == "public")
            }

    def forget_collection_document(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        principal_id: str = "",
        require_principal: bool = False,
    ) -> bool:
        """Delete a document owned by *principal_id* and purge ownership/index/claims state."""
        clean_pid = str(principal_id or "").strip()
        if require_principal and not clean_pid:
            raise PermissionError("Authenticated principal_id required")
        self._claim_or_verify_owner(tenant_id, doc_id, clean_pid, allow_claim=False)
        self.hybrid_index.remove_document(tenant_id, doc_id)
        self.hierarchical_index.remove_document(tenant_id, doc_id)
        self.claim_store.delete_document_claims(tenant_id, doc_id)
        deleted = bool(self.span_store.delete_document(tenant_id, doc_id))
        if self._owner_db_path:
            from hbllm.persistence.sqlite_profiles import open_connection

            with closing(
                open_connection(self._owner_db_path, profile="event_log", isolation_level=None)
            ) as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(
                        "DELETE FROM large_io_doc_owners WHERE tenant_id = ? AND doc_id = ?",
                        (tenant_id, doc_id),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO large_io_doc_tombstones "
                        "(tenant_id, doc_id, forgotten_by, forgotten_at) VALUES (?, ?, ?, ?)",
                        (tenant_id, doc_id, clean_pid, time.time()),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
        with self._lock:
            self._doc_owners.pop((tenant_id, doc_id), None)
            self._doc_visibility.pop((tenant_id, doc_id), None)
            self._doc_tombstones.add((tenant_id, doc_id))
        return deleted

    def revoke_public_visibility(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        principal_id: str,
        require_principal: bool = True,
    ) -> bool:
        """Revoke public sharing for *doc_id* (strictly owner-authorized)."""
        clean_pid = str(principal_id or "").strip()
        if require_principal and not clean_pid:
            raise PermissionError("Authenticated principal_id required")
        self._claim_or_verify_owner(tenant_id, doc_id, clean_pid, allow_claim=False)
        self._set_doc_visibility(tenant_id, doc_id, "private")
        return True

    def list_collection_documents(
        self,
        *,
        tenant_id: str,
        project_id: str = "default",
        collection_id: str = "default",
        as_of_date: str | None = None,
        include_superseded: bool = True,
        authorized_project_ids: Sequence[str] | None = None,
        principal_id: str = "",
        require_principal: bool = False,
    ) -> list[dict[str, Any]]:
        """Return authoritative ``DocumentManifest`` summaries for a collection."""
        self._check_project_auth(project_id, authorized_project_ids)
        clean_pid = str(principal_id or "").strip()
        if require_principal and not clean_pid:
            raise PermissionError("Authenticated principal_id required")
        same_db = (
            bool(self._owner_db_path)
            and getattr(self.span_store, "_db_path", None) == self._owner_db_path
        )
        if clean_pid and same_db and hasattr(self.span_store, "list_documents_for_principal"):
            manifests = self.span_store.list_documents_for_principal(
                tenant_id,
                clean_pid,
                project_id=project_id,
                collection_id=collection_id,
                authorized_project_ids=authorized_project_ids,
                as_of_date=as_of_date,
                include_superseded=include_superseded,
            )
            return [
                self._manifest_to_dict(m)
                for m in manifests
                if (tenant_id, m.doc_id) not in self._doc_tombstones
            ]
        owned_doc_ids = self._get_owned_doc_ids(tenant_id, clean_pid) if clean_pid else None
        manifests = self.span_store.list_documents(
            tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            authorized_project_ids=authorized_project_ids,
            as_of_date=as_of_date,
            include_superseded=include_superseded,
        )
        if owned_doc_ids is not None:
            manifests = [m for m in manifests if m.doc_id in owned_doc_ids]
        return [self._manifest_to_dict(m) for m in manifests]

    def ingest_collection_document(
        self,
        *,
        tenant_id: str,
        project_id: str = "default",
        collection_id: str = "default",
        doc_id: str,
        content: str | bytes,
        revision_id: str = "rev-1",
        doc_lineage_id: str = "",
        effective_from: str | None = None,
        effective_until: str | None = None,
        approval_status: ApprovalStatus | str = ApprovalStatus.APPROVED,
        approved_at: str | None = None,
        supersedes_doc_id: str | None = None,
        amends_doc_id: str | None = None,
        amended_clauses: Sequence[str] = (),
        doc_metadata: Mapping[str, Any] | None = None,
        target_span_bytes: int = 6144,
        min_span_bytes: int = 2048,
        overlap_bytes: int = 256,
        authorized_project_ids: Sequence[str] | None = None,
        rebuild_collection_graph: bool = True,
        principal_id: str = "",
        visibility: str = "private",
    ) -> dict[str, Any]:
        """Ingest an enterprise document into an authorized collection with immutability & owner ACL."""
        self._check_project_auth(project_id, authorized_project_ids)
        # Validate tombstone, approval_status, visibility, and content BEFORE any state mutation.
        if (tenant_id, doc_id) in self._doc_tombstones:
            raise ValueError(
                f"Document '{doc_id}' was previously forgotten; ingest under a new doc_id"
            )
        resolved_status = (
            approval_status
            if isinstance(approval_status, ApprovalStatus)
            else ApprovalStatus(str(approval_status).strip().lower())
        )
        clean_vis = ""
        if visibility:
            raw_vis = str(visibility).strip().lower()
            if raw_vis not in ("private", "public"):
                raise ValueError(
                    f"Unsupported visibility '{visibility}'; use 'private' or 'public'"
                )
            clean_vis = raw_vis
        if isinstance(content, bytes):
            content.decode("utf-8")
        elif not isinstance(content, str):
            raise TypeError(f"Document content must be str or bytes, got {type(content).__name__}")
        if not (content.strip() if isinstance(content, str) else content.strip()):
            raise ValueError(f"Document '{doc_id}' content must be non-empty")

        existing = self.span_store.get_document_manifest(tenant_id, doc_id)
        if existing is not None:
            # Verify ownership and immutability BEFORE staging, visibility mutation, or deletion.
            self._claim_or_verify_owner(tenant_id, doc_id, principal_id, allow_claim=False)
            if existing.is_immutable:
                raise ValueError(
                    f"Document '{doc_id}' (revision '{existing.revision_id}') is immutable "
                    f"with status '{existing.approval_status.value}'; ingest a new doc_id/revision instead"
                )
        else:
            self._claim_or_verify_owner(tenant_id, doc_id, principal_id, allow_claim=True)

        # Stage replacement completely under an isolated doc_id, keeping live_doc_id untouched
        # (exact span IDs, chunk layout, content_hash & bytes) on any failure or process crash.
        stage_doc_id = f"__stage_{uuid.uuid4().hex[:10]}_{doc_id}"
        try:
            ingest_text(
                self.span_store,
                content,
                tenant_id=tenant_id,
                doc_id=stage_doc_id,
                target_span_bytes=target_span_bytes,
                min_span_bytes=min_span_bytes,
                overlap_bytes=overlap_bytes,
                project_id=project_id,
                collection_id=collection_id,
                revision_id=revision_id,
                doc_lineage_id=doc_lineage_id or doc_id,
                effective_from=effective_from,
                effective_until=effective_until,
                approval_status=resolved_status,
                approved_at=approved_at,
                supersedes_doc_id=supersedes_doc_id,
                amends_doc_id=amends_doc_id,
                amended_clauses=tuple(amended_clauses),
                doc_metadata=dict(doc_metadata) if doc_metadata is not None else None,
            )
            same_db = (
                bool(self._owner_db_path)
                and getattr(self.span_store, "_db_path", None) == self._owner_db_path
            )
            swap_kwargs: dict[str, Any] = {
                "expect_absent": existing is None,
                "expected_revision_id": existing.revision_id if existing is not None else None,
                "expected_content_hash": existing.content_hash if existing is not None else None,
                "expected_approval_status": existing.approval_status
                if existing is not None
                else None,
            }
            if same_db:
                swap_kwargs["pending_derived_work"] = {
                    "kind": "collection",
                    "project_id": project_id,
                    "collection_id": collection_id,
                    "rebuild_collection_graph": bool(rebuild_collection_graph),
                }
            if same_db and clean_vis:
                swap_kwargs["visibility"] = clean_vis
                swap_kwargs["owner_principal_id"] = principal_id
                swap_kwargs["sync_owner_table"] = True
            manifest: DocumentManifest = self.span_store.swap_document_from_stage(
                tenant_id,
                stage_doc_id,
                doc_id,
                **swap_kwargs,
            )
        finally:
            self.span_store.delete_document(tenant_id, stage_doc_id)

        if clean_vis:
            if same_db:
                with self._lock:
                    self._doc_visibility[(tenant_id, doc_id)] = clean_vis
            else:
                self._set_doc_visibility(tenant_id, doc_id, clean_vis)

        doc_gen = self._get_doc_generation(tenant_id, doc_id)
        try:
            if existing is not None:
                # Refresh derived claims/indexes strictly AFTER atomic swap succeeds so a
                # conflicted/rejected writer NEVER deletes the active document's claims or indexes.
                self.claim_store.delete_document_claims(tenant_id, doc_id)
                self._index_remove_document(tenant_id, doc_id, doc_generation=doc_gen)
                self.hierarchical_index.remove_document(tenant_id, doc_id)

            for sp in self.span_store.list_document_spans(tenant_id, doc_id):
                txt = self.span_store.read_span_bytes(tenant_id, sp.span_id, include_overlap=True)
                if txt is not None:
                    self._index_upsert_span(
                        tenant_id=tenant_id,
                        span_id=sp.span_id,
                        doc_id=doc_id,
                        ordinal=sp.ordinal,
                        text=txt.decode("utf-8", errors="replace"),
                        symbols=sp.symbols,
                        section_path=sp.section_path,
                        doc_generation=doc_gen,
                    )

            col_manifests = self.span_store.list_documents(
                tenant_id,
                project_id=project_id,
                collection_id=collection_id,
                authorized_project_ids=authorized_project_ids,
                include_superseded=True,
            )
            indexed_claims = index_document_claims(
                self.span_store,
                self.claim_store,
                tenant_id=tenant_id,
                doc_id=doc_id,
                doc_ids_in_collection=frozenset(m.doc_id for m in col_manifests),
            )
            if rebuild_collection_graph:
                self.hierarchical_index.build_collection_from_span_store(
                    self.span_store,
                    tenant_id=tenant_id,
                    project_id=project_id,
                    collection_id=collection_id,
                    authorized_project_ids=authorized_project_ids,
                    candidate_extractor=self._candidate_extractor,
                )
        except Exception as exc:
            self._record_derived_work_error(
                tenant_id, doc_id, manifest.revision_id, manifest.content_hash, exc
            )
            raise
        if same_db:
            self._clear_derived_work(tenant_id, doc_id, manifest.revision_id, manifest.content_hash)

        existing_cols = {
            (c["project_id"], c["collection_id"])
            for c in self.audit_store.list_collections(tenant_id, project_id=project_id)
        }
        if (project_id, collection_id) not in existing_cols:
            now_ts = time.time()
            self.audit_store.upsert_collection(
                tenant_id,
                project_id,
                collection_id,
                collection_id,
                {},
                now_ts,
                now_ts,
            )

        return {
            **self._manifest_to_dict(manifest),
            "indexed_claim_count": len(indexed_claims),
        }

    def _build_conflict_record(
        self,
        *,
        project_id: str,
        collection_id: str,
        cf_dict: Mapping[str, Any],
        execution_id: str | None = None,
        source_revisions: Mapping[str, Mapping[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Construct a candidate conflict record in memory without persisting it."""
        conflict_id = str(cf_dict["conflict_id"])
        record: dict[str, Any] = {
            "conflict_id": conflict_id,
            "conflict_class": str(cf_dict["conflict_class"]),
            "doc_a": str(cf_dict["doc_a"]),
            "doc_b": str(cf_dict["doc_b"]),
            "span_a": str(cf_dict["span_a"]),
            "span_b": str(cf_dict["span_b"]),
            "claim_a_text": str(cf_dict["claim_a_text"]),
            "claim_b_text": str(cf_dict["claim_b_text"]),
            "canonical_unit": str(cf_dict["canonical_unit"]),
            "value_a_canonical": list(cf_dict.get("value_a_canonical", ())),
            "value_b_canonical": list(cf_dict.get("value_b_canonical", ())),
            "lineage_explanation": str(cf_dict["lineage_explanation"]),
            "reasoning_path": [list(e) for e in cf_dict.get("reasoning_path", ())],
            "requires_human_review": bool(cf_dict["requires_human_review"]),
            "project_id": project_id,
            "collection_id": collection_id,
            "execution_id": execution_id,
        }
        if source_revisions is not None:
            record["source_revisions"] = {k: dict(v) for k, v in source_revisions.items()}
        return record

    def _serialize_classified_conflict(
        self,
        *,
        tenant_id: str,
        project_id: str,
        collection_id: str,
        cf_dict: Mapping[str, Any],
        execution_id: str | None = None,
    ) -> dict[str, Any]:
        record = self._build_conflict_record(
            project_id=project_id,
            collection_id=collection_id,
            cf_dict=cf_dict,
            execution_id=execution_id,
        )
        conflict_id = str(record["conflict_id"])
        self.audit_store.upsert_conflict(tenant_id, record)
        stored = self.audit_store.get_conflict(tenant_id, conflict_id)
        return stored if stored is not None else record

    async def query_collection(
        self,
        *,
        tenant_id: str,
        project_id: str = "default",
        collection_id: str = "default",
        query: str,
        mode: NavigatorTaskMode | str = NavigatorTaskMode.LOCAL,
        as_of_date: str | None = None,
        include_superseded: bool = True,
        top_k: int = 8,
        max_hops: int = 3,
        max_items: int = 16,
        max_bundle_tokens: int = 4096,
        enum_pattern: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
        tolerance_policy: AcceptanceTolerancePolicy | None = None,
        use_transducer: bool = False,
        principal_id: str = "",
        require_principal: bool = False,
    ) -> dict[str, Any]:
        """Run a multi-document hydrated evidence query with pre-reasoning ACL enforcement."""
        self._check_project_auth(project_id, authorized_project_ids)
        clean_pid = str(principal_id or "").strip()
        if require_principal and not clean_pid:
            raise PermissionError("Authenticated principal_id required")
        same_db = (
            bool(self._owner_db_path)
            and getattr(self.span_store, "_db_path", None) == self._owner_db_path
        )
        pre_snap_by_id: dict[str, tuple[str, str]] | None = None
        if clean_pid:
            if same_db and hasattr(self.span_store, "list_documents_for_principal"):
                pre_manifests = self.span_store.list_documents_for_principal(
                    tenant_id,
                    clean_pid,
                    project_id=project_id,
                    collection_id=collection_id,
                    authorized_project_ids=authorized_project_ids,
                    include_superseded=True,
                )
                pre_manifests = [
                    m for m in pre_manifests if (tenant_id, m.doc_id) not in self._doc_tombstones
                ]
                owned_doc_ids: set[str] | None = {m.doc_id for m in pre_manifests}
                pre_snap_by_id = {m.doc_id: (m.revision_id, m.content_hash) for m in pre_manifests}
            else:
                owned_doc_ids = self._get_owned_doc_ids(tenant_id, clean_pid)
                pre_docs = self.span_store.list_documents(
                    tenant_id,
                    project_id=project_id,
                    collection_id=collection_id,
                    authorized_project_ids=authorized_project_ids,
                    include_superseded=True,
                )
                pre_snap_by_id = {
                    m.doc_id: (m.revision_id, m.content_hash)
                    for m in pre_docs
                    if m.doc_id in owned_doc_ids
                }
        else:
            owned_doc_ids = None
        nav_mode = (
            mode if isinstance(mode, NavigatorTaskMode) else NavigatorTaskMode(str(mode).lower())
        )
        t0 = time.perf_counter()
        execution_id = f"exec_{uuid.uuid4().hex[:12]}"

        bundle, budget_exhausted = self.navigator.navigate_collection(
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            query=query,
            mode=nav_mode,
            authorized_project_ids=authorized_project_ids,
            as_of_date=as_of_date,
            include_superseded=include_superseded,
            top_k=top_k,
            max_hops=max_hops,
            max_bundle_tokens=max_bundle_tokens,
            max_items=max_items,
            enum_pattern=enum_pattern,
            claim_store=self.claim_store,
            tolerance_policy=tolerance_policy,
            authorized_doc_ids=frozenset(owned_doc_ids) if owned_doc_ids is not None else None,
        )

        if clean_pid:
            if same_db and hasattr(self.span_store, "list_documents_for_principal"):
                manifests = self.span_store.list_documents_for_principal(
                    tenant_id,
                    clean_pid,
                    project_id=project_id,
                    collection_id=collection_id,
                    authorized_project_ids=authorized_project_ids,
                    include_superseded=True,
                )
                manifests = [
                    m for m in manifests if (tenant_id, m.doc_id) not in self._doc_tombstones
                ]
                post_owned_ids: set[str] | None = {m.doc_id for m in manifests}
            else:
                post_owned_ids = self._get_owned_doc_ids(tenant_id, clean_pid)
                manifests = self.span_store.list_documents(
                    tenant_id,
                    project_id=project_id,
                    collection_id=collection_id,
                    authorized_project_ids=authorized_project_ids,
                    include_superseded=True,
                )
                manifests = [m for m in manifests if m.doc_id in post_owned_ids]
            owned_doc_ids = post_owned_ids
        else:
            manifests = self.span_store.list_documents(
                tenant_id,
                project_id=project_id,
                collection_id=collection_id,
                authorized_project_ids=authorized_project_ids,
                include_superseded=True,
            )
        manifest_by_id = {m.doc_id: m for m in manifests}

        hydrated_items: list[dict[str, Any]] = []
        for it in bundle.items:
            if owned_doc_ids is not None and it.doc_id not in owned_doc_ids:
                continue
            m = manifest_by_id.get(it.doc_id)
            meta = m.doc_metadata if m is not None else {}
            probe_byte = (
                it.localized_byte_start
                if (it.localized_excerpt and it.localized_byte_start is not None)
                else it.byte_start
            )
            page_no = self._resolve_page_number(meta, probe_byte)
            hydrated_items.append(
                {
                    "span_id": it.span_id,
                    "doc_id": it.doc_id,
                    "revision_id": m.revision_id if m is not None else "",
                    "doc_lineage_id": m.effective_lineage_id if m is not None else "",
                    "approval_status": m.approval_status.value if m is not None else "",
                    "effective_from": m.effective_from if m is not None else None,
                    "page_number": page_no,
                    "clause_ref": it.clause_ref,
                    "section_path": list(it.section_path),
                    "byte_start": it.byte_start,
                    "byte_end": it.byte_end,
                    "localized_byte_start": it.localized_byte_start,
                    "localized_byte_end": it.localized_byte_end,
                    "content_hash": it.content_hash,
                    "excerpt": it.localized_excerpt or it.text_excerpt,
                    "localized_excerpt": it.localized_excerpt,
                    "full_span_excerpt": it.text_excerpt,
                    "score": round(float(it.score), 4),
                    "reasons": list(it.reasons),
                }
            )

        raw_classified = bundle.provenance_summary.get("classified_conflicts", ())
        if owned_doc_ids is not None:
            raw_classified = tuple(
                cf
                for cf in raw_classified
                if str(cf.get("doc_a", "")) in owned_doc_ids
                and str(cf.get("doc_b", "")) in owned_doc_ids
            )
        # Build candidate conflicts in memory; do NOT persist until snapshot validation passes.
        conflicts = [
            self._build_conflict_record(
                project_id=project_id,
                collection_id=collection_id,
                cf_dict=cf,
                execution_id=execution_id,
            )
            for cf in raw_classified
        ]
        enum_records = list(bundle.enumerated_records)
        if owned_doc_ids is not None:
            enum_records = [r for r in enum_records if str(r.get("doc_id", "")) in owned_doc_ids]
        reasoning_paths = (
            []
            if (owned_doc_ids is not None and not hydrated_items)
            else [
                [[str(src), str(rel), str(dst)] for src, rel, dst in path]
                for path in bundle.graph_paths
            ]
        )
        # Revalidate that every referenced document remained authorized AND unchanged
        # (revision_id, content_hash) across navigation/hydration before persisting conflicts,
        # building output, invoking any reasoning provider, or persisting the audit record.
        snapshot_stale = False
        expected_ref_revisions: dict[str, tuple[str, str]] = {}
        ref_ids: set[str] = set()
        for it_d in hydrated_items:
            if it_d.get("doc_id"):
                ref_ids.add(str(it_d["doc_id"]))
        for cf_d in conflicts:
            if cf_d.get("doc_a"):
                ref_ids.add(str(cf_d["doc_a"]))
            if cf_d.get("doc_b"):
                ref_ids.add(str(cf_d["doc_b"]))
        for er_d in enum_records:
            if er_d.get("doc_id"):
                ref_ids.add(str(er_d["doc_id"]))
        for rid in ref_ids:
            cur_m = manifest_by_id.get(rid)
            if cur_m is not None:
                expected_ref_revisions[rid] = (cur_m.revision_id, cur_m.content_hash)
        if pre_snap_by_id is not None and owned_doc_ids is not None:
            for rid in ref_ids:
                cur_m = manifest_by_id.get(rid)
                if (
                    rid not in owned_doc_ids
                    or (tenant_id, rid) in self._doc_tombstones
                    or cur_m is None
                    or pre_snap_by_id.get(rid) != (cur_m.revision_id, cur_m.content_hash)
                ):
                    snapshot_stale = True
                    break
            if snapshot_stale:
                hydrated_items = []
                conflicts = []
                enum_records = []
                reasoning_paths = []
                expected_ref_revisions = {}
        acl_filtered_all = (
            owned_doc_ids is not None and not hydrated_items and not conflicts and not enum_records
        )

        tokens_used = 0
        provider_id = "pure-hcir"
        abstained = bundle.abstained or acl_filtered_all
        abstention_reason = (
            "no_authorized_evidence_for_principal" if acl_filtered_all else bundle.abstention_reason
        )
        confidence = 0.0 if acl_filtered_all else float(bundle.confidence)
        if abstained:
            answer_text = f"[ABSTAINED] {abstention_reason}"
        else:
            # Attach source_revisions in memory; defer ALL persistence until atomic commit below.
            for rec in conflicts:
                src_revs: dict[str, dict[str, str]] = {}
                for dk in ("doc_a", "doc_b"):
                    did = str(rec.get(dk, ""))
                    if did and did in manifest_by_id:
                        cm = manifest_by_id[did]
                        src_revs[did] = {
                            "revision_id": cm.revision_id,
                            "content_hash": cm.content_hash,
                        }
                if src_revs:
                    rec["source_revisions"] = src_revs
            brief_lines = [
                f"[{item['doc_id']}@{item['revision_id']}] {item['excerpt'].strip()}"
                for item in hydrated_items
            ]
            for cf in conflicts:
                brief_lines.append(
                    f"[{cf['conflict_class']}] {cf['doc_a']} vs {cf['doc_b']}: {cf['lineage_explanation']}"
                )
            if not brief_lines and enum_records:
                brief_lines = [f"[ENUM {rec['doc_id']}] {rec['line']}" for rec in enum_records]
            answer_text = "\n".join(brief_lines) or (
                bundle.render_compact_brief(max_chars=4000) if owned_doc_ids is None else ""
            )

            if use_transducer and self._cognition_provider is not None:
                req = CognitionRequest(
                    intent="realize_collection_evidence",
                    cognitive_state_summary={
                        "query": query,
                        "project_id": project_id,
                        "collection_id": collection_id,
                        "task_mode": nav_mode.value,
                        "coverage_score": bundle.coverage_score,
                        "conflicts": [cf["lineage_explanation"] for cf in conflicts[:8]],
                        "brief": answer_text[:4000],
                    },
                    evidence_refs=[item["span_id"] for item in hydrated_items],
                    constraints=[
                        "Stay strictly grounded in cited spans and conflict classifications."
                    ],
                    reasoning_budget_tokens=min(8192, max_bundle_tokens + 2048),
                )
                thought = await self._cognition_provider.reason(req)
                if thought.conclusion:
                    answer_text = thought.conclusion
                tokens_used = int(thought.tokens_used)
                provider_id = thought.provider_id or "bounded-transducer"
                if thought.confidence > 0:
                    confidence = float(thought.confidence)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        response = {
            "execution_id": execution_id,
            "tenant_id": tenant_id,
            "project_id": project_id,
            "collection_id": collection_id,
            "as_of_date": as_of_date,
            "mode": nav_mode.value,
            "answer": answer_text,
            "abstained": abstained,
            "abstention_reason": abstention_reason,
            "confidence": round(confidence, 4),
            "provider_used": provider_id,
            "evidence": hydrated_items,
            "reasoning_paths": reasoning_paths,
            "conflicts": conflicts,
            "enumerated_records": enum_records,
            "metrics": {
                "latency_ms": latency_ms,
                "partitions_scanned": bundle.partitions_scanned,
                "total_partitions": bundle.total_partitions,
                "coverage_score": bundle.coverage_score,
                "completeness_satisfied": bundle.completeness_satisfied,
                "budget_exhausted": budget_exhausted,
                "llm_tokens_used": tokens_used,
            },
        }
        doc_revisions = {
            m.doc_id: {"revision_id": m.revision_id, "content_hash": m.content_hash}
            for m in manifests
        }
        exec_payload = {
            **response,
            "include_superseded": include_superseded,
            "principal_id": clean_pid,
            "doc_revisions": doc_revisions,
        }
        if (
            not abstained
            and conflicts
            and hasattr(self.audit_store, "commit_execution_and_conflicts")
        ):
            committed, persisted_conflicts = self.audit_store.commit_execution_and_conflicts(
                tenant_id,
                execution_id,
                project_id,
                collection_id,
                query,
                nav_mode.value,
                time.time(),
                exec_payload,
                conflicts,
                expected_revisions=expected_ref_revisions or None,
                principal_id=clean_pid,
            )
            if committed:
                response["conflicts"] = persisted_conflicts
                return response
            # Concurrent writer changed revision/hash/ACL before commit: fail closed without
            # mutating any conflict row (5409a4b6 P1).
            response["abstained"] = True
            response["abstention_reason"] = "no_authorized_evidence_for_principal"
            response["answer"] = "[ABSTAINED] no_authorized_evidence_for_principal"
            response["confidence"] = 0.0
            response["evidence"] = []
            response["conflicts"] = []
            response["enumerated_records"] = []
            response["reasoning_paths"] = []
            exec_payload = {
                **response,
                "include_superseded": include_superseded,
                "principal_id": clean_pid,
                "doc_revisions": doc_revisions,
            }
        self.audit_store.save_execution(
            tenant_id,
            execution_id,
            project_id,
            collection_id,
            query,
            nav_mode.value,
            time.time(),
            exec_payload,
        )
        return response

    def list_collection_conflicts(
        self,
        *,
        tenant_id: str,
        project_id: str = "default",
        collection_id: str = "default",
        as_of_date: str | None = None,
        include_superseded: bool = True,
        conflict_class: ConflictClassification | str | None = None,
        doc_id: str | None = None,
        requires_human_review: bool | None = None,
        authorized_project_ids: Sequence[str] | None = None,
        tolerance_policy: AcceptanceTolerancePolicy | None = None,
        principal_id: str = "",
        require_principal: bool = False,
    ) -> list[dict[str, Any]]:
        """Analyze and return classified conflicts across an authorized project collection."""
        self._check_project_auth(project_id, authorized_project_ids)
        clean_pid = str(principal_id or "").strip()
        if require_principal and not clean_pid:
            raise PermissionError("Authenticated principal_id required")
        auth_docs = frozenset(self._get_owned_doc_ids(tenant_id, clean_pid)) if clean_pid else None
        target_cls = (
            conflict_class.value
            if isinstance(conflict_class, ConflictClassification)
            else (str(conflict_class).strip().lower() if conflict_class else None)
        )
        analyzer = CollectionConflictAnalyzer()
        _claims, classified = analyzer.analyze_collection(
            self.span_store,
            tenant_id=tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            authorized_project_ids=authorized_project_ids,
            as_of_date=as_of_date,
            include_superseded=include_superseded,
            hierarchical_index=self.hierarchical_index,
            claim_store=self.claim_store,
            tolerance_policy=tolerance_policy,
            authorized_doc_ids=auth_docs,
        )
        out: list[dict[str, Any]] = []
        for cf in classified:
            rec = self._serialize_classified_conflict(
                tenant_id=tenant_id,
                project_id=project_id,
                collection_id=collection_id,
                cf_dict={
                    "conflict_id": cf.conflict_id,
                    "conflict_class": cf.conflict_class.value,
                    "doc_a": cf.doc_a,
                    "doc_b": cf.doc_b,
                    "span_a": cf.span_a,
                    "span_b": cf.span_b,
                    "claim_a_text": cf.claim_a_text,
                    "claim_b_text": cf.claim_b_text,
                    "canonical_unit": cf.canonical_unit,
                    "value_a_canonical": cf.value_a_canonical,
                    "value_b_canonical": cf.value_b_canonical,
                    "lineage_explanation": cf.lineage_explanation,
                    "reasoning_path": cf.reasoning_path,
                    "requires_human_review": cf.requires_human_review,
                },
            )
            if target_cls is not None and rec["conflict_class"] != target_cls:
                continue
            if doc_id is not None and doc_id not in (rec["doc_a"], rec["doc_b"]):
                continue
            if requires_human_review is not None and bool(rec["requires_human_review"]) != bool(
                requires_human_review
            ):
                continue
            out.append(rec)
        return out

    def get_known_conflict(
        self,
        *,
        tenant_id: str,
        conflict_id: str,
        authorized_project_ids: Sequence[str] | None = None,
        principal_id: str = "",
        require_principal: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch a persisted classified conflict owned by *tenant_id* and authorized for principal."""
        clean_pid = str(principal_id or "").strip()
        if require_principal and not clean_pid:
            raise PermissionError("Authenticated principal_id required")
        rec = self.audit_store.get_conflict(tenant_id, conflict_id)
        if rec is None:
            return None
        self._check_project_auth(str(rec.get("project_id", "default")), authorized_project_ids)
        if clean_pid:
            auth_docs = self._get_owned_doc_ids(tenant_id, clean_pid)
            doc_a = str(rec.get("doc_a", ""))
            doc_b = str(rec.get("doc_b", ""))
            if (
                doc_a not in auth_docs
                or doc_b not in auth_docs
                or (tenant_id, doc_a) in self._doc_tombstones
                or (tenant_id, doc_b) in self._doc_tombstones
            ):
                raise PermissionError("Cross-principal conflict access denied")
        return rec

    def attach_conflict_intervention(
        self,
        *,
        tenant_id: str,
        conflict_id: str,
        intervention_id: str,
        authorized_project_ids: Sequence[str] | None = None,
        principal_id: str = "",
        require_principal: bool = False,
    ) -> bool:
        """Persist the ADR 010 ``intervention_id`` linked to an escalated conflict."""
        clean_pid = str(principal_id or "").strip()
        if require_principal and not clean_pid:
            raise PermissionError("Authenticated principal_id required")
        rec = self.audit_store.get_conflict(tenant_id, conflict_id)
        if rec is None:
            return False
        self._check_project_auth(str(rec.get("project_id", "default")), authorized_project_ids)
        if clean_pid:
            auth_docs = self._get_owned_doc_ids(tenant_id, clean_pid)
            doc_a = str(rec.get("doc_a", ""))
            doc_b = str(rec.get("doc_b", ""))
            if (
                doc_a not in auth_docs
                or doc_b not in auth_docs
                or (tenant_id, doc_a) in self._doc_tombstones
                or (tenant_id, doc_b) in self._doc_tombstones
            ):
                raise PermissionError("Cross-principal conflict escalation denied")
        return self.audit_store.attach_conflict_intervention(
            tenant_id, conflict_id, intervention_id
        )

    def get_execution_record(
        self,
        *,
        tenant_id: str,
        execution_id: str,
        authorized_project_ids: Sequence[str] | None = None,
        principal_id: str = "",
        require_principal: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch a persisted evidence execution audit & replay record authorized for principal."""
        clean_pid = str(principal_id or "").strip()
        if require_principal and not clean_pid:
            raise PermissionError("Authenticated principal_id required")
        rec = self.audit_store.get_execution(tenant_id, execution_id)
        if rec is None:
            return None
        self._check_project_auth(str(rec.get("project_id", "default")), authorized_project_ids)
        if clean_pid:
            rec_pid = str(rec.get("principal_id") or "")
            if not rec_pid:
                raise PermissionError(
                    "Legacy unowned execution record cannot be replayed by principal"
                )
            if rec_pid != clean_pid:
                raise PermissionError("Cross-principal execution replay denied")
            auth_docs = self._get_owned_doc_ids(tenant_id, clean_pid)
            referenced_docs: set[str] = set()
            for item in rec.get("evidence") or ():
                if isinstance(item, dict) and item.get("doc_id"):
                    referenced_docs.add(str(item["doc_id"]))
            for cf in rec.get("conflicts") or ():
                if isinstance(cf, dict):
                    if cf.get("doc_a"):
                        referenced_docs.add(str(cf["doc_a"]))
                    if cf.get("doc_b"):
                        referenced_docs.add(str(cf["doc_b"]))
            for er in rec.get("enumerated_records") or ():
                if isinstance(er, dict) and er.get("doc_id"):
                    referenced_docs.add(str(er["doc_id"]))
            doc_revs = (
                rec.get("doc_revisions") if isinstance(rec.get("doc_revisions"), dict) else {}
            )
            referenced_docs.update(str(k) for k in doc_revs.keys() if k)

            def _collect_path_docs(obj: Any) -> None:
                if isinstance(obj, str):
                    prefix = f"doc::{tenant_id}::"
                    if obj.startswith(prefix):
                        did = obj[len(prefix) :].split("::", 1)[0].strip()
                        if did:
                            referenced_docs.add(did)
                elif isinstance(obj, (list, tuple)):
                    for elem in obj:
                        _collect_path_docs(elem)

            _collect_path_docs(rec.get("reasoning_paths") or ())
            for ref_doc in referenced_docs:
                if ref_doc not in auth_docs or (tenant_id, ref_doc) in self._doc_tombstones:
                    raise PermissionError(
                        "Execution replay denied: referenced evidence revoked or unauthorized"
                    )
                if ref_doc not in doc_revs:
                    raise PermissionError(
                        "Execution replay denied: missing document revision snapshot"
                    )
                live_m = self.span_store.get_document_manifest(tenant_id, ref_doc)
                snap = doc_revs[ref_doc]
                if (
                    live_m is None
                    or live_m.revision_id != snap.get("revision_id")
                    or live_m.content_hash != snap.get("content_hash")
                ):
                    raise PermissionError(
                        "Execution replay denied: referenced document revision/content changed"
                    )
        return rec


def build_artifact_blueprint_from_dicts(
    *,
    blueprint_id: str,
    tenant_id: str,
    doc_id: str,
    title: str,
    target_format: str = "markdown",
    units_spec: Sequence[dict[str, Any]],
) -> ArtifactBlueprint:
    """Helper converting JSON API payloads into typed ``ArtifactBlueprint`` instances."""
    specs = tuple(
        ArtifactUnitSpec(
            unit_id=str(u["unit_id"]),
            title=str(u.get("title", u["unit_id"])),
            ordinal=int(u.get("ordinal", idx)),
            artifact_format=ArtifactFormat(str(u.get("artifact_format", target_format)).lower()),
            dependencies=tuple(str(d) for d in (u.get("dependencies") or ())),
            target_tokens_est=int(u.get("target_tokens_est", 512)),
            exported_symbols=tuple(str(s) for s in (u.get("exported_symbols") or ())),
            exported_types=tuple(str(t) for t in (u.get("exported_types") or ())),
            api_endpoints=tuple(str(e) for e in (u.get("api_endpoints") or ())),
            required_claims=tuple(str(c) for c in (u.get("required_claims") or ())),
            spec_text=str(u.get("spec_text", "")),
            file_path=str(u.get("file_path", "")),
        )
        for idx, u in enumerate(units_spec)
    )
    return ArtifactBlueprint(
        blueprint_id=blueprint_id,
        tenant_id=tenant_id,
        doc_id=doc_id,
        title=title,
        target_format=ArtifactFormat(str(target_format).lower()),
        units=specs,
    )
