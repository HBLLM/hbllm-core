"""Multi-Tenant Incremental Hybrid Span Search Index with Rust + Python Parity (Phase P0-B/C).

Provides exact substring, identifier/symbol inverted postings, Okapi BM25 lexical scoring,
statistical TF-IDF sparse cosine, and optional dense-vector cosine fused with Reciprocal
Rank Fusion (RRF), backed by Rust `hbllm_semantic_search.NativeHybridSpanIndex` with
identical pure-Python parity fallback.
"""

from __future__ import annotations

import heapq
import json
import math
import re
import sqlite3
import threading
import unicodedata
from array import array
from collections import defaultdict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from hbllm.persistence.sqlite_profiles import open_connection

try:
    from hbllm_semantic_search import (  # type: ignore[import-not-found]
        NativeHybridSpanIndex as _RustHybridSpanIndex,
    )
except ImportError:
    _RustHybridSpanIndex = None

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_COMBINING_CATEGORIES = frozenset({"Mn", "Mc", "Me"})
_RRF_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("exact", 1.5),
    ("symbol", 1.25),
    ("bm25", 1.0),
    ("sparse", 0.75),
    ("dense", 1.0),
)


def _iter_word_tokens(text: str) -> list[str]:
    """Extract Unicode-aware word/identifier tokens matching Rust ``[\\p{L}\\p{M}\\p{N}_]+``."""
    if not text:
        return []
    if text.isascii():
        return _TOKEN_RE.findall(text)
    tokens: list[str] = []
    cur: list[str] = []
    for ch in text:
        if ch == "_" or ch.isalnum() or unicodedata.category(ch) in _COMBINING_CATEGORIES:
            cur.append(ch)
        elif cur:
            tokens.append("".join(cur))
            cur.clear()
    if cur:
        tokens.append("".join(cur))
    return tokens


def _tokenize_lower(text: str) -> list[str]:
    return [tok.lower() for tok in _iter_word_tokens(text)]


def _split_identifier_parts(ident: str) -> list[str]:
    parts: list[str] = []
    low_full = ident.lower()
    if low_full:
        parts.append(low_full)
    for seg in ident.split("_"):
        if not seg:
            continue
        low = seg.lower()
        if low not in parts:
            parts.append(low)
        cur: list[str] = []
        for ch in seg:
            if ch.isupper() and cur:
                p = "".join(cur).lower()
                if len(p) >= 2 and p not in parts:
                    parts.append(p)
                cur.clear()
            cur.append(ch)
        if cur:
            p = "".join(cur).lower()
            if len(p) >= 2 and p not in parts:
                parts.append(p)
    return parts


def _extract_symbol_keys(symbols: Sequence[str], text: str) -> tuple[str, ...]:
    keys: set[str] = set()
    for sym in symbols:
        keys.update(_split_identifier_parts(sym))
    for tok in _iter_word_tokens(text):
        if "_" in tok or any(ch.isupper() for ch in tok[1:]):
            keys.update(_split_identifier_parts(tok))
    return tuple(sorted(keys))


def _l2_norm(vec: Sequence[float]) -> float:
    return math.sqrt(sum(float(x) * float(x) for x in vec))


@dataclass(frozen=True)
class SpanSearchHit:
    """Ranked span retrieval result with exact provenance and per-channel signal scores."""

    span_id: str
    tenant_id: str
    doc_id: str
    ordinal: int
    score: float
    signals: dict[str, float]
    exact_offset: int | None = None
    section_path: tuple[str, ...] = ()


@runtime_checkable
class DenseVectorIndex(Protocol):
    """Optional external dense-embedding plugin interface (`Decision 2`, not required by core)."""

    def encode_span(self, text: str) -> Sequence[float]: ...

    def encode_query(self, query_text: str) -> Sequence[float]: ...


@dataclass
class _PySpanEntry:
    span_id: str
    doc_id: str
    ordinal: int
    text_raw: str
    text_lower: str
    symbols_exact: frozenset[str]
    symbols_lower: frozenset[str]
    tf: dict[str, int]
    doc_len: int
    sym_keys: tuple[str, ...]
    dense_vec: tuple[float, ...]
    dense_norm: float
    active: bool = True


def _score_candidate_entries(
    entries: Sequence[tuple[Any, _PySpanEntry]],
    query_text: str,
    query_vec: Sequence[float] | None,
    doc_filter: str | None,
    top_k: int,
    n_docs: float,
    avgdl: float,
    term_dfs: dict[str, int],
    doc_ids: frozenset[str] | None = None,
) -> list[tuple[str, str, int, float, float, float, float, float, float, int | None]]:
    """Score candidate span entries across exact, symbol, BM25, TF-IDF sparse, and dense channels."""
    if n_docs <= 0 or top_k <= 0 or not entries:
        return []
    if doc_ids is not None and not doc_ids:
        return []
    q_trim = query_text.strip()
    q_tokens = _tokenize_lower(q_trim)
    q_lower = q_trim.lower()
    qv_norm = _l2_norm(query_vec) if query_vec else 0.0

    q_tf: dict[str, int] = {}
    for tok in q_tokens:
        q_tf[tok] = q_tf.get(tok, 0) + 1

    sym_parts: list[str] = []
    for tok in _iter_word_tokens(q_trim):
        for p in _split_identifier_parts(tok):
            if p not in sym_parts:
                sym_parts.append(p)

    q_total = float(max(1, len(q_tokens)))
    bm25_idfs: dict[str, float] = {}
    sparse_q_weights: dict[str, float] = {}
    for term, qcnt in q_tf.items():
        df = float(term_dfs.get(term, 0))
        bm25_idfs[term] = max(0.0, math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0))
        tfidf_idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
        sparse_q_weights[term] = (float(qcnt) / q_total) * tfidf_idf
    sparse_q_norm = math.sqrt(sum(v * v for v in sparse_q_weights.values()))

    k1, b = 1.5, 0.75
    by_slot: dict[Any, _PySpanEntry] = {}
    scored: dict[Any, tuple[float, float, float, float, float]] = {}
    exact_offsets: dict[Any, int | None] = {}

    for slot, rec in entries:
        if not rec.active:
            continue
        if doc_filter is not None and rec.doc_id != doc_filter:
            continue
        if doc_ids is not None and rec.doc_id not in doc_ids:
            continue
        by_slot[slot] = rec

        exact_score = 0.0
        exact_offset: int | None = None
        if q_trim:
            pos = rec.text_raw.find(q_trim)
            if pos != -1:
                cnt = min(5, rec.text_raw.count(q_trim))
                exact_score = 2.0 + 0.1 * float(cnt)
                exact_offset = pos
            else:
                pos_low = rec.text_lower.find(q_lower)
                if pos_low != -1:
                    cnt = min(5, rec.text_lower.count(q_lower))
                    exact_score = 1.0 + 0.1 * float(cnt)
                    exact_offset = pos_low

        sym_score = 0.0
        if sym_parts:
            hits = sum(1 for sq in sym_parts if sq in rec.symbols_lower or sq in rec.sym_keys)
            if hits > 0:
                sym_score = float(hits) / float(len(sym_parts))
                if q_trim in rec.symbols_exact:
                    sym_score += 1.0
                elif q_lower in rec.symbols_lower:
                    sym_score += 0.5

        bm25_score = 0.0
        dl_norm = 1.0 - b + b * (float(rec.doc_len) / avgdl)
        for term, idf in bm25_idfs.items():
            tf_raw = rec.tf.get(term, 0)
            if tf_raw > 0:
                tf_f = float(tf_raw)
                bm25_score += idf * ((tf_f * (k1 + 1.0)) / (tf_f + k1 * dl_norm))

        sparse_score = 0.0
        if sparse_q_norm > 0.0 and rec.doc_len > 0:
            dl_f = float(rec.doc_len)
            dot = 0.0
            d_norm_sq = 0.0
            for term, tf_raw in rec.tf.items():
                df = float(term_dfs.get(term, 1))
                idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
                w = (float(tf_raw) / dl_f) * idf
                d_norm_sq += w * w
                qw = sparse_q_weights.get(term)
                if qw is not None:
                    dot += w * qw
            d_norm = math.sqrt(d_norm_sq)
            if d_norm > 0.0:
                sparse_score = dot / (sparse_q_norm * d_norm + 1e-9)

        dense_score = 0.0
        if query_vec is not None and qv_norm > 0.0 and rec.dense_norm > 0.0:
            if len(rec.dense_vec) == len(query_vec):
                dot = sum(
                    float(x) * float(y) for x, y in zip(query_vec, rec.dense_vec, strict=True)
                )
                cos = dot / (qv_norm * rec.dense_norm + 1e-9)
                if cos > 0.0:
                    dense_score = cos

        if (
            exact_score > 0.0
            or sym_score > 0.0
            or bm25_score > 0.0
            or sparse_score > 0.0
            or dense_score > 0.0
        ):
            scored[slot] = (exact_score, sym_score, bm25_score, sparse_score, dense_score)
            exact_offsets[slot] = exact_offset

    if not scored:
        return []

    rrf_totals: dict[Any, float] = {slot: 0.0 for slot in scored}
    for ch_idx, (_name, weight) in enumerate(_RRF_WEIGHTS):
        ranked = [(slot, tup[ch_idx]) for slot, tup in scored.items() if tup[ch_idx] > 0.0]
        ranked.sort(key=lambda item: (-item[1], by_slot[item[0]].ordinal, by_slot[item[0]].span_id))
        for rank0, (slot, _) in enumerate(ranked):
            rrf_totals[slot] += weight / (60.0 + float(rank0) + 1.0)

    rows = [
        (
            by_slot[slot].span_id,
            by_slot[slot].doc_id,
            by_slot[slot].ordinal,
            total,
            scored[slot][0],
            scored[slot][1],
            scored[slot][2],
            scored[slot][3],
            scored[slot][4],
            exact_offsets[slot],
        )
        for slot, total in rrf_totals.items()
    ]
    rows.sort(key=lambda r: (-r[3], -r[4], r[2], r[0]))
    return rows[:top_k]


class _PyTenantIndex:
    def __init__(self) -> None:
        self.spans: list[_PySpanEntry] = []
        self.id_to_slot: dict[str, int] = {}
        self.doc_slots: dict[str, list[int]] = defaultdict(list)
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.symbol_postings: dict[str, set[int]] = defaultdict(set)
        self.doc_freqs: dict[str, int] = defaultdict(int)
        self.active_count: int = 0
        self.total_doc_len: int = 0

    def remove_slot(self, slot: int) -> None:
        if slot >= len(self.spans) or not self.spans[slot].active:
            return
        rec = self.spans[slot]
        rec.active = False
        self.active_count = max(0, self.active_count - 1)
        self.total_doc_len = max(0, self.total_doc_len - rec.doc_len)
        self.id_to_slot.pop(rec.span_id, None)

        for term in list(rec.tf):
            pmap = self.postings.get(term)
            if pmap is not None:
                pmap.pop(slot, None)
                if not pmap:
                    self.postings.pop(term, None)
            df = self.doc_freqs.get(term, 0)
            if df <= 1:
                self.doc_freqs.pop(term, None)
            else:
                self.doc_freqs[term] = df - 1

        for sym in rec.sym_keys:
            sset = self.symbol_postings.get(sym)
            if sset is not None:
                sset.discard(slot)
                if not sset:
                    self.symbol_postings.pop(sym, None)

        # Release retained string/vector payloads on tombstoned slot
        rec.text_raw = ""
        rec.text_lower = ""
        rec.symbols_exact = frozenset()
        rec.symbols_lower = frozenset()
        rec.tf.clear()
        rec.sym_keys = ()
        rec.dense_vec = ()
        rec.dense_norm = 0.0
        rec.doc_len = 0

    def upsert(
        self,
        span_id: str,
        doc_id: str,
        ordinal: int,
        text: str,
        symbols: Sequence[str],
        dense_vec: Sequence[float],
    ) -> None:
        old_slot = self.id_to_slot.get(span_id)
        if old_slot is not None:
            self.remove_slot(old_slot)

        tokens = _tokenize_lower(text)
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        doc_len = len(tokens)
        sym_keys = _extract_symbol_keys(symbols, text)
        dv = tuple(float(x) for x in dense_vec)

        slot = len(self.spans)
        rec = _PySpanEntry(
            span_id=span_id,
            doc_id=doc_id,
            ordinal=ordinal,
            text_raw=text,
            text_lower=text.lower(),
            symbols_exact=frozenset(symbols),
            symbols_lower=frozenset(s.lower() for s in symbols),
            tf=tf,
            doc_len=doc_len,
            sym_keys=sym_keys,
            dense_vec=dv,
            dense_norm=_l2_norm(dv),
            active=True,
        )
        self.spans.append(rec)
        self.id_to_slot[span_id] = slot
        self.doc_slots[doc_id].append(slot)
        self.active_count += 1
        self.total_doc_len += doc_len

        for term, cnt in tf.items():
            self.doc_freqs[term] += 1
            self.postings[term][slot] = cnt
        for sk in sym_keys:
            self.symbol_postings[sk].add(slot)

    def remove_document(self, doc_id: str) -> int:
        slots = self.doc_slots.pop(doc_id, ())
        removed = 0
        for slot in slots:
            if slot < len(self.spans) and self.spans[slot].active:
                self.remove_slot(slot)
                removed += 1
        return removed

    def compact(self) -> int:
        """Reclaim tombstoned span slots and rebuild compact in-memory postings."""
        reclaimed = sum(1 for rec in self.spans if not rec.active)
        if reclaimed == 0:
            return 0
        self.spans = [rec for rec in self.spans if rec.active]
        self.id_to_slot.clear()
        self.doc_slots.clear()
        self.postings.clear()
        self.symbol_postings.clear()
        self.doc_freqs.clear()
        self.total_doc_len = 0
        for slot, rec in enumerate(self.spans):
            self.id_to_slot[rec.span_id] = slot
            self.doc_slots[rec.doc_id].append(slot)
            self.total_doc_len += rec.doc_len
            for term, cnt in rec.tf.items():
                self.doc_freqs[term] += 1
                self.postings[term][slot] = cnt
            for sk in rec.sym_keys:
                self.symbol_postings[sk].add(slot)
        self.active_count = len(self.spans)
        return reclaimed

    def query(
        self,
        query_text: str,
        top_k: int,
        query_vec: Sequence[float] | None,
        doc_filter: str | None,
        doc_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, str, int, float, float, float, float, float, float, int | None]]:
        if self.active_count == 0 or top_k <= 0:
            return []
        doc_set = frozenset(doc_ids) if doc_ids is not None else None
        if doc_set is not None and not doc_set:
            return []
        q_trim = query_text.strip()
        q_tokens = _tokenize_lower(q_trim)
        n_docs = float(self.active_count)
        avgdl = max(1.0, float(self.total_doc_len) / n_docs)

        candidates: set[int] = set()
        for tok in q_tokens:
            pmap = self.postings.get(tok)
            if pmap is not None:
                candidates.update(pmap.keys())
            smap = self.symbol_postings.get(tok)
            if smap is not None:
                candidates.update(smap)

        for tok in _iter_word_tokens(q_trim):
            for p in _split_identifier_parts(tok):
                smap = self.symbol_postings.get(p)
                if smap is not None:
                    candidates.update(smap)

        qv_norm = _l2_norm(query_vec) if query_vec else 0.0
        if (q_trim and not q_tokens) or qv_norm > 0.0:
            for slot, rec in enumerate(self.spans):
                if rec.active:
                    candidates.add(slot)

        if not candidates:
            return []

        return _score_candidate_entries(
            [(slot, self.spans[slot]) for slot in candidates],
            query_text,
            query_vec,
            doc_filter,
            top_k,
            n_docs,
            avgdl,
            self.doc_freqs,
            doc_ids=doc_set,
        )


class PythonHybridSpanIndex:
    """Pure-Python incremental multi-tenant hybrid span index (in-memory or SQLite-backed)."""

    def __init__(self, *, disk_index_path: Path | str | None = None) -> None:
        self._lock = threading.RLock()
        self._tenants: dict[str, _PyTenantIndex] = {}
        self._disk_path = Path(disk_index_path) if disk_index_path is not None else None
        self._conn: sqlite3.Connection | None = None
        self._batch_depth = 0
        self._has_legacy_postings = False
        self._tenant_stats_cache: dict[str, tuple[int, int]] = {}
        self._term_df_cache: dict[tuple[str, str], int] = {}
        self._total_active_cache: int | None = None
        self._last_data_version: int | None = None
        self._doc_generations: dict[tuple[str, str], int] = {}
        if self._disk_path is not None:
            self._conn = open_connection(
                self._disk_path,
                profile="bulk_training",
                check_same_thread=False,
            )
            self._init_disk_schema()

    def _init_disk_schema(self) -> None:
        assert self._conn is not None
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hybrid_spans (
                tenant_id TEXT NOT NULL,
                span_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                text_raw TEXT NOT NULL,
                symbols_json TEXT NOT NULL,
                section_path_json TEXT NOT NULL,
                dense_json TEXT NOT NULL,
                dense_blob BLOB,
                doc_len INTEGER NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (tenant_id, span_id)
            );
            CREATE INDEX IF NOT EXISTS idx_hybrid_spans_doc
                ON hybrid_spans (tenant_id, doc_id, active);
            CREATE TABLE IF NOT EXISTS hybrid_postings (
                tenant_id TEXT NOT NULL,
                term TEXT NOT NULL,
                span_id TEXT NOT NULL,
                tf INTEGER NOT NULL,
                PRIMARY KEY (tenant_id, term, span_id)
            );
            CREATE INDEX IF NOT EXISTS idx_hybrid_postings_span
                ON hybrid_postings (tenant_id, span_id);
            CREATE TABLE IF NOT EXISTS hybrid_symbol_postings (
                tenant_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                span_id TEXT NOT NULL,
                PRIMARY KEY (tenant_id, symbol, span_id)
            );
            CREATE INDEX IF NOT EXISTS idx_hybrid_sym_span
                ON hybrid_symbol_postings (tenant_id, span_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS hybrid_fts USING fts5(
                tenant_id UNINDEXED,
                span_id UNINDEXED,
                text_raw,
                tokenize='unicode61 tokenchars _'
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS hybrid_fts_vocab USING fts5vocab(hybrid_fts, row);
            CREATE TABLE IF NOT EXISTS hybrid_doc_generations (
                tenant_id TEXT NOT NULL,
                doc_id TEXT NOT NULL,
                generation INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (tenant_id, doc_id)
            );
            """
        )
        try:
            self._conn.execute("ALTER TABLE hybrid_spans ADD COLUMN dense_blob BLOB")
        except sqlite3.OperationalError:
            pass
        self._has_legacy_postings = (
            self._conn.execute("SELECT 1 FROM hybrid_postings LIMIT 1").fetchone() is not None
        )
        self._conn.commit()

    def _invalidate_disk_caches(self, tenant_id: str | None = None) -> None:
        self._total_active_cache = None
        if tenant_id is None:
            self._tenant_stats_cache.clear()
            self._term_df_cache.clear()
        else:
            self._tenant_stats_cache.pop(tenant_id, None)
            if self._term_df_cache:
                stale = [k for k in self._term_df_cache if k[0] == tenant_id]
                for k in stale:
                    del self._term_df_cache[k]

    def _maybe_commit(self) -> None:
        self._invalidate_disk_caches()
        if self._conn is not None and self._batch_depth == 0:
            self._conn.commit()

    @contextmanager
    def batch_writes(self) -> Iterator[None]:
        """Group multiple span upserts/updates into one exclusive SQLite tx (savepoint if nested)."""
        with self._lock:
            sp_name: str | None = None
            owns_tx = False
            prev_depth = self._batch_depth
            next_depth = prev_depth + 1
            if self._conn is not None:
                if self._conn.in_transaction or next_depth > 1:
                    sp_name = f"hbllm_batch_sp_{next_depth}"
                    self._conn.execute(f"SAVEPOINT {sp_name}")
                else:
                    self._conn.execute("BEGIN IMMEDIATE")
                    owns_tx = True
            self._batch_depth = next_depth
            completed = False
            try:
                yield
                completed = True
            finally:
                self._batch_depth = prev_depth
                if self._conn is not None:
                    try:
                        if completed:
                            if sp_name is not None:
                                self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                            elif owns_tx:
                                self._conn.commit()
                        else:
                            if sp_name is not None:
                                self._conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                                self._conn.execute(f"RELEASE SAVEPOINT {sp_name}")
                            elif owns_tx and self._conn.in_transaction:
                                self._conn.rollback()
                    except Exception:
                        if owns_tx and self._conn.in_transaction:
                            self._conn.rollback()
                        raise
                    finally:
                        self._invalidate_disk_caches()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def set_section_path(
        self, tenant_id: str, span_id: str, section_path: Sequence[str] | None
    ) -> None:
        if self._conn is None:
            return
        with self._lock:
            self._conn.execute(
                "UPDATE hybrid_spans SET section_path_json = ? WHERE tenant_id = ? AND span_id = ?",
                (json.dumps([str(p) for p in (section_path or ())]), tenant_id, span_id),
            )
            self._maybe_commit()

    def get_section_path(self, tenant_id: str, span_id: str) -> tuple[str, ...]:
        if self._conn is None:
            return ()
        with self._lock:
            row = self._conn.execute(
                "SELECT section_path_json FROM hybrid_spans WHERE tenant_id = ? AND span_id = ? AND active = 1",
                (tenant_id, span_id),
            ).fetchone()
            if not row:
                return ()
            return tuple(str(x) for x in json.loads(row[0]))

    def _accept_generation(self, tenant_id: str, doc_id: str, doc_generation: int | None) -> bool:
        """Return False if *doc_generation* is strictly older than the last applied generation."""
        if doc_generation is None:
            return True
        gen = int(doc_generation)
        if self._conn is not None:
            row = self._conn.execute(
                "SELECT generation FROM hybrid_doc_generations WHERE tenant_id = ? AND doc_id = ?",
                (tenant_id, doc_id),
            ).fetchone()
            cur = int(row[0]) if row is not None else -1
            if gen < cur:
                return False
            if gen > cur:
                self._conn.execute(
                    "INSERT INTO hybrid_doc_generations (tenant_id, doc_id, generation) "
                    "VALUES (?, ?, ?) "
                    "ON CONFLICT(tenant_id, doc_id) DO UPDATE SET "
                    "generation = MAX(hybrid_doc_generations.generation, excluded.generation)",
                    (tenant_id, doc_id, gen),
                )
            return True
        key = (tenant_id, doc_id)
        cur = self._doc_generations.get(key, -1)
        if gen < cur:
            return False
        if gen > cur:
            self._doc_generations[key] = gen
        return True

    def upsert_span(
        self,
        tenant_id: str,
        span_id: str,
        doc_id: str,
        ordinal: int,
        text: str,
        symbols: Sequence[str] = (),
        dense_vec: Sequence[float] = (),
        section_path: Sequence[str] | None = (),
        doc_generation: int | None = None,
    ) -> None:
        with self._lock:
            if self._conn is not None:
                # Prepare tokens/vectors BEFORE acquiring the SQLite write lock so no
                # competing connection can advance the generation between check and write.
                tokens = _tokenize_lower(text)
                doc_len = len(tokens)
                sym_keys = _extract_symbol_keys(symbols, text)
                dv = [float(x) for x in dense_vec]
                dv_blob = array("f", dv).tobytes() if dv else None
                symbols_json = json.dumps([str(s) for s in symbols])
                section_path_json = json.dumps([str(p) for p in (section_path or ())])
                started_tx = self._batch_depth == 0 and not self._conn.in_transaction
                if started_tx:
                    self._conn.execute("BEGIN IMMEDIATE")
                try:
                    if not self._accept_generation(tenant_id, doc_id, doc_generation):
                        if started_tx:
                            self._conn.rollback()
                        return
                    old_row = self._conn.execute(
                        "SELECT rowid FROM hybrid_spans WHERE tenant_id = ? AND span_id = ?",
                        (tenant_id, span_id),
                    ).fetchone()
                    if old_row is not None:
                        self._conn.execute("DELETE FROM hybrid_fts WHERE rowid = ?", (old_row[0],))
                        if self._has_legacy_postings:
                            self._conn.execute(
                                "DELETE FROM hybrid_postings WHERE tenant_id = ? AND span_id = ?",
                                (tenant_id, span_id),
                            )
                        self._conn.execute(
                            "DELETE FROM hybrid_symbol_postings WHERE tenant_id = ? AND span_id = ?",
                            (tenant_id, span_id),
                        )
                    self._conn.execute(
                        """
                        INSERT INTO hybrid_spans (
                            tenant_id, span_id, doc_id, ordinal, text_raw,
                            symbols_json, section_path_json, dense_json, dense_blob, doc_len, active
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, '[]', ?, ?, 1)
                        ON CONFLICT(tenant_id, span_id) DO UPDATE SET
                            doc_id = excluded.doc_id,
                            ordinal = excluded.ordinal,
                            text_raw = excluded.text_raw,
                            symbols_json = excluded.symbols_json,
                            section_path_json = excluded.section_path_json,
                            dense_json = excluded.dense_json,
                            dense_blob = excluded.dense_blob,
                            doc_len = excluded.doc_len,
                            active = 1
                        """,
                        (
                            tenant_id,
                            span_id,
                            doc_id,
                            int(ordinal),
                            text,
                            symbols_json,
                            section_path_json,
                            dv_blob,
                            doc_len,
                        ),
                    )
                    rowid_row = self._conn.execute(
                        "SELECT rowid FROM hybrid_spans WHERE tenant_id = ? AND span_id = ?",
                        (tenant_id, span_id),
                    ).fetchone()
                    if rowid_row is not None:
                        self._conn.execute(
                            "INSERT INTO hybrid_fts (rowid, tenant_id, span_id, text_raw) VALUES (?, ?, ?, ?)",
                            (rowid_row[0], tenant_id, span_id, text),
                        )
                    if sym_keys:
                        self._conn.executemany(
                            "INSERT INTO hybrid_symbol_postings (tenant_id, symbol, span_id) VALUES (?, ?, ?)",
                            [(tenant_id, sk, span_id) for sk in sym_keys],
                        )
                    if started_tx:
                        self._conn.commit()
                        self._invalidate_disk_caches(tenant_id)
                    return
                except Exception:
                    if started_tx:
                        self._conn.rollback()
                    raise

            if not self._accept_generation(tenant_id, doc_id, doc_generation):
                return
            t_idx = self._tenants.get(tenant_id)
            if t_idx is None:
                t_idx = _PyTenantIndex()
                self._tenants[tenant_id] = t_idx
            t_idx.upsert(span_id, doc_id, int(ordinal), text, symbols, dense_vec)

    def remove_span(self, tenant_id: str, span_id: str) -> bool:
        with self._lock:
            if self._conn is not None:
                row = self._conn.execute(
                    "SELECT rowid FROM hybrid_spans WHERE tenant_id = ? AND span_id = ? AND active = 1",
                    (tenant_id, span_id),
                ).fetchone()
                if row is None:
                    return False
                self._conn.execute("DELETE FROM hybrid_fts WHERE rowid = ?", (row[0],))
                self._conn.execute(
                    """
                    UPDATE hybrid_spans
                    SET active = 0, text_raw = '', symbols_json = '[]',
                        section_path_json = '[]', dense_json = '[]', dense_blob = NULL, doc_len = 0
                    WHERE rowid = ?
                    """,
                    (row[0],),
                )
                if self._has_legacy_postings:
                    self._conn.execute(
                        "DELETE FROM hybrid_postings WHERE tenant_id = ? AND span_id = ?",
                        (tenant_id, span_id),
                    )
                self._conn.execute(
                    "DELETE FROM hybrid_symbol_postings WHERE tenant_id = ? AND span_id = ?",
                    (tenant_id, span_id),
                )
                self._maybe_commit()
                return True

            t_idx = self._tenants.get(tenant_id)
            if t_idx is None:
                return False
            slot = t_idx.id_to_slot.get(span_id)
            if slot is None:
                return False
            t_idx.remove_slot(slot)
            return True

    def remove_document(
        self,
        tenant_id: str,
        doc_id: str,
        doc_generation: int | None = None,
    ) -> int:
        with self._lock:
            if self._conn is not None:
                started_tx = self._batch_depth == 0 and not self._conn.in_transaction
                if started_tx:
                    self._conn.execute("BEGIN IMMEDIATE")
                try:
                    if not self._accept_generation(tenant_id, doc_id, doc_generation):
                        if started_tx:
                            self._conn.rollback()
                        return 0
                    rows = self._conn.execute(
                        "SELECT rowid, span_id FROM hybrid_spans WHERE tenant_id = ? AND doc_id = ? AND active = 1",
                        (tenant_id, doc_id),
                    ).fetchall()
                    if not rows:
                        if started_tx:
                            self._conn.commit()
                            self._invalidate_disk_caches(tenant_id)
                        return 0
                    rowids = [int(r[0]) for r in rows]
                    sids = [str(r[1]) for r in rows]
                    for idx in range(0, len(rowids), 400):
                        r_chunk = rowids[idx : idx + 400]
                        r_ph = ",".join("?" for _ in r_chunk)
                        self._conn.execute(
                            f"DELETE FROM hybrid_fts WHERE rowid IN ({r_ph})",  # nosec B608
                            tuple(r_chunk),
                        )
                    self._conn.execute(
                        """
                        UPDATE hybrid_spans
                        SET active = 0, text_raw = '', symbols_json = '[]',
                            section_path_json = '[]', dense_json = '[]', dense_blob = NULL, doc_len = 0
                        WHERE tenant_id = ? AND doc_id = ? AND active = 1
                        """,
                        (tenant_id, doc_id),
                    )
                    for idx in range(0, len(sids), 400):
                        chunk = sids[idx : idx + 400]
                        placeholders = ",".join("?" for _ in chunk)
                        if self._has_legacy_postings:
                            self._conn.execute(
                                f"DELETE FROM hybrid_postings WHERE tenant_id = ? AND span_id IN ({placeholders})",  # nosec B608
                                (tenant_id, *chunk),
                            )
                        self._conn.execute(
                            f"DELETE FROM hybrid_symbol_postings WHERE tenant_id = ? AND span_id IN ({placeholders})",  # nosec B608
                            (tenant_id, *chunk),
                        )
                    if started_tx:
                        self._conn.commit()
                        self._invalidate_disk_caches(tenant_id)
                    return len(sids)
                except Exception:
                    if started_tx:
                        self._conn.rollback()
                    raise

            if not self._accept_generation(tenant_id, doc_id, doc_generation):
                return 0
            t_idx = self._tenants.get(tenant_id)
            return t_idx.remove_document(doc_id) if t_idx is not None else 0

    def span_count(self, tenant_id: str) -> int:
        with self._lock:
            if self._conn is not None:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM hybrid_spans WHERE tenant_id = ? AND active = 1",
                    (tenant_id,),
                ).fetchone()
                return int(row[0]) if row else 0
            t_idx = self._tenants.get(tenant_id)
            return t_idx.active_count if t_idx is not None else 0

    def compact(self, tenant_id: str | None = None) -> int:
        """Purge tombstoned span slots/rows and return the number of reclaimed entries."""
        with self._lock:
            if self._conn is not None:
                if tenant_id is not None:
                    dead_rowids = [
                        int(r[0])
                        for r in self._conn.execute(
                            "SELECT rowid FROM hybrid_spans WHERE tenant_id = ? AND active = 0",
                            (tenant_id,),
                        ).fetchall()
                    ]
                    for idx in range(0, len(dead_rowids), 400):
                        chunk = dead_rowids[idx : idx + 400]
                        ph = ",".join("?" for _ in chunk)
                        self._conn.execute(
                            f"DELETE FROM hybrid_fts WHERE rowid IN ({ph})",  # nosec B608
                            tuple(chunk),
                        )
                    cur = self._conn.execute(
                        "DELETE FROM hybrid_spans WHERE tenant_id = ? AND active = 0",
                        (tenant_id,),
                    )
                    if self._has_legacy_postings:
                        self._conn.execute(
                            """
                            DELETE FROM hybrid_postings
                            WHERE tenant_id = ?
                              AND NOT EXISTS (
                                  SELECT 1 FROM hybrid_spans s
                                  WHERE s.tenant_id = hybrid_postings.tenant_id
                                    AND s.span_id = hybrid_postings.span_id
                                    AND s.active = 1
                              )
                            """,
                            (tenant_id,),
                        )
                    self._conn.execute(
                        """
                        DELETE FROM hybrid_symbol_postings
                        WHERE tenant_id = ?
                          AND NOT EXISTS (
                              SELECT 1 FROM hybrid_spans s
                              WHERE s.tenant_id = hybrid_symbol_postings.tenant_id
                                AND s.span_id = hybrid_symbol_postings.span_id
                                AND s.active = 1
                          )
                        """,
                        (tenant_id,),
                    )
                else:
                    dead_rowids = [
                        int(r[0])
                        for r in self._conn.execute(
                            "SELECT rowid FROM hybrid_spans WHERE active = 0"
                        ).fetchall()
                    ]
                    for idx in range(0, len(dead_rowids), 400):
                        chunk = dead_rowids[idx : idx + 400]
                        ph = ",".join("?" for _ in chunk)
                        self._conn.execute(
                            f"DELETE FROM hybrid_fts WHERE rowid IN ({ph})",  # nosec B608
                            tuple(chunk),
                        )
                    cur = self._conn.execute("DELETE FROM hybrid_spans WHERE active = 0")
                    if self._has_legacy_postings:
                        self._conn.execute(
                            """
                            DELETE FROM hybrid_postings
                            WHERE NOT EXISTS (
                                SELECT 1 FROM hybrid_spans s
                                WHERE s.tenant_id = hybrid_postings.tenant_id
                                  AND s.span_id = hybrid_postings.span_id
                                  AND s.active = 1
                            )
                            """
                        )
                    self._conn.execute(
                        """
                        DELETE FROM hybrid_symbol_postings
                        WHERE NOT EXISTS (
                            SELECT 1 FROM hybrid_spans s
                            WHERE s.tenant_id = hybrid_symbol_postings.tenant_id
                              AND s.span_id = hybrid_symbol_postings.span_id
                              AND s.active = 1
                        )
                        """
                    )
                self._conn.commit()
                return max(0, int(cur.rowcount or 0))

            if tenant_id is not None:
                t_idx = self._tenants.get(tenant_id)
                return t_idx.compact() if t_idx is not None else 0
            return sum(t_idx.compact() for t_idx in self._tenants.values())

    def migrate_legacy_to_fts5(self) -> int:
        """Backfill active spans missing from FTS5 and clear legacy ``hybrid_postings``."""
        with self._lock:
            if self._conn is None or not self._has_legacy_postings:
                return 0
            cur = self._conn.execute(
                """
                INSERT INTO hybrid_fts (rowid, tenant_id, span_id, text_raw)
                SELECT s.rowid, s.tenant_id, s.span_id, s.text_raw
                FROM hybrid_spans s
                WHERE s.active = 1
                  AND NOT EXISTS (SELECT 1 FROM hybrid_fts f WHERE f.rowid = s.rowid)
                """
            )
            migrated = max(0, int(cur.rowcount or 0))
            self._conn.execute("DELETE FROM hybrid_postings")
            self._has_legacy_postings = False
            self._invalidate_disk_caches()
            self._conn.commit()
            return migrated

    def _query_disk(
        self,
        tenant_id: str,
        query_text: str,
        top_k: int,
        query_vec: Sequence[float] | None,
        doc_filter: str | None,
        doc_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, str, int, float, float, float, float, float, float, int | None]]:
        assert self._conn is not None
        if top_k <= 0:
            return []
        doc_set = frozenset(doc_ids) if doc_ids is not None else None
        if doc_set is not None and not doc_set:
            return []
        dv_row = self._conn.execute("PRAGMA data_version").fetchone()
        cur_dv = int(dv_row[0]) if dv_row is not None else None
        if cur_dv is not None and cur_dv != self._last_data_version:
            self._invalidate_disk_caches()
            self._last_data_version = cur_dv
        cached_stats = self._tenant_stats_cache.get(tenant_id)
        if cached_stats is not None:
            active_count, total_doc_len = cached_stats
        else:
            stats_row = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(doc_len), 0) FROM hybrid_spans WHERE tenant_id = ? AND active = 1",
                (tenant_id,),
            ).fetchone()
            active_count = int(stats_row[0]) if stats_row else 0
            total_doc_len = int(stats_row[1]) if stats_row else 0
            if self._batch_depth == 0:
                self._tenant_stats_cache[tenant_id] = (active_count, total_doc_len)
        if active_count == 0:
            return []
        n_docs = float(active_count)
        avgdl = max(1.0, float(total_doc_len) / n_docs)

        q_trim = query_text.strip()
        q_tokens = _tokenize_lower(q_trim)
        candidates: set[str] = set()
        cand_limit = max(top_k * 50, 500)

        if self._total_active_cache is not None:
            total_active = self._total_active_cache
        else:
            tot_row = self._conn.execute(
                "SELECT COUNT(*) FROM hybrid_spans WHERE active = 1"
            ).fetchone()
            total_active = int(tot_row[0]) if tot_row else active_count
            if self._batch_depth == 0:
                self._total_active_cache = total_active

        uniq_toks = list(dict.fromkeys(q_tokens))
        vocab_df: dict[str, int] = {}
        if uniq_toks:
            for idx in range(0, len(uniq_toks[:64]), 400):
                chunk = uniq_toks[:64][idx : idx + 400]
                ph = ",".join("?" for _ in chunk)
                try:
                    for term, df_val in self._conn.execute(
                        f"SELECT term, doc FROM hybrid_fts_vocab WHERE term IN ({ph})",  # nosec B608
                        tuple(chunk),
                    ).fetchall():
                        vocab_df[str(term)] = int(df_val)
                except sqlite3.OperationalError:
                    break

            rare_cap = max(200, int(total_active * 0.05))
            present = sorted(
                (t for t in uniq_toks[:64] if vocab_df.get(t, 0) > 0),
                key=lambda t: vocab_df.get(t, 0),
            )
            selective = [t for t in present if vocab_df.get(t, 0) <= rare_cap]
            fts_query_toks = selective or present[:4] or uniq_toks[:64]
            eff_limit = max(top_k * 16, 120) if total_active > 5_000 else cand_limit

            if total_active > 5_000 and len(selective) >= 2:
                and_terms = " AND ".join(f'"{t}"' for t in selective[:3])
                try:
                    for (sid,) in self._conn.execute(
                        "SELECT span_id FROM hybrid_fts WHERE hybrid_fts MATCH ? AND tenant_id = ? "
                        "ORDER BY bm25(hybrid_fts) LIMIT ?",
                        (and_terms, tenant_id, eff_limit),
                    ).fetchall():
                        candidates.add(str(sid))
                except sqlite3.OperationalError:
                    pass

            need_cands = max(top_k * 2, 10) if total_active > 5_000 else max(top_k * 4, 24)
            if len(candidates) < need_cands:
                or_toks = fts_query_toks[:4] if total_active > 5_000 else fts_query_toks
                fts_terms = " OR ".join(f'"{t}"' for t in or_toks)
                try:
                    for (sid,) in self._conn.execute(
                        "SELECT span_id FROM hybrid_fts WHERE hybrid_fts MATCH ? AND tenant_id = ? "
                        "ORDER BY bm25(hybrid_fts) LIMIT ?",
                        (fts_terms, tenant_id, eff_limit),
                    ).fetchall():
                        candidates.add(str(sid))
                except sqlite3.OperationalError:
                    pass
            if not candidates and len(fts_query_toks) < len(uniq_toks[:64]):
                fallback_terms = " OR ".join(f'"{t}"' for t in uniq_toks[:64])
                try:
                    for (sid,) in self._conn.execute(
                        "SELECT span_id FROM hybrid_fts WHERE hybrid_fts MATCH ? AND tenant_id = ? "
                        "ORDER BY bm25(hybrid_fts) LIMIT ?",
                        (fallback_terms, tenant_id, eff_limit),
                    ).fetchall():
                        candidates.add(str(sid))
                except sqlite3.OperationalError:
                    pass
            if self._has_legacy_postings:
                for idx in range(0, len(uniq_toks), 400):
                    chunk = uniq_toks[idx : idx + 400]
                    tok_ph = ",".join("?" for _ in chunk)
                    for (sid,) in self._conn.execute(
                        f"SELECT DISTINCT span_id FROM hybrid_postings WHERE tenant_id = ? AND term IN ({tok_ph}) LIMIT ?",  # nosec B608
                        (tenant_id, *chunk, cand_limit),
                    ).fetchall():
                        candidates.add(str(sid))

        sym_base = (
            [t for t in uniq_toks if vocab_df.get(t, 0) <= max(200, int(total_active * 0.05))]
            if total_active > 5_000 and vocab_df
            else uniq_toks
        )
        sym_terms: list[str] = list(sym_base)
        for tok in _iter_word_tokens(q_trim):
            for p in _split_identifier_parts(tok):
                if p not in sym_terms and (
                    total_active <= 5_000
                    or not vocab_df
                    or vocab_df.get(p, 0) <= max(200, int(total_active * 0.05))
                ):
                    sym_terms.append(p)
        sym_limit = max(top_k * 8, 40) if total_active > 5_000 else cand_limit
        if sym_terms:
            for idx in range(0, len(sym_terms), 400):
                chunk = sym_terms[idx : idx + 400]
                sym_ph = ",".join("?" for _ in chunk)
                for (sid,) in self._conn.execute(
                    f"SELECT DISTINCT span_id FROM hybrid_symbol_postings WHERE tenant_id = ? AND symbol IN ({sym_ph}) LIMIT ?",  # nosec B608
                    (tenant_id, *chunk, sym_limit),
                ).fetchall():
                    candidates.add(str(sid))

        qv_norm = _l2_norm(query_vec) if query_vec else 0.0
        if qv_norm > 0.0 and query_vec is not None:
            # Bound memory during out-of-core dense scan using cursor batches + top-k heap.
            qv_list = [float(x) for x in query_vec]
            dense_cap = max(cand_limit, top_k * 8, 64)
            top_dense: list[tuple[float, str]] = []
            last_rowid = -1
            batch_size = 512
            while True:
                if doc_filter is not None:
                    rows = self._conn.execute(
                        "SELECT rowid, span_id, dense_json, dense_blob FROM hybrid_spans "
                        "WHERE tenant_id = ? AND active = 1 AND doc_id = ? AND rowid > ? "
                        "AND (dense_blob IS NOT NULL OR dense_json != '[]') "
                        "ORDER BY rowid LIMIT ?",
                        (tenant_id, doc_filter, last_rowid, batch_size),
                    ).fetchall()
                else:
                    rows = self._conn.execute(
                        "SELECT rowid, span_id, dense_json, dense_blob FROM hybrid_spans "
                        "WHERE tenant_id = ? AND active = 1 AND rowid > ? "
                        "AND (dense_blob IS NOT NULL OR dense_json != '[]') "
                        "ORDER BY rowid LIMIT ?",
                        (tenant_id, last_rowid, batch_size),
                    ).fetchall()
                if not rows:
                    break
                for rowid_val, sid, dense_json, dense_blob in rows:
                    last_rowid = int(rowid_val)
                    if dense_blob is not None:
                        d_arr = array("f")
                        d_arr.frombytes(bytes(dense_blob))
                        d_vec: Sequence[float] = d_arr
                    else:
                        d_vec = json.loads(dense_json)
                    if len(d_vec) != len(qv_list) or not d_vec:
                        continue
                    dot = math.fsum(a * float(b) for a, b in zip(qv_list, d_vec, strict=False))
                    d_norm = _l2_norm(d_vec)
                    if d_norm <= 0.0:
                        continue
                    sim = dot / (qv_norm * d_norm)
                    if not math.isfinite(sim):
                        continue
                    item = (sim, str(sid))
                    if len(top_dense) < dense_cap:
                        heapq.heappush(top_dense, item)
                    elif item > top_dense[0]:
                        heapq.heapreplace(top_dense, item)
                if len(rows) < batch_size:
                    break
            for _, sid in top_dense:
                candidates.add(sid)
        elif q_trim and not q_tokens:
            for (sid,) in self._conn.execute(
                "SELECT span_id FROM hybrid_spans WHERE tenant_id = ? AND active = 1 LIMIT ?",
                (tenant_id, cand_limit),
            ).fetchall():
                candidates.add(str(sid))

        if not candidates:
            return []

        cand_list = sorted(candidates)
        span_rows: list[Any] = []
        for idx in range(0, len(cand_list), 400):
            chunk = cand_list[idx : idx + 400]
            cand_ph = ",".join("?" for _ in chunk)
            if doc_filter is not None:
                span_rows.extend(
                    self._conn.execute(
                        f"""
                        SELECT span_id, doc_id, ordinal, text_raw, symbols_json, dense_json, dense_blob, doc_len
                        FROM hybrid_spans
                        WHERE tenant_id = ? AND active = 1 AND doc_id = ? AND span_id IN ({cand_ph})
                        """,  # nosec B608
                        (tenant_id, doc_filter, *chunk),
                    ).fetchall()
                )
            else:
                span_rows.extend(
                    self._conn.execute(
                        f"""
                        SELECT span_id, doc_id, ordinal, text_raw, symbols_json, dense_json, dense_blob, doc_len
                        FROM hybrid_spans
                        WHERE tenant_id = ? AND active = 1 AND span_id IN ({cand_ph})
                        """,  # nosec B608
                        (tenant_id, *chunk),
                    ).fetchall()
                )
        if not span_rows:
            return []

        entries: list[tuple[str, _PySpanEntry]] = []
        cand_df: dict[str, int] = {}
        for sid, did, ordinal, text_raw, syms_json, dense_json, dense_blob, doc_len in span_rows:
            tokens = _tokenize_lower(str(text_raw))
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            for tok in tf:
                cand_df[tok] = cand_df.get(tok, 0) + 1
            syms = [str(s) for s in json.loads(syms_json)]
            if dense_blob is not None:
                arr = array("f")
                arr.frombytes(bytes(dense_blob))
                dv = tuple(float(x) for x in arr)
            else:
                dv = tuple(float(x) for x in json.loads(dense_json))
            rec = _PySpanEntry(
                span_id=str(sid),
                doc_id=str(did),
                ordinal=int(ordinal),
                text_raw=str(text_raw),
                text_lower=str(text_raw).lower(),
                symbols_exact=frozenset(syms),
                symbols_lower=frozenset(s.lower() for s in syms),
                tf=tf,
                doc_len=int(doc_len),
                sym_keys=_extract_symbol_keys(syms, str(text_raw)),
                dense_vec=dv,
                dense_norm=_l2_norm(dv),
                active=True,
            )
            entries.append((str(sid), rec))

        term_dfs: dict[str, int] = dict(cand_df)
        single_tenant_fts = (
            (total_active == active_count) and not self._has_legacy_postings and bool(vocab_df)
        )
        for tok in uniq_toks[:64]:
            if single_tenant_fts:
                cnt_v = vocab_df.get(tok, 0)
                if cnt_v > 0:
                    term_dfs[tok] = cnt_v
                continue
            cache_key = (tenant_id, tok)
            cached_df = self._term_df_cache.get(cache_key)
            if cached_df is not None:
                if cached_df > 0:
                    term_dfs[tok] = cached_df
                continue
            if vocab_df and tok not in vocab_df and not self._has_legacy_postings:
                if self._batch_depth == 0 and len(self._term_df_cache) < 32_768:
                    self._term_df_cache[cache_key] = 0
                continue
            try:
                cnt_row = self._conn.execute(
                    "SELECT COUNT(*) FROM hybrid_fts WHERE hybrid_fts MATCH ? AND tenant_id = ?",
                    (f'"{tok}"', tenant_id),
                ).fetchone()
                cnt = int(cnt_row[0]) if cnt_row else 0
            except sqlite3.OperationalError:
                cnt = 0
            if self._has_legacy_postings:
                leg_row = self._conn.execute(
                    "SELECT COUNT(*) FROM hybrid_postings WHERE tenant_id = ? AND term = ?",
                    (tenant_id, tok),
                ).fetchone()
                cnt = max(cnt, int(leg_row[0]) if leg_row else 0)
            if self._batch_depth == 0 and len(self._term_df_cache) < 32_768:
                self._term_df_cache[cache_key] = cnt
            if cnt > 0:
                term_dfs[tok] = cnt

        return _score_candidate_entries(
            entries,
            query_text,
            query_vec,
            doc_filter,
            top_k,
            n_docs,
            avgdl,
            term_dfs,
            doc_ids=doc_set,
        )

    def query(
        self,
        tenant_id: str,
        query_text: str,
        top_k: int = 10,
        query_vec: Sequence[float] | None = None,
        doc_filter: str | None = None,
        doc_ids: Sequence[str] | None = None,
    ) -> list[tuple[str, str, int, float, float, float, float, float, float, int | None]]:
        with self._lock:
            if self._conn is not None:
                return self._query_disk(
                    tenant_id, query_text, top_k, query_vec, doc_filter, doc_ids=doc_ids
                )
            t_idx = self._tenants.get(tenant_id)
            if t_idx is None:
                return []
            return t_idx.query(query_text, top_k, query_vec, doc_filter, doc_ids=doc_ids)


class HybridSpanIndex:
    """Unified multi-tenant hybrid span index (Rust native primary + Python fallback)."""

    def __init__(
        self,
        *,
        use_native: bool = True,
        require_native: bool = False,
        dense_encoder: DenseVectorIndex | None = None,
        disk_index_path: Path | str | None = None,
        redb_path: Path | str | None = None,
        snapshot_path: Path | str | None = None,
    ) -> None:
        if disk_index_path is not None and redb_path is not None:
            raise ValueError("Cannot specify both disk_index_path and redb_path.")
        self._lock = threading.RLock()
        self._disk_index_path = disk_index_path
        self._redb_path: Path | None = Path(redb_path) if redb_path is not None else None
        self._snapshot_path = Path(snapshot_path) if snapshot_path is not None else None
        if self._redb_path is not None:
            if not use_native or _RustHybridSpanIndex is None:
                raise RuntimeError(
                    "redb_path requires native backend hbllm_semantic_search.NativeHybridSpanIndex."
                )
            self._use_native = True
            self._backend: Any = _RustHybridSpanIndex.open_redb(str(self._redb_path))
        else:
            if require_native and (
                not use_native or _RustHybridSpanIndex is None or disk_index_path is not None
            ):
                raise RuntimeError(
                    "Required native backend hbllm_semantic_search.NativeHybridSpanIndex "
                    "is unavailable; silent Python fallback is disabled."
                )
            self._use_native = bool(
                use_native and _RustHybridSpanIndex is not None and disk_index_path is None
            )
            self._backend = (
                _RustHybridSpanIndex()
                if self._use_native
                else PythonHybridSpanIndex(disk_index_path=disk_index_path)
            )
        self._dense_encoder = dense_encoder
        self._section_paths: dict[tuple[str, str], tuple[str, ...]] = {}
        self._doc_spans: dict[tuple[str, str], set[str]] = defaultdict(set)
        if (
            self._use_native
            and self._redb_path is None
            and self._snapshot_path is not None
            and self._snapshot_path.is_file()
        ):
            self.load_native_snapshot(self._snapshot_path)

    @classmethod
    def from_sqlite_to_native(
        cls,
        disk_index_path: Path | str,
        *,
        snapshot_path: Path | str | None = None,
        dense_encoder: DenseVectorIndex | None = None,
        require_native: bool = False,
    ) -> HybridSpanIndex:
        """Load SQLite disk index into Rust NativeHybridSpanIndex with ``.hbhs`` snapshot cache.

        When ``require_native=True``, raises ``RuntimeError`` instead of silently
        falling back to ``PythonHybridSpanIndex``.
        """
        db_p = Path(disk_index_path)
        snap_p = Path(snapshot_path) if snapshot_path is not None else db_p.with_suffix(".hbhs")
        idx = cls(
            use_native=True,
            require_native=require_native,
            dense_encoder=dense_encoder,
        )
        if not idx.is_native:
            return cls(disk_index_path=db_p, dense_encoder=dense_encoder)
        if snap_p.is_file() and (
            not db_p.is_file() or snap_p.stat().st_mtime >= db_p.stat().st_mtime
        ):
            try:
                idx.load_native_snapshot(snap_p)
                return idx
            except (OSError, ValueError, RuntimeError) as exc:
                import logging

                logging.getLogger(__name__).debug(
                    "Ignoring stale hybrid snapshot %s: %s", snap_p, exc
                )
        if db_p.is_file():
            from hbllm.persistence.sqlite_profiles import open_connection

            conn = open_connection(db_p, profile="semantic_memory")
            try:
                from array import array as _array

                cur = conn.execute(
                    "SELECT tenant_id, span_id, doc_id, ordinal, text_raw, symbols_json, "
                    "section_path_json, dense_blob, dense_json FROM hybrid_spans WHERE active = 1"
                )
                while chunk := cur.fetchmany(8000):
                    batch: list[
                        tuple[str, str, str, int, str, list[str], list[float], list[str] | None]
                    ] = []
                    for t_id, s_id, d_id, ord_i, txt, sym_j, sec_j, d_blob, d_json in chunk:
                        syms = [str(x) for x in json.loads(sym_j)] if sym_j else []
                        secs = [str(x) for x in json.loads(sec_j)] if sec_j else []
                        if d_blob:
                            arr = _array("f")
                            arr.frombytes(bytes(d_blob))
                            dv = list(arr)
                        elif d_json:
                            dv = [float(x) for x in json.loads(d_json)]
                        else:
                            dv = []
                        batch.append(
                            (
                                str(t_id),
                                str(s_id),
                                str(d_id),
                                int(ord_i),
                                str(txt),
                                syms,
                                dv,
                                secs or None,
                            )
                        )
                    idx._backend.upsert_spans_batch(batch)
            finally:
                conn.close()
            try:
                idx.save_native_snapshot(snap_p)
            except OSError as exc:
                import logging

                logging.getLogger(__name__).debug(
                    "Unable to persist hybrid snapshot %s: %s", snap_p, exc
                )
        return idx

    @property
    def is_native(self) -> bool:
        return self._use_native

    @property
    def is_redb_backed(self) -> bool:
        return bool(self._use_native and self._backend.is_redb_backed())

    def dense_stats(self, tenant_id: str) -> tuple[int, int, bool]:
        """Return ``(dense_count, hnsw_layers, uses_ann)`` for a tenant."""
        with self._lock:
            if not self._use_native:
                return (0, 0, False)
            cnt, layers, uses_ann = self._backend.dense_stats(str(tenant_id))
            return (int(cnt), int(layers), bool(uses_ann))

    def save_redb(self, path: Path | str) -> int:
        """Persist native Rust index state to an ACID ``redb`` database file."""
        with self._lock:
            if not self._use_native:
                raise RuntimeError("save_redb requires native Rust backend")
            return int(self._backend.save_redb(str(path)))

    def load_redb(self, path: Path | str) -> int:
        """Load index state from an ACID ``redb`` database file and attach it."""
        with self._lock:
            if not self._use_native:
                raise RuntimeError("load_redb requires native Rust backend")
            self._section_paths.clear()
            self._doc_spans.clear()
            loaded = int(self._backend.load_redb(str(path)))
            self._redb_path = Path(path)
            return loaded

    def attach_dense_encoder(self, dense_encoder: DenseVectorIndex | None) -> None:
        """Attach or replace the optional dense vector encoder."""
        with self._lock:
            self._dense_encoder = dense_encoder

    def compact(self, tenant_id: str | None = None) -> int:
        """Compact tombstoned postings/rows on the backing index and return reclaimed count."""
        with self._lock:
            if self._use_native:
                if self._backend.is_redb_backed():
                    return 1 if bool(self._backend.compact_redb()) else 0
                return 0
            compact_fn = getattr(self._backend, "compact", None)
            if callable(compact_fn):
                return int(compact_fn(tenant_id))
            return 0

    def migrate_legacy_to_fts5(self) -> int:
        """Upgrade legacy SQLite ``hybrid_postings`` rows into FTS5 for constant-RAM speed."""
        with self._lock:
            mig_fn = getattr(self._backend, "migrate_legacy_to_fts5", None)
            if callable(mig_fn):
                return int(mig_fn())
            return 0

    def close(self) -> None:
        """Close any disk-backed index connection."""
        with self._lock:
            close_fn = getattr(self._backend, "close", None)
            if callable(close_fn):
                close_fn()

    @contextmanager
    def batch_writes(self) -> Iterator[None]:
        """Batch underlying index commits across multi-span / multi-doc ingestion."""
        with self._lock:
            batch_fn = getattr(self._backend, "batch_writes", None)
            if callable(batch_fn):
                with batch_fn():
                    yield
                return
            yield

    def _encode_batch(self, texts: Sequence[str]) -> list[list[float]]:
        if self._dense_encoder is None or not texts:
            return [[] for _ in texts]
        batch_fn = getattr(self._dense_encoder, "encode_spans_batch", None)
        if callable(batch_fn):
            vecs = batch_fn(texts)
            return [[float(x) for x in v] for v in vecs]
        return [[float(x) for x in self._dense_encoder.encode_span(t)] for t in texts]

    def upsert_spans_batch(
        self,
        items: Sequence[tuple[str, str, str, int, str, Sequence[str], Sequence[str]]],
        *,
        dense_vecs: Sequence[Sequence[float]] | None = None,
    ) -> None:
        """Upsert multiple spans in one batch (using batched dense encoding & single commit).

        Each item is ``(tenant_id, span_id, doc_id, ordinal, text, symbols, section_path)``.
        """
        if not items:
            return
        vecs: list[list[float]] = (
            [[float(x) for x in dv] for dv in dense_vecs]
            if dense_vecs is not None
            else self._encode_batch([it[4] for it in items])
        )
        with self._lock:
            native_batch_fn = (
                getattr(self._backend, "upsert_spans_batch", None) if self._use_native else None
            )
            if callable(native_batch_fn):
                payload: list[
                    tuple[str, str, str, int, str, list[str], list[float], list[str] | None]
                ] = []
                for (tenant_id, span_id, doc_id, ordinal, text, symbols, section_path), dv in zip(
                    items, vecs, strict=True
                ):
                    sec_list = [str(p) for p in (section_path or ())]
                    self._doc_spans[(tenant_id, doc_id)].add(span_id)
                    if sec_list:
                        self._section_paths[(tenant_id, span_id)] = tuple(sec_list)
                    else:
                        self._section_paths.pop((tenant_id, span_id), None)
                    payload.append(
                        (
                            str(tenant_id),
                            str(span_id),
                            str(doc_id),
                            int(ordinal),
                            str(text),
                            [str(s) for s in symbols],
                            dv,
                            sec_list or None,
                        )
                    )
                native_batch_fn(payload)
                return
            with self.batch_writes():
                for (tenant_id, span_id, doc_id, ordinal, text, symbols, section_path), dv in zip(
                    items, vecs, strict=True
                ):
                    self.upsert_span(
                        tenant_id=tenant_id,
                        span_id=span_id,
                        doc_id=doc_id,
                        ordinal=ordinal,
                        text=text,
                        symbols=symbols,
                        section_path=section_path,
                        dense_vec=dv,
                    )

    def upsert_span(
        self,
        *,
        tenant_id: str,
        span_id: str,
        doc_id: str,
        ordinal: int,
        text: str,
        symbols: Sequence[str] = (),
        section_path: Sequence[str] | None = (),
        dense_vec: Sequence[float] | None = None,
        doc_generation: int | None = None,
    ) -> None:
        dv: list[float] = (
            [float(x) for x in dense_vec]
            if dense_vec is not None
            else (
                [float(x) for x in self._dense_encoder.encode_span(text)]
                if self._dense_encoder is not None
                else []
            )
        )
        sec_tup = tuple(str(p) for p in (section_path or ()))
        with self._lock:
            if isinstance(self._backend, PythonHybridSpanIndex):
                self._backend.upsert_span(
                    str(tenant_id),
                    str(span_id),
                    str(doc_id),
                    int(ordinal),
                    str(text),
                    [str(s) for s in symbols],
                    dv,
                    list(sec_tup) if sec_tup else None,
                    doc_generation=doc_generation,
                )
            else:
                if doc_generation is not None:
                    gkey = (str(tenant_id), str(doc_id))
                    cur = getattr(self, "_native_doc_generations", {}).get(gkey, -1)
                    if int(doc_generation) < cur:
                        return
                    if not hasattr(self, "_native_doc_generations"):
                        self._native_doc_generations: dict[tuple[str, str], int] = {}
                    if int(doc_generation) > cur:
                        self._native_doc_generations[gkey] = int(doc_generation)
                self._backend.upsert_span(
                    str(tenant_id),
                    str(span_id),
                    str(doc_id),
                    int(ordinal),
                    str(text),
                    [str(s) for s in symbols],
                    dv,
                    list(sec_tup) if sec_tup else None,
                )
            if self._disk_index_path is None:
                if sec_tup:
                    self._section_paths[(tenant_id, span_id)] = sec_tup
                else:
                    self._section_paths.pop((tenant_id, span_id), None)
                self._doc_spans[(tenant_id, doc_id)].add(span_id)

    def remove_span(self, tenant_id: str, span_id: str) -> bool:
        with self._lock:
            self._section_paths.pop((tenant_id, span_id), None)
            return bool(self._backend.remove_span(tenant_id, span_id))

    def remove_document(
        self,
        tenant_id: str,
        doc_id: str,
        *,
        doc_generation: int | None = None,
    ) -> int:
        with self._lock:
            if isinstance(self._backend, PythonHybridSpanIndex):
                removed = int(
                    self._backend.remove_document(tenant_id, doc_id, doc_generation=doc_generation)
                )
            else:
                if doc_generation is not None:
                    gkey = (str(tenant_id), str(doc_id))
                    cur = getattr(self, "_native_doc_generations", {}).get(gkey, -1)
                    if int(doc_generation) < cur:
                        return 0
                    if not hasattr(self, "_native_doc_generations"):
                        self._native_doc_generations = {}
                    if int(doc_generation) > cur:
                        self._native_doc_generations[gkey] = int(doc_generation)
                removed = int(self._backend.remove_document(tenant_id, doc_id))
            sids = self._doc_spans.pop((tenant_id, doc_id), ())
            for sid in sids:
                self._section_paths.pop((tenant_id, sid), None)
            return removed

    def span_count(self, tenant_id: str) -> int:
        with self._lock:
            return int(self._backend.span_count(tenant_id))

    def save_native_snapshot(self, path: Path | str) -> int:
        """Persist native Rust index state to compressed binary ``.hbhs`` file."""
        with self._lock:
            save_fn = getattr(self._backend, "save_snapshot", None)
            if not callable(save_fn):
                raise RuntimeError("save_native_snapshot requires native Rust backend")
            return int(save_fn(str(path)))

    def load_native_snapshot(self, path: Path | str) -> int:
        """Load compressed binary ``.hbhs`` snapshot into native Rust index."""
        with self._lock:
            load_fn = getattr(self._backend, "load_snapshot", None)
            if not callable(load_fn):
                raise RuntimeError("load_native_snapshot requires native Rust backend")
            self._section_paths.clear()
            self._doc_spans.clear()
            return int(load_fn(str(path)))

    def query(
        self,
        *,
        tenant_id: str,
        query_text: str,
        top_k: int = 10,
        query_vec: Sequence[float] | None = None,
        doc_filter: str | None = None,
        doc_ids: Sequence[str] | None = None,
        project_id: str | None = None,
        collection_id: str | None = None,
        authorized_project_ids: Sequence[str] | None = None,
        as_of_date: str | None = None,
        include_superseded: bool = True,
        span_store: Any | None = None,
    ) -> list[SpanSearchHit]:
        resolved_doc_ids: list[str] | None = (
            [str(d) for d in doc_ids] if doc_ids is not None else None
        )
        scope_active = (
            project_id is not None
            or collection_id is not None
            or authorized_project_ids is not None
            or as_of_date is not None
            or not include_superseded
        )
        if scope_active:
            if span_store is None:
                raise ValueError(
                    "span_store is required when project, collection, authorization, or temporal filters are used"
                )
            allowed_manifests = span_store.list_documents(
                tenant_id,
                project_id=project_id,
                collection_id=collection_id,
                authorized_project_ids=authorized_project_ids,
                as_of_date=as_of_date,
                include_superseded=include_superseded,
            )
            allowed_ids = [m.doc_id for m in allowed_manifests]
            if resolved_doc_ids is not None:
                allowed_set = set(allowed_ids)
                resolved_doc_ids = [d for d in resolved_doc_ids if d in allowed_set]
            else:
                resolved_doc_ids = allowed_ids
            if not resolved_doc_ids:
                return []

        qv: list[float] | None = (
            [float(x) for x in query_vec]
            if query_vec is not None
            else (
                [float(x) for x in self._dense_encoder.encode_query(query_text)]
                if self._dense_encoder is not None
                else None
            )
        )
        with self._lock:
            raw_hits = self._backend.query(
                str(tenant_id),
                str(query_text),
                int(top_k),
                qv,
                doc_filter,
                resolved_doc_ids,
            )
            return [
                SpanSearchHit(
                    span_id=str(sid),
                    tenant_id=tenant_id,
                    doc_id=str(did),
                    ordinal=int(ord_idx),
                    score=float(total),
                    signals={
                        "exact": float(ex),
                        "symbol": float(sy),
                        "bm25": float(bm),
                        "sparse": float(sp),
                        "dense": float(dn),
                    },
                    exact_offset=int(off) if off is not None else None,
                    section_path=self._section_paths.get((tenant_id, str(sid)))
                    or (
                        tuple(self._backend.get_section_path(tenant_id, str(sid)))
                        if hasattr(self._backend, "get_section_path")
                        else ()
                    ),
                )
                for sid, did, ord_idx, total, ex, sy, bm, sp, dn, off in raw_hits
            ]


__all__ = [
    "DenseVectorIndex",
    "HybridSpanIndex",
    "PythonHybridSpanIndex",
    "SpanSearchHit",
]
