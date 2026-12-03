"""Multi-Tenant Incremental Hybrid Span Search Index with Rust + Python Parity (Phase P0-B/C).

Provides exact substring, identifier/symbol inverted postings, Okapi BM25 lexical scoring,
statistical TF-IDF sparse cosine, and optional dense-vector cosine fused with Reciprocal
Rank Fusion (RRF), backed by Rust `hbllm_semantic_search.NativeHybridSpanIndex` with
identical pure-Python parity fallback.
"""

from __future__ import annotations

import math
import re
import threading
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

try:
    from hbllm_semantic_search import (  # type: ignore[import-not-found]
        NativeHybridSpanIndex as _RustHybridSpanIndex,
    )
except ImportError:
    _RustHybridSpanIndex = None

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_RRF_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("exact", 1.5),
    ("symbol", 1.25),
    ("bm25", 1.0),
    ("sparse", 0.75),
    ("dense", 1.0),
)


def _tokenize_lower(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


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
    for m in _TOKEN_RE.finditer(text):
        tok = m.group(0)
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

    def query(
        self,
        query_text: str,
        top_k: int,
        query_vec: Sequence[float] | None,
        doc_filter: str | None,
    ) -> list[tuple[str, str, int, float, float, float, float, float, float, int | None]]:
        if self.active_count == 0 or top_k <= 0:
            return []
        q_trim = query_text.strip()
        q_tokens = _tokenize_lower(q_trim)
        q_lower = q_trim.lower()
        n_docs = float(self.active_count)
        avgdl = max(1.0, float(self.total_doc_len) / n_docs)

        candidates: set[int] = set()
        q_tf: dict[str, int] = {}
        for tok in q_tokens:
            q_tf[tok] = q_tf.get(tok, 0) + 1
            pmap = self.postings.get(tok)
            if pmap is not None:
                candidates.update(pmap.keys())
            smap = self.symbol_postings.get(tok)
            if smap is not None:
                candidates.update(smap)

        sym_parts: list[str] = []
        for m in _TOKEN_RE.finditer(q_trim):
            for p in _split_identifier_parts(m.group(0)):
                if p not in sym_parts:
                    sym_parts.append(p)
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

        q_total = float(max(1, len(q_tokens)))
        bm25_idfs: dict[str, float] = {}
        sparse_q_weights: dict[str, float] = {}
        for term, qcnt in q_tf.items():
            df = float(self.doc_freqs.get(term, 0))
            bm25_idfs[term] = max(0.0, math.log(((n_docs - df + 0.5) / (df + 0.5)) + 1.0))
            tfidf_idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            sparse_q_weights[term] = (float(qcnt) / q_total) * tfidf_idf
        sparse_q_norm = math.sqrt(sum(v * v for v in sparse_q_weights.values()))

        k1, b = 1.5, 0.75
        scored: dict[int, tuple[float, float, float, float, float]] = {}
        exact_offsets: dict[int, int | None] = {}

        for slot in candidates:
            rec = self.spans[slot]
            if not rec.active:
                continue
            if doc_filter is not None and rec.doc_id != doc_filter:
                continue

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
                    df = float(self.doc_freqs.get(term, 1))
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
                scored[slot] = (
                    exact_score,
                    sym_score,
                    bm25_score,
                    sparse_score,
                    dense_score,
                )
                exact_offsets[slot] = exact_offset

        if not scored:
            return []

        rrf_totals: dict[int, float] = {slot: 0.0 for slot in scored}
        for ch_idx, (_name, weight) in enumerate(_RRF_WEIGHTS):
            ranked = [(slot, tup[ch_idx]) for slot, tup in scored.items() if tup[ch_idx] > 0.0]
            ranked.sort(
                key=lambda item: (
                    -item[1],
                    self.spans[item[0]].ordinal,
                    self.spans[item[0]].span_id,
                )
            )
            for rank0, (slot, _) in enumerate(ranked):
                rrf_totals[slot] += weight / (60.0 + float(rank0) + 1.0)

        rows = [
            (
                self.spans[slot].span_id,
                self.spans[slot].doc_id,
                self.spans[slot].ordinal,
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


class PythonHybridSpanIndex:
    """Pure-Python incremental multi-tenant hybrid span index matching Rust semantics."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._tenants: dict[str, _PyTenantIndex] = {}

    def upsert_span(
        self,
        tenant_id: str,
        span_id: str,
        doc_id: str,
        ordinal: int,
        text: str,
        symbols: Sequence[str] = (),
        dense_vec: Sequence[float] = (),
    ) -> None:
        with self._lock:
            t_idx = self._tenants.get(tenant_id)
            if t_idx is None:
                t_idx = _PyTenantIndex()
                self._tenants[tenant_id] = t_idx
            t_idx.upsert(span_id, doc_id, int(ordinal), text, symbols, dense_vec)

    def remove_span(self, tenant_id: str, span_id: str) -> bool:
        with self._lock:
            t_idx = self._tenants.get(tenant_id)
            if t_idx is None:
                return False
            slot = t_idx.id_to_slot.get(span_id)
            if slot is None:
                return False
            t_idx.remove_slot(slot)
            return True

    def remove_document(self, tenant_id: str, doc_id: str) -> int:
        with self._lock:
            t_idx = self._tenants.get(tenant_id)
            return t_idx.remove_document(doc_id) if t_idx is not None else 0

    def span_count(self, tenant_id: str) -> int:
        with self._lock:
            t_idx = self._tenants.get(tenant_id)
            return t_idx.active_count if t_idx is not None else 0

    def query(
        self,
        tenant_id: str,
        query_text: str,
        top_k: int = 10,
        query_vec: Sequence[float] | None = None,
        doc_filter: str | None = None,
    ) -> list[tuple[str, str, int, float, float, float, float, float, float, int | None]]:
        with self._lock:
            t_idx = self._tenants.get(tenant_id)
            if t_idx is None:
                return []
            return t_idx.query(query_text, top_k, query_vec, doc_filter)


class HybridSpanIndex:
    """Unified multi-tenant hybrid span index (Rust native primary + Python fallback)."""

    def __init__(
        self,
        *,
        use_native: bool = True,
        dense_encoder: DenseVectorIndex | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._use_native = bool(use_native and _RustHybridSpanIndex is not None)
        self._backend: Any = _RustHybridSpanIndex() if self._use_native else PythonHybridSpanIndex()
        self._dense_encoder = dense_encoder
        self._section_paths: dict[tuple[str, str], tuple[str, ...]] = {}
        self._doc_spans: dict[tuple[str, str], set[str]] = defaultdict(set)

    @property
    def is_native(self) -> bool:
        return self._use_native

    def attach_dense_encoder(self, dense_encoder: DenseVectorIndex | None) -> None:
        """Attach or replace the optional dense vector encoder."""
        with self._lock:
            self._dense_encoder = dense_encoder

    def upsert_span(
        self,
        *,
        tenant_id: str,
        span_id: str,
        doc_id: str,
        ordinal: int,
        text: str,
        symbols: Sequence[str] = (),
        section_path: Sequence[str] = (),
        dense_vec: Sequence[float] | None = None,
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
        with self._lock:
            self._backend.upsert_span(
                str(tenant_id),
                str(span_id),
                str(doc_id),
                int(ordinal),
                str(text),
                [str(s) for s in symbols],
                dv,
            )
            self._section_paths[(tenant_id, span_id)] = tuple(str(p) for p in section_path)
            self._doc_spans[(tenant_id, doc_id)].add(span_id)

    def remove_span(self, tenant_id: str, span_id: str) -> bool:
        with self._lock:
            self._section_paths.pop((tenant_id, span_id), None)
            return bool(self._backend.remove_span(tenant_id, span_id))

    def remove_document(self, tenant_id: str, doc_id: str) -> int:
        with self._lock:
            sids = self._doc_spans.pop((tenant_id, doc_id), ())
            for sid in sids:
                self._section_paths.pop((tenant_id, sid), None)
            return int(self._backend.remove_document(tenant_id, doc_id))

    def span_count(self, tenant_id: str) -> int:
        with self._lock:
            return int(self._backend.span_count(tenant_id))

    def query(
        self,
        *,
        tenant_id: str,
        query_text: str,
        top_k: int = 10,
        query_vec: Sequence[float] | None = None,
        doc_filter: str | None = None,
    ) -> list[SpanSearchHit]:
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
                    section_path=self._section_paths.get((tenant_id, str(sid)), ()),
                )
                for sid, did, ord_idx, total, ex, sy, bm, sp, dn, off in raw_hits
            ]


__all__ = [
    "DenseVectorIndex",
    "HybridSpanIndex",
    "PythonHybridSpanIndex",
    "SpanSearchHit",
]
