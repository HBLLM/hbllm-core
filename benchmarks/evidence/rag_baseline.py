"""Conventional Chunked-Vector RAG Baseline for comparative benchmarking.

Implements a faithful, self-contained chunked retrieval baseline:
- Fixed character-window chunking (``chunk_chars=600, overlap=100``).
- L2-normalized TF-IDF cosine vector retrieval (with optional ``embed_fn`` hook).
- Top-``k`` chunk concatenation as the answer (``0`` external LLM tokens by default).
- Naive pairwise negation/number-mismatch heuristic over retrieved chunks to illustrate
  conventional RAG's behavior on contradictions vs. revisions vs. scoped differences.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from benchmarks.evidence.schema import (
    BenchmarkCollection,
    BenchmarkDocument,
    ConflictClass,
    PredictedConflict,
    RetrievedEvidence,
    SystemPrediction,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-]+")
_NUMBER_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(mpa|psi|mm|cm|m|mb|kb|gb|days?|minutes?|hours?|ms|req/s|r-\d+)?\b", re.I
)
_NEGATION_TOKENS = frozenset({"not", "no", "prohibited", "rejects", "purges", "cannot", "never"})


def _tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


@dataclass(frozen=True)
class _IndexedChunk:
    chunk_id: str
    doc_id: str
    revision_id: str
    byte_start: int
    byte_end: int
    text: str
    vector: dict[str, float]


def _l2_normalize(weights: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in weights.values()))
    if norm <= 1e-12:
        return {}
    return {k: v / norm for k, v in weights.items()}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


class ConventionalChunkedRAGBaseline:
    """Standard fixed-chunk TF-IDF / dense-vector RAG baseline (top-k flat retrieval)."""

    system_name: str = "conventional_rag"

    def __init__(
        self,
        *,
        chunk_chars: int = 600,
        overlap_chars: int = 100,
        top_k: int = 5,
        embed_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    ) -> None:
        self.chunk_chars = max(120, int(chunk_chars))
        self.overlap_chars = max(0, min(int(overlap_chars), self.chunk_chars // 2))
        self.top_k = max(1, int(top_k))
        self.embed_fn = embed_fn

    def _chunk_document(self, doc: BenchmarkDocument) -> list[tuple[int, int, str]]:
        text = doc.content
        n = len(text)
        if n <= self.chunk_chars:
            return [(0, len(text.encode("utf-8")), text)]
        chunks: list[tuple[int, int, str]] = []
        step = max(1, self.chunk_chars - self.overlap_chars)
        pos = 0
        while pos < n:
            end = min(n, pos + self.chunk_chars)
            slice_text = text[pos:end]
            b_start = len(text[:pos].encode("utf-8"))
            b_end = b_start + len(slice_text.encode("utf-8"))
            chunks.append((b_start, b_end, slice_text))
            if end >= n:
                break
            pos += step
        return chunks

    def _build_index(
        self, docs: Sequence[BenchmarkDocument]
    ) -> tuple[list[_IndexedChunk], dict[str, float]]:
        raw_chunks: list[tuple[BenchmarkDocument, int, int, str, list[str]]] = []
        df: Counter[str] = Counter()

        for doc in docs:
            for b_start, b_end, text in self._chunk_document(doc):
                toks = _tokenize(text)
                raw_chunks.append((doc, b_start, b_end, text, toks))
                df.update(set(toks))

        num_docs = max(1, len(raw_chunks))
        idf = {tok: math.log((1.0 + num_docs) / (1.0 + cnt)) + 1.0 for tok, cnt in df.items()}

        indexed: list[_IndexedChunk] = []
        dense_vecs: Sequence[Sequence[float]] | None = None
        if self.embed_fn is not None and raw_chunks:
            dense_vecs = self.embed_fn([c[3] for c in raw_chunks])

        for idx, (doc, b_start, b_end, text, toks) in enumerate(raw_chunks):
            if dense_vecs is not None:
                vec = _l2_normalize({str(i): float(v) for i, v in enumerate(dense_vecs[idx])})
            else:
                tf = Counter(toks)
                raw_w = {tok: (1.0 + math.log(cnt)) * idf.get(tok, 1.0) for tok, cnt in tf.items()}
                vec = _l2_normalize(raw_w)
            indexed.append(
                _IndexedChunk(
                    chunk_id=f"{doc.doc_id}#c{idx}",
                    doc_id=doc.doc_id,
                    revision_id=doc.revision_id,
                    byte_start=b_start,
                    byte_end=b_end,
                    text=text,
                    vector=vec,
                )
            )
        return indexed, idf

    def _query_vector(self, query: str, idf: dict[str, float]) -> dict[str, float]:
        if self.embed_fn is not None:
            vec = self.embed_fn([query])[0]
            return _l2_normalize({str(i): float(v) for i, v in enumerate(vec)})
        tf = Counter(_tokenize(query))
        return _l2_normalize(
            {tok: (1.0 + math.log(cnt)) * idf.get(tok, 1.0) for tok, cnt in tf.items()}
        )

    @staticmethod
    def _naive_chunk_conflicts(
        query: str, chunks: Sequence[tuple[float, _IndexedChunk]]
    ) -> tuple[PredictedConflict, ...]:
        """Flat RAG conflict heuristic: lacks lineage, unit conversion, and scope awareness."""
        q_low = query.lower()
        if not any(
            w in q_low
            for w in ("conflict", "contradict", "agree", "match", "discrepancy", "revision")
        ):
            return ()

        conflicts: list[PredictedConflict] = []
        seen: set[tuple[str, str]] = set()
        for i in range(len(chunks)):
            _, c_a = chunks[i]
            nums_a = {
                (m.group(1), (m.group(2) or "").lower()) for m in _NUMBER_RE.finditer(c_a.text)
            }
            toks_a = set(_tokenize(c_a.text))
            for j in range(i + 1, len(chunks)):
                _, c_b = chunks[j]
                if c_a.doc_id == c_b.doc_id:
                    continue
                pair = (
                    (c_a.doc_id, c_b.doc_id)
                    if c_a.doc_id <= c_b.doc_id
                    else (c_b.doc_id, c_a.doc_id)
                )
                if pair in seen:
                    continue
                nums_b = {
                    (m.group(1), (m.group(2) or "").lower()) for m in _NUMBER_RE.finditer(c_b.text)
                }
                toks_b = set(_tokenize(c_b.text))
                shared = (toks_a & toks_b) - _NEGATION_TOKENS
                # Naive same-unit different-number or negation mismatch across docs (no supersession/scope filter)
                units_a = {u for _, u in nums_a if u}
                units_b = {u for _, u in nums_b if u}
                same_unit_diff_num = (
                    bool(units_a & units_b) and nums_a != nums_b and len(shared) >= 4
                )
                neg_mismatch = (
                    bool(toks_a & _NEGATION_TOKENS) != bool(toks_b & _NEGATION_TOKENS)
                ) and len(shared) >= 5
                if same_unit_diff_num or neg_mismatch:
                    seen.add(pair)
                    conflicts.append(
                        PredictedConflict(
                            doc_a=c_a.doc_id,
                            doc_b=c_b.doc_id,
                            conflict_class=ConflictClass.GENUINE_CONTRADICTION,
                            summary="Naive chunk-level numeric/polarity mismatch (no lineage/unit/scope awareness).",
                            requires_human_review=True,
                        )
                    )
        return tuple(conflicts)

    def run_collection(self, collection: BenchmarkCollection) -> dict[str, SystemPrediction]:
        """Index *collection* and answer all questions via flat top-k vector retrieval."""
        indexed, idf = self._build_index(collection.documents)
        predictions: dict[str, SystemPrediction] = {}

        for q in collection.questions:
            t0 = time.perf_counter()
            q_vec = self._query_vector(q.query, idf)
            scored = sorted(
                ((_cosine(q_vec, ch.vector), ch) for ch in indexed),
                key=lambda item: item[0],
                reverse=True,
            )
            top = [(sc, ch) for sc, ch in scored[: self.top_k] if sc > 0.0]

            evidence = tuple(
                RetrievedEvidence(
                    doc_id=ch.doc_id,
                    excerpt=ch.text,
                    revision_id=ch.revision_id,
                    byte_start=ch.byte_start,
                    byte_end=ch.byte_end,
                    score=round(sc, 4),
                )
                for sc, ch in top
            )
            answer_parts = [f"[{ch.doc_id}] {ch.text.strip()}" for _, ch in top]
            conflicts = self._naive_chunk_conflicts(q.query, top)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            predictions[q.question_id] = SystemPrediction(
                question_id=q.question_id,
                answer="\n".join(answer_parts),
                evidence=evidence,
                conflicts=conflicts,
                latency_ms=elapsed_ms,
                llm_tokens_used=0,
                metadata={"top_k": self.top_k, "chunks_indexed": len(indexed)},
            )
        return predictions
