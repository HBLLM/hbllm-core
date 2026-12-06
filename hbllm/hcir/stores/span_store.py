"""Lossless Out-of-Core VerbatimSpan Store & Streaming Boundary-Aware Chunker (Phase P0-A).

Stores arbitrary multi-megabyte / 1M+ token inputs out-of-core in a dedicated SQLite
table (`hcir_spans` / `hcir_documents`) or in-memory store, partitioned strictly by
``tenant_id``, while emitting lightweight `EvidenceNode` handles for `TransactionManager`.

Design guarantees:
- Disjoint canonical byte ranges `[byte_start, byte_end)` tile `[0, total_bytes)` on
  valid UTF-8 boundaries when valid UTF-8 is supplied, while keeping optional overlap
  context in separate `[context_byte_start, context_byte_end)` slices so
  ``reconstruct_bytes(tenant_id, doc_id) == original_bytes`` always holds verbatim.
- Incremental streaming ingestion never materializes 1M+ corpora inside `hcir_events`
  or `CognitiveGraph.nodes`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import weakref
import zlib
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from hbllm.hcir.graph import EvidenceNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope
from hbllm.persistence.sqlite_profiles import open_connection

try:
    from hbllm_hcir_graph import blake3_hash as _rust_blake3_hash  # type: ignore[import-not-found]
except ImportError:
    _rust_blake3_hash = None

try:
    from hbllm_semantic_search import (  # type: ignore[import-not-found]
        compress_span_blob as _rust_compress_blob,
    )
    from hbllm_semantic_search import (
        decompress_span_blob as _rust_decompress_blob,
    )
    from hbllm_semantic_search import (
        native_chunk_and_extract as _rust_chunk_and_extract,
    )
    from hbllm_semantic_search import (
        native_filter_matching_indices as _rust_filter_matching_indices,
    )
    from hbllm_semantic_search import (
        native_scan_terms_lines as _rust_scan_terms_lines,
    )
except ImportError:
    _rust_compress_blob = None
    _rust_decompress_blob = None
    _rust_chunk_and_extract = None
    _rust_filter_matching_indices = None
    _rust_scan_terms_lines = None

_COMPRESSED_MAGIC = b"HBZ1"
_RAW_ESCAPE_MAGIC = b"HBR0"
_MAX_DECOMPRESSED_BYTES = 64 * 1024 * 1024


def has_native_span_ops() -> bool:
    """Return True when the Rust ``hbllm_semantic_search`` span kernels are loaded."""
    return _rust_chunk_and_extract is not None


def _escape_raw_magic(payload: bytes) -> bytes:
    if payload.startswith((_COMPRESSED_MAGIC, _RAW_ESCAPE_MAGIC)):
        return _RAW_ESCAPE_MAGIC + payload
    return payload


def _compress_blob(payload: bytes, threshold: int = 256) -> bytes:
    if len(payload) < threshold:
        return _escape_raw_magic(payload)
    if _rust_compress_blob is not None:
        return bytes(_rust_compress_blob(payload, threshold))
    comp = zlib.compress(payload, level=1)
    if len(comp) + len(_COMPRESSED_MAGIC) + 8 <= len(payload):
        return _COMPRESSED_MAGIC + comp
    return _escape_raw_magic(payload)


def _decompress_blob(payload: bytes) -> bytes:
    if payload.startswith(_RAW_ESCAPE_MAGIC):
        return payload[len(_RAW_ESCAPE_MAGIC) :]
    if not payload.startswith(_COMPRESSED_MAGIC):
        return payload
    if _rust_decompress_blob is not None:
        return bytes(_rust_decompress_blob(payload))
    dec = zlib.decompressobj()
    out = dec.decompress(payload[len(_COMPRESSED_MAGIC) :], _MAX_DECOMPRESSED_BYTES + 1)
    if len(out) > _MAX_DECOMPRESSED_BYTES or dec.unconsumed_tail:
        raise ValueError("Decompressed span exceeds 64 MiB safety limit")
    return out


def parallel_filter_matching_indices(texts: Sequence[str], pattern: str) -> list[int]:
    """Filter span texts matching regex *pattern* via Rust Rayon when available."""
    if not texts:
        return []
    if _rust_filter_matching_indices is not None:
        try:
            return [int(i) for i in _rust_filter_matching_indices(list(texts), pattern)]
        except ValueError:
            pass
    rx = re.compile(pattern)
    return [i for i, t in enumerate(texts) if rx.search(t) is not None]


def parallel_scan_terms_lines(
    items: Sequence[tuple[str, int, str]], terms_lower: Sequence[str]
) -> list[tuple[str, int, str, int]]:
    """Scan ``(span_id, ordinal, text)`` batches for lines matching all lowercase terms."""
    if not items or not terms_lower:
        return []
    if _rust_scan_terms_lines is not None:
        return [
            (str(sid), int(ord_i), str(ln), int(lno))
            for sid, ord_i, ln, lno in _rust_scan_terms_lines(list(items), list(terms_lower))
        ]
    hits: list[tuple[str, int, str, int]] = []
    for sid, ord_i, txt in items:
        for line_no, ln in enumerate(txt.splitlines()):
            ln_low = ln.lower()
            if all(t in ln_low for t in terms_lower):
                hits.append((sid, ord_i, ln.strip(), line_no))
    return hits


def _digest_bytes(payload: bytes) -> str:
    """Compute deterministic BLAKE3 digest (via native substrate) or SHA-256 fallback."""
    if _rust_blake3_hash is not None:
        return str(_rust_blake3_hash(payload))
    return hashlib.sha256(payload).hexdigest()


def _manifest_digest_from_span_hashes(span_hashes: Sequence[str]) -> str:
    """Compute a streaming-friendly whole-document digest from ordered span digests."""
    if not span_hashes:
        return _digest_bytes(b"")
    joined = "|".join(span_hashes).encode("utf-8")
    return _digest_bytes(joined)


_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_CODE_DEF_RE = re.compile(
    r"^\s*(?:async\s+def|def|class|pub\s+(?:async\s+)?fn|fn|struct|enum|trait|impl|function|export\s+(?:class|function|interface))\s+([A-Za-z_][A-Za-z0-9_:]*)"
)
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,63}\b")


def _extract_structural_metadata(
    text: str, active_section: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Extract heading-updated section path and notable identifiers from *text*."""
    section_stack = list(active_section)
    symbols: list[str] = []
    seen_sym: set[str] = set()

    for line in text.splitlines():
        hm = _HEADING_RE.match(line)
        if hm:
            level = len(hm.group(1))
            title = hm.group(2).strip()
            section_stack = [*section_stack[: max(0, level - 1)], title]
            if title and title not in seen_sym:
                seen_sym.add(title)
                symbols.append(title)
            continue
        dm = _CODE_DEF_RE.match(line)
        if dm:
            sym = dm.group(1)
            if sym not in seen_sym:
                seen_sym.add(sym)
                symbols.append(sym)
                if not section_stack:
                    section_stack = [sym]

    # Add up to 24 frequent/notable multi-char identifiers (case-preserving)
    for m in _IDENT_RE.finditer(text):
        tok = m.group(0)
        if tok not in seen_sym and ("_" in tok or any(c.isupper() for c in tok[1:])):
            seen_sym.add(tok)
            symbols.append(tok)
            if len(symbols) >= 32:
                break

    next_active = tuple(section_stack)
    return next_active, tuple(symbols), next_active


def _is_utf8_char_start(b: int) -> bool:
    """Return True if byte *b* is ASCII or a UTF-8 leading byte (not continuation 10xxxxxx)."""
    return (b & 0xC0) != 0x80


def _adjust_utf8_boundary(buf: bytes | bytearray, pos: int, *, minimum: int = 1) -> int:
    """Walk backward from *pos* until landing on a valid UTF-8 character boundary."""
    p = max(minimum, min(pos, len(buf)))
    while p > minimum and p < len(buf) and not _is_utf8_char_start(buf[p]):
        p -= 1
    return p


def _pick_split_offset(
    buf: bytes | bytearray,
    target_bytes: int,
    min_bytes: int,
) -> int:
    """Choose a structural & UTF-8 safe split offset near *target_bytes* inside *buf*."""
    n = len(buf)
    if n <= target_bytes:
        return n
    lo = max(1, min(min_bytes, target_bytes - 1))
    hi = min(n, target_bytes)
    window = bytes(buf[lo:hi])

    # Prefer natural section / paragraph / line / sentence boundaries
    for sep in (b"\n# ", b"\n## ", b"\nclass ", b"\ndef ", b"\npub fn ", b"\nfn ", b"\n\n"):
        idx = window.rfind(sep)
        if idx != -1 and (lo + idx) >= lo:
            cand = lo + idx + 1  # Keep leading newline cleanly or start on heading line
            return _adjust_utf8_boundary(buf, cand, minimum=lo)

    for sep in (b"\n", b". ", b"; ", b" "):
        idx = window.rfind(sep)
        if idx != -1:
            cand = lo + idx + len(sep)
            return _adjust_utf8_boundary(buf, cand, minimum=lo)

    return _adjust_utf8_boundary(buf, hi, minimum=lo)


def _utf8_tail_slice(data: bytes, max_bytes: int) -> bytes:
    """Extract up to *max_bytes* trailing bytes aligned on a valid UTF-8 char start."""
    if max_bytes <= 0 or not data:
        return b""
    if len(data) <= max_bytes:
        start = 0
    else:
        start = len(data) - max_bytes
    while start < len(data) and not _is_utf8_char_start(data[start]):
        start += 1
    return data[start:]


class VerbatimSpan(BaseModel):
    """Metadata handle & exact offsets for an out-of-core verbatim text/byte span."""

    span_id: str
    tenant_id: str = "default"
    doc_id: str
    ordinal: int
    byte_start: int
    byte_end: int
    context_byte_start: int
    context_byte_end: int
    char_len: int
    token_estimate: int
    content_hash: str
    section_path: tuple[str, ...] = ()
    symbols: tuple[str, ...] = ()
    content_ref: str = ""
    created_at: float = Field(default_factory=time.time)

    def to_evidence_node(self) -> EvidenceNode:
        """Project compact metadata (no raw payload bloat) into a commit-ready EvidenceNode."""
        return EvidenceNode(
            id=f"ev_{self.span_id}",
            claim_id=self.doc_id,
            source_uri=self.content_ref or f"span://{self.tenant_id}/{self.doc_id}/{self.span_id}",
            methodology="verbatim_streaming_ingest",
            scope=Scope(tenant_id=self.tenant_id),
            provenance=Provenance(
                created_by="span_store",
                source_type="observed",
                reason=f"Out-of-core verbatim span {self.doc_id}#{self.ordinal}",
            ),
            properties={
                "domain": "large_io_span",
                "span_id": self.span_id,
                "doc_id": self.doc_id,
                "ordinal": self.ordinal,
                "byte_start": self.byte_start,
                "byte_end": self.byte_end,
                "context_byte_start": self.context_byte_start,
                "context_byte_end": self.context_byte_end,
                "char_len": self.char_len,
                "token_estimate": self.token_estimate,
                "content_hash": self.content_hash,
                "section_path": list(self.section_path),
                "symbols": list(self.symbols),
                "content_ref": self.content_ref,
            },
        )


@dataclass(frozen=True)
class DocumentManifest:
    """Summary manifest committed per ingested document."""

    tenant_id: str
    doc_id: str
    span_count: int
    total_bytes: int
    total_chars: int
    total_tokens_est: int
    content_hash: str
    source_uri: str = ""
    created_at: float = 0.0


class ISpanStore(ABC):
    """Abstract out-of-core verbatim span persistence contract with tenant isolation."""

    @abstractmethod
    def put_document_header(self, manifest: DocumentManifest) -> None: ...

    @abstractmethod
    def put_spans_batch(
        self,
        items: Sequence[tuple[VerbatimSpan, bytes, bytes]],
    ) -> None:
        """Persist a batch of `(span, canonical_bytes, context_bytes)` tuples atomically."""
        ...

    @abstractmethod
    def get_span(self, tenant_id: str, span_id: str) -> VerbatimSpan | None: ...

    @abstractmethod
    def read_span_bytes(
        self, tenant_id: str, span_id: str, *, include_overlap: bool = False
    ) -> bytes | None: ...

    @abstractmethod
    def list_document_spans(self, tenant_id: str, doc_id: str) -> list[VerbatimSpan]: ...

    @abstractmethod
    def get_document_manifest(self, tenant_id: str, doc_id: str) -> DocumentManifest | None: ...

    @abstractmethod
    def delete_document(self, tenant_id: str, doc_id: str) -> int: ...

    def delete_document_spans_from(self, tenant_id: str, doc_id: str, from_ordinal: int) -> int:
        """Delete spans with ``ordinal >= from_ordinal`` when overwriting an existing document."""
        return 0

    @abstractmethod
    def list_all_documents(self) -> list[tuple[str, str]]:
        """List all persisted ``(tenant_id, doc_id)`` pairs ordered deterministically."""
        ...

    def read_span_text(
        self,
        tenant_id: str,
        span_id: str,
        *,
        include_overlap: bool = False,
        errors: str = "replace",
    ) -> str | None:
        raw = self.read_span_bytes(tenant_id, span_id, include_overlap=include_overlap)
        return raw.decode("utf-8", errors=errors) if raw is not None else None

    def read_spans_bytes_batch(
        self,
        tenant_id: str,
        span_ids: Sequence[str],
        *,
        include_overlap: bool = False,
    ) -> dict[str, bytes]:
        """Batch-fetch span payloads by ``span_id`` (overrideable for single-query I/O)."""
        out: dict[str, bytes] = {}
        for sid in span_ids:
            raw = self.read_span_bytes(tenant_id, sid, include_overlap=include_overlap)
            if raw is not None:
                out[sid] = raw
        return out

    def read_spans_text_batch(
        self,
        tenant_id: str,
        span_ids: Sequence[str],
        *,
        include_overlap: bool = False,
        errors: str = "replace",
    ) -> dict[str, str]:
        """Batch-decode UTF-8 span texts for a slice of ``span_id``s."""
        raw_map = self.read_spans_bytes_batch(tenant_id, span_ids, include_overlap=include_overlap)
        return {sid: raw.decode("utf-8", errors=errors) for sid, raw in raw_map.items()}

    def iter_document_canonical_bytes(
        self, tenant_id: str, doc_id: str, *, verify_hashes: bool = True
    ) -> Iterator[bytes]:
        """Stream canonical byte slices in ordinal order via bounded SQL batches."""
        spans = self.list_document_spans(tenant_id, doc_id)
        batch_sz = 256
        for pos in range(0, len(spans), batch_sz):
            chunk_spans = spans[pos : pos + batch_sz]
            raw_map = self.read_spans_bytes_batch(
                tenant_id, [s.span_id for s in chunk_spans], include_overlap=False
            )
            for sp in chunk_spans:
                raw = raw_map.get(sp.span_id)
                if raw is None:
                    raise KeyError(
                        f"Missing payload for span {sp.span_id!r} in tenant {tenant_id!r}"
                    )
                if verify_hashes and _digest_bytes(raw) != sp.content_hash:
                    raise ValueError(
                        f"Integrity hash mismatch on span {sp.span_id!r} (doc {doc_id!r})"
                    )
                yield raw

    def reconstruct_bytes(
        self, tenant_id: str, doc_id: str, *, verify_hashes: bool = True
    ) -> bytes:
        """Reconstruct exact original document bytes from canonical disjoint spans."""
        spans = self.list_document_spans(tenant_id, doc_id)
        chunks = list(
            self.iter_document_canonical_bytes(tenant_id, doc_id, verify_hashes=verify_hashes)
        )
        out = b"".join(chunks)
        manifest = self.get_document_manifest(tenant_id, doc_id)
        expected = _manifest_digest_from_span_hashes([s.content_hash for s in spans])
        if manifest is not None and verify_hashes and expected != manifest.content_hash:
            raise ValueError(f"Document digest mismatch on reconstruction of {doc_id!r}")
        return out

    def reconstruct_text(
        self,
        tenant_id: str,
        doc_id: str,
        *,
        verify_hashes: bool = True,
        errors: str = "strict",
    ) -> str:
        """Reconstruct exact original UTF-8 text from canonical disjoint spans."""
        return self.reconstruct_bytes(tenant_id, doc_id, verify_hashes=verify_hashes).decode(
            "utf-8", errors=errors
        )


class InMemorySpanStore(ISpanStore):
    """In-memory multi-tenant implementation of `ISpanStore` for fast tests and replay."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._docs: dict[tuple[str, str], DocumentManifest] = {}
        self._spans: dict[tuple[str, str], tuple[VerbatimSpan, bytes, bytes]] = {}
        self._doc_order: dict[tuple[str, str], list[str]] = {}

    def put_document_header(self, manifest: DocumentManifest) -> None:
        with self._lock:
            self._docs[(manifest.tenant_id, manifest.doc_id)] = manifest

    def put_spans_batch(self, items: Sequence[tuple[VerbatimSpan, bytes, bytes]]) -> None:
        with self._lock:
            for sp, canonical_b, context_b in items:
                self._spans[(sp.tenant_id, sp.span_id)] = (sp, canonical_b, context_b)
                key = (sp.tenant_id, sp.doc_id)
                order = self._doc_order.setdefault(key, [])
                if sp.span_id not in order:
                    order.append(sp.span_id)

    def get_span(self, tenant_id: str, span_id: str) -> VerbatimSpan | None:
        with self._lock:
            entry = self._spans.get((tenant_id, span_id))
            return entry[0] if entry is not None else None

    def read_span_bytes(
        self, tenant_id: str, span_id: str, *, include_overlap: bool = False
    ) -> bytes | None:
        with self._lock:
            entry = self._spans.get((tenant_id, span_id))
            if entry is None:
                return None
            return entry[2] if include_overlap else entry[1]

    def delete_document_spans_from(self, tenant_id: str, doc_id: str, from_ordinal: int) -> int:
        with self._lock:
            key = (tenant_id, doc_id)
            ids = self._doc_order.get(key, [])
            kept: list[str] = []
            removed = 0
            for sid in ids:
                entry = self._spans.get((tenant_id, sid))
                if entry is not None and entry[0].ordinal >= from_ordinal:
                    del self._spans[(tenant_id, sid)]
                    removed += 1
                else:
                    kept.append(sid)
            self._doc_order[key] = kept
            return removed

    def list_document_spans(self, tenant_id: str, doc_id: str) -> list[VerbatimSpan]:
        with self._lock:
            ids = self._doc_order.get((tenant_id, doc_id), ())
            spans = [
                self._spans[(tenant_id, sid)][0] for sid in ids if (tenant_id, sid) in self._spans
            ]
            spans.sort(key=lambda s: s.ordinal)
            return spans

    def get_document_manifest(self, tenant_id: str, doc_id: str) -> DocumentManifest | None:
        with self._lock:
            return self._docs.get((tenant_id, doc_id))

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        with self._lock:
            ids = self._doc_order.pop((tenant_id, doc_id), [])
            for sid in ids:
                self._spans.pop((tenant_id, sid), None)
            self._docs.pop((tenant_id, doc_id), None)
            return len(ids)

    def list_all_documents(self) -> list[tuple[str, str]]:
        with self._lock:
            return sorted(self._docs.keys())


_CREATE_SPAN_SCHEMA = """
CREATE TABLE IF NOT EXISTS hcir_documents (
    tenant_id        TEXT NOT NULL,
    doc_id           TEXT NOT NULL,
    span_count       INTEGER NOT NULL DEFAULT 0,
    total_bytes      INTEGER NOT NULL DEFAULT 0,
    total_chars      INTEGER NOT NULL DEFAULT 0,
    total_tokens_est INTEGER NOT NULL DEFAULT 0,
    content_hash     TEXT NOT NULL,
    source_uri       TEXT NOT NULL DEFAULT '',
    created_at       REAL NOT NULL,
    PRIMARY KEY (tenant_id, doc_id)
);

CREATE TABLE IF NOT EXISTS hcir_spans (
    tenant_id           TEXT NOT NULL,
    span_id             TEXT NOT NULL,
    doc_id              TEXT NOT NULL,
    ordinal             INTEGER NOT NULL,
    byte_start          INTEGER NOT NULL,
    byte_end            INTEGER NOT NULL,
    context_byte_start  INTEGER NOT NULL,
    context_byte_end    INTEGER NOT NULL,
    char_len            INTEGER NOT NULL,
    token_estimate      INTEGER NOT NULL,
    content_hash        TEXT NOT NULL,
    section_path_json   TEXT NOT NULL DEFAULT '[]',
    symbols_json        TEXT NOT NULL DEFAULT '[]',
    content_ref         TEXT NOT NULL DEFAULT '',
    canonical_bytes     BLOB NOT NULL,
    context_bytes       BLOB NOT NULL,
    created_at          REAL NOT NULL,
    PRIMARY KEY (tenant_id, span_id)
);

CREATE INDEX IF NOT EXISTS idx_hcir_spans_doc
    ON hcir_spans(tenant_id, doc_id, ordinal);
CREATE INDEX IF NOT EXISTS idx_hcir_spans_hash
    ON hcir_spans(tenant_id, content_hash);
"""


class SQLiteSpanStore(ISpanStore):
    """Persistent out-of-core SQLite span store isolated cleanly from `hcir_events`."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        compress_blobs: bool = True,
        compression_threshold: int = 256,
        profile: str = "semantic_memory",
    ) -> None:
        self._db_path = ":memory:" if str(db_path) == ":memory:" else os.fspath(db_path)
        self._lock = threading.RLock()
        self._compress_blobs = bool(compress_blobs)
        self._compression_threshold = max(64, int(compression_threshold))
        self._profile = profile
        self._batch_depth = 0
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = open_connection(
            self._db_path,
            profile=self._profile,
            check_same_thread=False,
            timeout=30.0,
        )
        self._persistent_conn: sqlite3.Connection | None = conn
        self._finalizer = weakref.finalize(self, conn.close)
        with self._conn() as c:
            c.executescript(_CREATE_SPAN_SCHEMA)
            c.commit()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._persistent_conn is not None:
                yield self._persistent_conn
                return
            conn = open_connection(self._db_path, profile=self._profile, timeout=30.0)
            try:
                yield conn
            finally:
                conn.close()

    def _maybe_commit(self, conn: sqlite3.Connection) -> None:
        if self._batch_depth == 0:
            conn.commit()

    @contextmanager
    def batch_write(self) -> Iterator[None]:
        """Defer SQLite commits across a multi-document ingestion batch."""
        with self._lock:
            self._batch_depth += 1
        completed = False
        try:
            yield
            completed = True
        finally:
            with self._lock:
                self._batch_depth = max(0, self._batch_depth - 1)
                if completed and self._batch_depth == 0 and self._persistent_conn is not None:
                    self._persistent_conn.commit()

    def close(self) -> None:
        with self._lock:
            if self._persistent_conn is not None:
                self._persistent_conn = None
                self._finalizer()

    def put_document_header(self, manifest: DocumentManifest) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO hcir_documents (
                    tenant_id, doc_id, span_count, total_bytes, total_chars,
                    total_tokens_est, content_hash, source_uri, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, doc_id) DO UPDATE SET
                    span_count = excluded.span_count,
                    total_bytes = excluded.total_bytes,
                    total_chars = excluded.total_chars,
                    total_tokens_est = excluded.total_tokens_est,
                    content_hash = excluded.content_hash,
                    source_uri = excluded.source_uri,
                    created_at = excluded.created_at
                """,
                (
                    manifest.tenant_id,
                    manifest.doc_id,
                    manifest.span_count,
                    manifest.total_bytes,
                    manifest.total_chars,
                    manifest.total_tokens_est,
                    manifest.content_hash,
                    manifest.source_uri,
                    manifest.created_at,
                ),
            )
            self._maybe_commit(conn)

    def put_spans_batch(self, items: Sequence[tuple[VerbatimSpan, bytes, bytes]]) -> None:
        if not items:
            return
        rows = [
            (
                sp.tenant_id,
                sp.span_id,
                sp.doc_id,
                sp.ordinal,
                sp.byte_start,
                sp.byte_end,
                sp.context_byte_start,
                sp.context_byte_end,
                sp.char_len,
                sp.token_estimate,
                sp.content_hash,
                json.dumps(list(sp.section_path)),
                json.dumps(list(sp.symbols)),
                sp.content_ref,
                canonical_b
                if not self._compress_blobs
                else _compress_blob(canonical_b, self._compression_threshold),
                context_b
                if not self._compress_blobs
                else _compress_blob(context_b, self._compression_threshold),
                sp.created_at,
            )
            for sp, canonical_b, context_b in items
        ]
        with self._conn() as conn:
            conn.executemany(
                """
                INSERT INTO hcir_spans (
                    tenant_id, span_id, doc_id, ordinal, byte_start, byte_end,
                    context_byte_start, context_byte_end, char_len, token_estimate,
                    content_hash, section_path_json, symbols_json, content_ref,
                    canonical_bytes, context_bytes, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(tenant_id, span_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    ordinal = excluded.ordinal,
                    byte_start = excluded.byte_start,
                    byte_end = excluded.byte_end,
                    context_byte_start = excluded.context_byte_start,
                    context_byte_end = excluded.context_byte_end,
                    char_len = excluded.char_len,
                    token_estimate = excluded.token_estimate,
                    content_hash = excluded.content_hash,
                    section_path_json = excluded.section_path_json,
                    symbols_json = excluded.symbols_json,
                    content_ref = excluded.content_ref,
                    canonical_bytes = excluded.canonical_bytes,
                    context_bytes = excluded.context_bytes,
                    created_at = excluded.created_at
                """,
                rows,
            )
            self._maybe_commit(conn)

    def _row_to_span(self, row: tuple[Any, ...]) -> VerbatimSpan:
        return VerbatimSpan(
            tenant_id=str(row[0]),
            span_id=str(row[1]),
            doc_id=str(row[2]),
            ordinal=int(row[3]),
            byte_start=int(row[4]),
            byte_end=int(row[5]),
            context_byte_start=int(row[6]),
            context_byte_end=int(row[7]),
            char_len=int(row[8]),
            token_estimate=int(row[9]),
            content_hash=str(row[10]),
            section_path=tuple(json.loads(row[11])),
            symbols=tuple(json.loads(row[12])),
            content_ref=str(row[13]),
            created_at=float(row[14]),
        )

    def get_span(self, tenant_id: str, span_id: str) -> VerbatimSpan | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT tenant_id, span_id, doc_id, ordinal, byte_start, byte_end,
                       context_byte_start, context_byte_end, char_len, token_estimate,
                       content_hash, section_path_json, symbols_json, content_ref, created_at
                FROM hcir_spans
                WHERE tenant_id = ? AND span_id = ?
                """,
                (tenant_id, span_id),
            ).fetchone()
            return self._row_to_span(row) if row is not None else None

    def read_span_bytes(
        self, tenant_id: str, span_id: str, *, include_overlap: bool = False
    ) -> bytes | None:
        col = "context_bytes" if include_overlap else "canonical_bytes"
        with self._conn() as conn:
            row = conn.execute(
                f"SELECT {col} FROM hcir_spans WHERE tenant_id = ? AND span_id = ?",  # nosec B608
                (tenant_id, span_id),
            ).fetchone()
            if row is None:
                return None
            raw = bytes(row[0])
            return _decompress_blob(raw) if self._compress_blobs else raw

    def read_spans_bytes_batch(
        self,
        tenant_id: str,
        span_ids: Sequence[str],
        *,
        include_overlap: bool = False,
    ) -> dict[str, bytes]:
        if not span_ids:
            return {}
        col = "context_bytes" if include_overlap else "canonical_bytes"
        out: dict[str, bytes] = {}
        chunk_sz = 450  # Respect SQLite SQLITE_MAX_VARIABLE_NUMBER cleanly
        with self._conn() as conn:
            for pos in range(0, len(span_ids), chunk_sz):
                batch_ids = list(dict.fromkeys(span_ids[pos : pos + chunk_sz]))
                placeholders = ",".join("?" for _ in batch_ids)
                rows = conn.execute(
                    f"SELECT span_id, {col} FROM hcir_spans WHERE tenant_id = ? AND span_id IN ({placeholders})",  # nosec B608
                    (tenant_id, *batch_ids),
                ).fetchall()
                for r in rows:
                    raw = bytes(r[1])
                    out[str(r[0])] = _decompress_blob(raw) if self._compress_blobs else raw
        return out

    def list_document_spans(self, tenant_id: str, doc_id: str) -> list[VerbatimSpan]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT tenant_id, span_id, doc_id, ordinal, byte_start, byte_end,
                       context_byte_start, context_byte_end, char_len, token_estimate,
                       content_hash, section_path_json, symbols_json, content_ref, created_at
                FROM hcir_spans
                WHERE tenant_id = ? AND doc_id = ?
                ORDER BY ordinal ASC
                """,
                (tenant_id, doc_id),
            ).fetchall()
            return [self._row_to_span(r) for r in rows]

    def get_document_manifest(self, tenant_id: str, doc_id: str) -> DocumentManifest | None:
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT tenant_id, doc_id, span_count, total_bytes, total_chars,
                       total_tokens_est, content_hash, source_uri, created_at
                FROM hcir_documents
                WHERE tenant_id = ? AND doc_id = ?
                """,
                (tenant_id, doc_id),
            ).fetchone()
            if row is None:
                return None
            return DocumentManifest(
                tenant_id=str(row[0]),
                doc_id=str(row[1]),
                span_count=int(row[2]),
                total_bytes=int(row[3]),
                total_chars=int(row[4]),
                total_tokens_est=int(row[5]),
                content_hash=str(row[6]),
                source_uri=str(row[7]),
                created_at=float(row[8]),
            )

    def delete_document_spans_from(self, tenant_id: str, doc_id: str, from_ordinal: int) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM hcir_spans WHERE tenant_id = ? AND doc_id = ? AND ordinal >= ?",
                (tenant_id, doc_id, int(from_ordinal)),
            )
            self._maybe_commit(conn)
            return int(cur.rowcount)

    def delete_document(self, tenant_id: str, doc_id: str) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM hcir_spans WHERE tenant_id = ? AND doc_id = ?",
                (tenant_id, doc_id),
            )
            conn.execute(
                "DELETE FROM hcir_documents WHERE tenant_id = ? AND doc_id = ?",
                (tenant_id, doc_id),
            )
            self._maybe_commit(conn)
            return int(cur.rowcount)

    def list_all_documents(self) -> list[tuple[str, str]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT tenant_id, doc_id FROM hcir_documents ORDER BY tenant_id, doc_id"
            ).fetchall()
            return [(str(r[0]), str(r[1])) for r in rows]


def ingest_stream(
    store: ISpanStore,
    chunks: Iterable[bytes | str],
    *,
    tenant_id: str,
    doc_id: str,
    target_span_bytes: int = 6144,
    min_span_bytes: int = 2048,
    overlap_bytes: int = 512,
    source_uri: str = "",
    commit_batch_size: int = 64,
    workspace: Any | None = None,
    hybrid_index: Any | None = None,
) -> DocumentManifest:
    """Stream arbitrary byte/text chunks into lossless out-of-core spans without full buffering.

    Default ``target_span_bytes=6144`` (~1.5k tokens) yields bounded ~1k–2k token spans
    aligned on structural & UTF-8 boundaries, updating optional workspace evidence nodes
    and ``hybrid_index`` incrementally.
    """
    target_b = max(256, int(target_span_bytes))
    min_b = max(64, min(int(min_span_bytes), target_b - 64))
    ov_b = max(0, int(overlap_bytes))
    buf = bytearray()
    prev_tail = b""
    active_section: tuple[str, ...] = ()
    byte_cursor = 0
    total_chars = 0
    total_tokens_est = 0
    ordinal = 0
    span_hashes: list[str] = []
    pending_store: list[tuple[VerbatimSpan, bytes, bytes]] = []
    pending_tx_ops: list[TransactionOperation] = []

    def _flush() -> None:
        if pending_store:
            store.put_spans_batch(pending_store)
            pending_store.clear()
        if workspace is not None and pending_tx_ops:
            workspace.commit_operations(
                list(pending_tx_ops),
                author="span_store_ingester",
                tenant_id=tenant_id,
            )
            pending_tx_ops.clear()

    def _emit_slice(canonical_b: bytes) -> None:
        nonlocal ordinal, byte_cursor, total_chars, total_tokens_est, prev_tail, active_section
        start_b = byte_cursor
        end_b = start_b + len(canonical_b)
        byte_cursor = end_b

        context_b = prev_tail + canonical_b if ov_b > 0 and prev_tail else canonical_b
        ctx_start = start_b - (len(context_b) - len(canonical_b))
        ctx_end = end_b

        text_slice = canonical_b.decode("utf-8", errors="replace")
        char_len = len(text_slice)
        total_chars += char_len
        tok_est = max(1, (char_len + 3) // 4) if text_slice else 0
        total_tokens_est += tok_est
        sec_path, syms, active_section = _extract_structural_metadata(text_slice, active_section)

        span_hash = _digest_bytes(canonical_b)
        span_hashes.append(span_hash)

        span_id = f"{doc_id}::s{ordinal:06d}"
        ref = f"sqlite://hcir_spans/{tenant_id}/{doc_id}/{span_id}#{span_hash[:16]}"
        sp = VerbatimSpan(
            span_id=span_id,
            tenant_id=tenant_id,
            doc_id=doc_id,
            ordinal=ordinal,
            byte_start=start_b,
            byte_end=end_b,
            context_byte_start=ctx_start,
            context_byte_end=ctx_end,
            char_len=char_len,
            token_estimate=tok_est,
            content_hash=span_hash,
            section_path=sec_path,
            symbols=syms,
            content_ref=ref,
        )
        pending_store.append((sp, canonical_b, context_b))
        if workspace is not None:
            ev = sp.to_evidence_node()
            pending_tx_ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=ev.id,
                    node_data=ev.model_dump(),
                )
            )
        if hybrid_index is not None:
            ctx_text = context_b.decode("utf-8", errors="replace")
            hybrid_index.upsert_span(
                tenant_id=tenant_id,
                span_id=span_id,
                doc_id=doc_id,
                ordinal=ordinal,
                text=ctx_text,
                symbols=syms,
                section_path=sec_path,
            )

        prev_tail = _utf8_tail_slice(canonical_b, ov_b) if ov_b > 0 else b""
        ordinal += 1
        if len(pending_store) >= commit_batch_size:
            _flush()

    for raw_piece in chunks:
        piece_b = raw_piece.encode("utf-8") if isinstance(raw_piece, str) else raw_piece
        if not piece_b:
            continue
        buf.extend(piece_b)
        while len(buf) >= target_b:
            cut = _pick_split_offset(buf, target_b, min_b)
            canonical_b = bytes(buf[:cut])
            del buf[:cut]
            _emit_slice(canonical_b)

    if buf:
        _emit_slice(bytes(buf))
        buf.clear()

    _flush()
    if hasattr(store, "delete_document_spans_from"):
        store.delete_document_spans_from(tenant_id, doc_id, ordinal)
    doc_hash = _manifest_digest_from_span_hashes(span_hashes)

    manifest = DocumentManifest(
        tenant_id=tenant_id,
        doc_id=doc_id,
        span_count=ordinal,
        total_bytes=byte_cursor,
        total_chars=total_chars,
        total_tokens_est=total_tokens_est,
        content_hash=doc_hash,
        source_uri=source_uri,
        created_at=time.time(),
    )
    store.put_document_header(manifest)
    return manifest


def ingest_text(
    store: ISpanStore,
    text_or_bytes: str | bytes,
    *,
    tenant_id: str,
    doc_id: str,
    target_span_bytes: int = 6144,
    min_span_bytes: int = 2048,
    overlap_bytes: int = 512,
    source_uri: str = "",
    commit_batch_size: int = 64,
    workspace: Any | None = None,
    hybrid_index: Any | None = None,
    use_native: bool = True,
) -> DocumentManifest:
    """Ingest bytes/text via native Rust chunking & hashing (with exact Python fallback)."""
    raw = text_or_bytes.encode("utf-8") if isinstance(text_or_bytes, str) else text_or_bytes
    if use_native and _rust_chunk_and_extract is not None:
        if not raw:
            manifest = DocumentManifest(
                tenant_id=tenant_id,
                doc_id=doc_id,
                span_count=0,
                total_bytes=0,
                total_chars=0,
                total_tokens_est=0,
                content_hash=_manifest_digest_from_span_hashes([]),
                source_uri=source_uri,
                created_at=time.time(),
            )
            store.put_document_header(manifest)
            return manifest

        target_b = max(256, int(target_span_bytes))
        min_b = max(64, min(int(min_span_bytes), target_b - 64))
        ov_b = max(0, int(overlap_bytes))
        native_rows = _rust_chunk_and_extract(raw, target_b, min_b, ov_b, [])

        span_hashes: list[str] = []
        pending_store: list[tuple[VerbatimSpan, bytes, bytes]] = []
        pending_index: list[tuple[str, str, str, int, str, Sequence[str], Sequence[str]]] = []
        pending_tx_ops: list[TransactionOperation] = []
        total_chars = 0
        total_tokens_est = 0
        created_ts = time.time()

        def _flush_native() -> None:
            if pending_store:
                store.put_spans_batch(pending_store)
                pending_store.clear()
            if hybrid_index is not None and pending_index:
                batch_upsert = getattr(hybrid_index, "upsert_spans_batch", None)
                if callable(batch_upsert):
                    batch_upsert(pending_index)
                else:
                    for tid_i, sid_i, did_i, ord_i, txt_i, sym_i, sec_i in pending_index:
                        hybrid_index.upsert_span(
                            tenant_id=tid_i,
                            span_id=sid_i,
                            doc_id=did_i,
                            ordinal=ord_i,
                            text=txt_i,
                            symbols=sym_i,
                            section_path=sec_i,
                        )
                pending_index.clear()
            if workspace is not None and pending_tx_ops:
                workspace.commit_operations(
                    list(pending_tx_ops),
                    author="span_store_ingester",
                    tenant_id=tenant_id,
                )
                pending_tx_ops.clear()

        for ordinal, (bs, be, cbs, cbe, ch_len, tok_est, s_hash, sec_p, syms_p) in enumerate(
            native_rows
        ):
            canonical_b = raw[bs:be]
            context_b = raw[cbs:cbe]
            total_chars += int(ch_len)
            total_tokens_est += int(tok_est)
            span_hashes.append(str(s_hash))
            span_id = f"{doc_id}::s{ordinal:06d}"
            ref = f"sqlite://hcir_spans/{tenant_id}/{doc_id}/{span_id}#{s_hash[:16]}"
            sp = VerbatimSpan(
                span_id=span_id,
                tenant_id=tenant_id,
                doc_id=doc_id,
                ordinal=ordinal,
                byte_start=int(bs),
                byte_end=int(be),
                context_byte_start=int(cbs),
                context_byte_end=int(cbe),
                char_len=int(ch_len),
                token_estimate=int(tok_est),
                content_hash=str(s_hash),
                section_path=tuple(sec_p),
                symbols=tuple(syms_p),
                content_ref=ref,
                created_at=created_ts,
            )
            pending_store.append((sp, canonical_b, context_b))
            if workspace is not None:
                ev = sp.to_evidence_node()
                pending_tx_ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=ev.id,
                        node_data=ev.model_dump(),
                    )
                )
            if hybrid_index is not None:
                ctx_text = context_b.decode("utf-8", errors="replace")
                pending_index.append(
                    (tenant_id, span_id, doc_id, ordinal, ctx_text, sp.symbols, sp.section_path)
                )
            if len(pending_store) >= commit_batch_size:
                _flush_native()

        _flush_native()
        if hasattr(store, "delete_document_spans_from"):
            store.delete_document_spans_from(tenant_id, doc_id, len(native_rows))
        manifest = DocumentManifest(
            tenant_id=tenant_id,
            doc_id=doc_id,
            span_count=len(native_rows),
            total_bytes=len(raw),
            total_chars=total_chars,
            total_tokens_est=total_tokens_est,
            content_hash=_manifest_digest_from_span_hashes(span_hashes),
            source_uri=source_uri,
            created_at=time.time(),
        )
        store.put_document_header(manifest)
        return manifest

    chunk_sz = 32768

    def _iter_slices() -> Iterator[bytes]:
        if not raw:
            return
        for pos in range(0, len(raw), chunk_sz):
            yield raw[pos : pos + chunk_sz]

    return ingest_stream(
        store,
        _iter_slices(),
        tenant_id=tenant_id,
        doc_id=doc_id,
        target_span_bytes=target_span_bytes,
        min_span_bytes=min_span_bytes,
        overlap_bytes=overlap_bytes,
        source_uri=source_uri,
        commit_batch_size=commit_batch_size,
        workspace=workspace,
        hybrid_index=hybrid_index,
    )


__all__ = [
    "DocumentManifest",
    "ISpanStore",
    "InMemorySpanStore",
    "SQLiteSpanStore",
    "VerbatimSpan",
    "has_native_span_ops",
    "ingest_stream",
    "ingest_text",
    "parallel_filter_matching_indices",
    "parallel_scan_terms_lines",
]
