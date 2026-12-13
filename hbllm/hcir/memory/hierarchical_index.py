"""Three-Level HCIR Hierarchical Representation & Cross-Span Relational Graph (Phase P1).

Converts out-of-core Level-0 ``VerbatimSpan`` streams into:
- Level 0: Verbatim spans & lightweight ``EvidenceNode`` handles (via ``span_store``).
- Level 1: Structural ``SectionSummary`` aggregations (8–16 spans per section)
  committed as ``ConceptNode``s with ``CONTAINS`` / ``PART_OF`` edges.
- Level 2: Persistent ``GlobalCorpusMap`` directory + symbol-to-section &
  definition/reference indexes enabling targeted navigation without raw scans.
- Cross-Span Graph (Rust ``NativeCrossSpanGraph`` with pure-Python parity fallback):
  incremental ``DEFINES``, ``REFERENCES``, ``DEPENDS_ON``, ``DERIVED_FROM``, and
  ``CONTRADICTS`` linking across 1M+ token distances.

Strict invariants:
- Zero LLM imports and zero raw ``sqlite3`` calls inside ``hbllm/hcir/memory/``.
- Streaming span-by-span construction: never holds the full corpus in Python memory.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from hbllm.hcir.graph import ClaimNode, ConceptNode, HCIREdge, HCIREdgeType
from hbllm.hcir.language.core.discourse import DiscourseSegmenter
from hbllm.hcir.language.reading_curriculum import extract_propositions_from_text
from hbllm.hcir.stores.span_store import ISpanStore, VerbatimSpan
from hbllm.hcir.tier_types import WorkspaceTier
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

logger = logging.getLogger(__name__)

try:
    from hbllm_knowledge_graph import (  # type: ignore[import-not-found]
        NativeCrossSpanGraph as _RustNativeCrossSpanGraph,
    )
except (ImportError, AttributeError):
    _RustNativeCrossSpanGraph = None

# ═══════════════════════════════════════════════════════════════════════════
# Regex / Structural Extractors (Deterministic Core — Zero LLM)
# ═══════════════════════════════════════════════════════════════════════════

_PY_DEF_RE = re.compile(
    r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\(([^)]*)\))?"
)
_RUST_DEF_RE = re.compile(
    r"^\s*(?:pub(?:\([^)]+\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_JS_DEF_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?(?:function|class|interface)\s+([A-Za-z_][A-Za-z0-9_]*)"
)
_GLOSSARY_DEF_RE = re.compile(r"^\s*[-*]?\s*\*\*([A-Za-z_][A-Za-z0-9_:\- ]{1,48})\*\*:\s+(.+)$")

_PY_IMPORT_RE = re.compile(
    r"^\s*(?:from\s+([A-Za-z0-9_.]+)\s+import\s+(.+)|import\s+([A-Za-z0-9_.,\s]+))"
)
_RUST_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+([A-Za-z0-9_:]+)")
_CALL_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{2,63})\s*\(")

_IS_STATE_CLAIM_RE = re.compile(
    r"^(?:the\s+|a\s+|an\s+)?([A-Za-z_][A-Za-z0-9_\-]{2,63})\s+"
    r"(is|are|must|shall|should|can|will)\s+(not\s+)?(.+?)(?:[.!;]|$)",
    re.IGNORECASE,
)
_DEPENDS_CLAUSE_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_\-]{2,63})\s+(?:depends\s+on|requires|imports|inherits)\s+"
    r"(?:the\s+|a\s+|an\s+)?([A-Za-z_][A-Za-z0-9_.\-:]{2,63})\b",
    re.IGNORECASE,
)

_CALL_STOPWORDS: frozenset[str] = frozenset(
    {
        "if",
        "elif",
        "else",
        "for",
        "while",
        "with",
        "return",
        "yield",
        "raise",
        "assert",
        "print",
        "len",
        "str",
        "int",
        "float",
        "bool",
        "list",
        "dict",
        "set",
        "tuple",
        "range",
        "enumerate",
        "zip",
        "sum",
        "min",
        "max",
        "abs",
        "any",
        "all",
        "isinstance",
        "issubclass",
        "getattr",
        "setattr",
        "hasattr",
        "super",
        "def",
        "class",
        "fn",
        "match",
    }
)

_ANTONYM_PAIRS: dict[str, str] = {
    "enabled": "disabled",
    "disabled": "enabled",
    "true": "false",
    "false": "true",
    "allowed": "forbidden",
    "forbidden": "allowed",
    "active": "inactive",
    "inactive": "active",
    "required": "optional",
    "optional": "required",
    "valid": "invalid",
    "invalid": "valid",
}


def _symbol_node_id(tenant_id: str, doc_id: str, symbol: str) -> str:
    return f"sym::{tenant_id}::{doc_id}::{symbol}"


def _section_node_id(tenant_id: str, doc_id: str, ordinal: int) -> str:
    return f"sec::{tenant_id}::{doc_id}::{ordinal:05d}"


def _doc_node_id(tenant_id: str, doc_id: str) -> str:
    return f"doc::{tenant_id}::{doc_id}"


def _collection_symbol_node_id(
    tenant_id: str, project_id: str, collection_id: str, sym: str
) -> str:
    return f"csym::{tenant_id}::{project_id}::{collection_id}::{sym}"


def _node_belongs_to_allowed_docs(tenant_id: str, node_id: str, allowed: frozenset[str]) -> bool:
    doc_prefix = f"doc::{tenant_id}::"
    if node_id.startswith(doc_prefix):
        return node_id[len(doc_prefix) :] in allowed
    if node_id.startswith("ev_"):
        rest = node_id[3:]
        sep_idx = rest.find("::s")
        if sep_idx != -1:
            return rest[:sep_idx] in allowed
    return True


def _map_node_id(tenant_id: str, doc_id: str) -> str:
    return f"map::{tenant_id}::{doc_id}"


def _span_ev_id(span_id: str) -> str:
    return f"ev_{span_id}"


def _norm_token(raw: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-.]+", "_", raw.strip().lower()).strip("_-.")


def _canonical_predicate_and_polarity(
    subject: str, verb: str, negated: bool, obj_raw: str
) -> tuple[str, str, int]:
    """Normalize claim predicates & literal antonyms so contradictory claims collide deterministically."""
    subj_norm = _norm_token(subject)
    obj_clean = _norm_token(obj_raw.split()[0] if obj_raw.strip() else "")
    polarity = -1 if negated else 1
    if obj_clean in _ANTONYM_PAIRS:
        canon_pair = sorted((obj_clean, _ANTONYM_PAIRS[obj_clean]))
        canonical_val = canon_pair[0]
        if obj_clean != canonical_val:
            polarity *= -1
        return f"state:{_norm_token(verb)}", f"{subj_norm}::{canonical_val}", polarity
    return f"assert:{_norm_token(verb)}", f"{subj_norm}::{_norm_token(obj_raw)[:64]}", polarity


# ═══════════════════════════════════════════════════════════════════════════
# Pure-Python Cross-Span Graph + Rust Parity Wrapper
# ═══════════════════════════════════════════════════════════════════════════


EdgeTriple = tuple[str, str, str]
EdgeBatchItem = tuple[str, str, str, str, str]


@dataclass
class _PyTenantGraph:
    adj: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    rev_adj: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    edge_set: set[EdgeTriple] = field(default_factory=set)
    edge_docs: dict[EdgeTriple, set[str]] = field(default_factory=dict)
    node_meta: dict[str, str] = field(default_factory=dict)
    doc_edges: dict[str, list[EdgeTriple]] = field(default_factory=dict)


class PythonCrossSpanGraph:
    """Pure-Python cross-span relational graph matching ``NativeCrossSpanGraph`` semantics."""

    def __init__(self) -> None:
        self._tenants: dict[str, _PyTenantGraph] = {}

    def _tg(self, tenant_id: str) -> _PyTenantGraph:
        tg = self._tenants.get(tenant_id)
        if tg is None:
            tg = _PyTenantGraph()
            self._tenants[tenant_id] = tg
        return tg

    def put_node(self, tenant_id: str, node_id: str, meta_json: str = "") -> None:
        tg = self._tg(tenant_id)
        if node_id in tg.node_meta:
            if meta_json:
                tg.node_meta[node_id] = meta_json
        else:
            tg.node_meta[node_id] = meta_json

    def link_edge(
        self,
        tenant_id: str,
        source: str,
        relation: str,
        target: str,
        doc_id: str = "",
    ) -> bool:
        tg = self._tg(tenant_id)
        key = (source, relation, target)
        is_new = key not in tg.edge_set
        if doc_id:
            owners = tg.edge_docs.setdefault(key, set())
            if doc_id not in owners:
                owners.add(doc_id)
                tg.doc_edges.setdefault(doc_id, []).append(key)
        if not is_new:
            return False
        tg.edge_set.add(key)
        tg.node_meta.setdefault(source, "")
        tg.node_meta.setdefault(target, "")
        tg.adj.setdefault(source, []).append((target, relation))
        tg.rev_adj.setdefault(target, []).append((source, relation))
        return True

    @staticmethod
    def _is_edge_allowed(
        tenant_id: str,
        tg: _PyTenantGraph,
        edge: EdgeTriple,
        allowed: frozenset[str] | None,
    ) -> bool:
        if allowed is None:
            return True
        if not allowed:
            return False
        if not _node_belongs_to_allowed_docs(
            tenant_id, edge[0], allowed
        ) or not _node_belongs_to_allowed_docs(tenant_id, edge[2], allowed):
            return False
        owners = tg.edge_docs.get(edge)
        return bool(owners and any(d in allowed for d in owners))

    def link_edges_batch(self, tenant_id: str, edges: Sequence[EdgeBatchItem]) -> int:
        added = 0
        for source, relation, target, doc_id, _span_id in edges:
            if self.link_edge(tenant_id, source, relation, target, doc_id=doc_id):
                added += 1
        return added

    def remove_document(self, tenant_id: str, doc_id: str) -> int:
        tg = self._tenants.get(tenant_id)
        if tg is None:
            return 0
        edges = tg.doc_edges.pop(doc_id, None)
        if not edges:
            return 0
        removed = 0
        for edge in edges:
            owners = tg.edge_docs.get(edge)
            still_owned = False
            if owners is not None:
                owners.discard(doc_id)
                if owners:
                    still_owned = True
                else:
                    tg.edge_docs.pop(edge, None)
            if not still_owned and edge in tg.edge_set:
                tg.edge_set.remove(edge)
                src, rel, tgt = edge
                out_list = tg.adj.get(src)
                if out_list is not None:
                    out_list[:] = [(t, r) for (t, r) in out_list if not (t == tgt and r == rel)]
                    if not out_list:
                        tg.adj.pop(src, None)
                in_list = tg.rev_adj.get(tgt)
                if in_list is not None:
                    in_list[:] = [(s, r) for (s, r) in in_list if not (s == src and r == rel)]
                    if not in_list:
                        tg.rev_adj.pop(tgt, None)
                removed += 1
        return removed

    def get_node_meta(self, tenant_id: str, node_id: str) -> str | None:
        tg = self._tenants.get(tenant_id)
        if tg is None:
            return None
        return tg.node_meta.get(node_id)

    def neighbors(
        self,
        tenant_id: str,
        node_id: str,
        relation_filter: str | None = None,
        direction: str = "both",
        allowed_docs: Sequence[str] | None = None,
    ) -> list[EdgeTriple]:
        tg = self._tenants.get(tenant_id)
        if tg is None:
            return []
        allowed_set = frozenset(allowed_docs) if allowed_docs is not None else None
        if allowed_set is not None and (
            not allowed_set or not _node_belongs_to_allowed_docs(tenant_id, node_id, allowed_set)
        ):
            return []
        out: list[EdgeTriple] = []
        if direction in ("out", "both"):
            for tgt, rel in tg.adj.get(node_id, ()):
                if relation_filter is None or rel == relation_filter:
                    triple = (node_id, rel, tgt)
                    if self._is_edge_allowed(tenant_id, tg, triple, allowed_set):
                        out.append(triple)
        if direction in ("in", "both"):
            for src, rel in tg.rev_adj.get(node_id, ()):
                if relation_filter is None or rel == relation_filter:
                    triple = (src, rel, node_id)
                    if self._is_edge_allowed(tenant_id, tg, triple, allowed_set):
                        out.append(triple)
        return sorted(set(out))

    def bfs_shortest_path(
        self,
        tenant_id: str,
        start: str,
        end: str,
        max_depth: int = 6,
        relation_filter: Sequence[str] | None = None,
        undirected: bool = True,
        allowed_docs: Sequence[str] | None = None,
    ) -> list[EdgeTriple]:
        tg = self._tenants.get(tenant_id)
        if tg is None or start == end or max_depth == 0:
            return []
        allowed_set = frozenset(allowed_docs) if allowed_docs is not None else None
        if allowed_set is not None and (
            not allowed_set
            or not _node_belongs_to_allowed_docs(tenant_id, start, allowed_set)
            or not _node_belongs_to_allowed_docs(tenant_id, end, allowed_set)
        ):
            return []
        if start not in tg.node_meta or end not in tg.node_meta:
            return []
        rel_set = set(relation_filter) if relation_filter is not None else None
        visited: set[str] = {start}
        parent: dict[str, tuple[str, EdgeTriple]] = {}
        queue: deque[tuple[str, int]] = deque([(start, 0)])
        found = False

        while queue:
            cur, depth = queue.popleft()
            if depth >= max_depth:
                continue
            candidates: list[tuple[str, EdgeTriple]] = []
            for tgt, rel in tg.adj.get(cur, ()):
                if rel_set is None or rel in rel_set:
                    triple = (cur, rel, tgt)
                    if self._is_edge_allowed(tenant_id, tg, triple, allowed_set):
                        candidates.append((tgt, triple))
            if undirected:
                for src, rel in tg.rev_adj.get(cur, ()):
                    if rel_set is None or rel in rel_set:
                        triple = (src, rel, cur)
                        if self._is_edge_allowed(tenant_id, tg, triple, allowed_set):
                            candidates.append((src, triple))
            candidates.sort(key=lambda item: (item[0], item[1][1]))
            for next_node, edge_triple in candidates:
                if next_node in visited:
                    continue
                visited.add(next_node)
                parent[next_node] = (cur, edge_triple)
                if next_node == end:
                    found = True
                    break
                queue.append((next_node, depth + 1))
            if found:
                break

        if not found:
            return []
        path: list[EdgeTriple] = []
        cur_node = end
        while cur_node != start:
            prev_node, edge_triple = parent[cur_node]
            path.append(edge_triple)
            cur_node = prev_node
        path.reverse()
        return path

    def extract_subgraph(
        self,
        tenant_id: str,
        center: str,
        depth: int = 2,
        max_nodes: int = 256,
        relation_filter: Sequence[str] | None = None,
        undirected: bool = True,
        allowed_docs: Sequence[str] | None = None,
    ) -> tuple[list[str], list[EdgeTriple]]:
        tg = self._tenants.get(tenant_id)
        if tg is None or max_nodes == 0 or center not in tg.node_meta:
            return ([], [])
        allowed_set = frozenset(allowed_docs) if allowed_docs is not None else None
        if allowed_set is not None and (
            not allowed_set or not _node_belongs_to_allowed_docs(tenant_id, center, allowed_set)
        ):
            return ([], [])
        rel_set = set(relation_filter) if relation_filter is not None else None
        visited: set[str] = {center}
        seen_edges: set[EdgeTriple] = set()
        queue: deque[tuple[str, int]] = deque([(center, 0)])

        while queue:
            cur, cur_depth = queue.popleft()
            if cur_depth >= depth:
                continue
            step_items: list[tuple[str, EdgeTriple]] = []
            for tgt, rel in tg.adj.get(cur, ()):
                if rel_set is None or rel in rel_set:
                    triple = (cur, rel, tgt)
                    if self._is_edge_allowed(tenant_id, tg, triple, allowed_set):
                        step_items.append((tgt, triple))
            if undirected:
                for src, rel in tg.rev_adj.get(cur, ()):
                    if rel_set is None or rel in rel_set:
                        triple = (src, rel, cur)
                        if self._is_edge_allowed(tenant_id, tg, triple, allowed_set):
                            step_items.append((src, triple))
            step_items.sort(key=lambda item: (item[0], item[1]))
            for nbr, triple in step_items:
                if nbr not in visited:
                    if len(visited) >= max_nodes:
                        continue
                    visited.add(nbr)
                    queue.append((nbr, cur_depth + 1))
                seen_edges.add(triple)

        return (sorted(visited), sorted(seen_edges))

    def stats(self, tenant_id: str) -> tuple[int, int]:
        tg = self._tenants.get(tenant_id)
        if tg is None:
            return (0, 0)
        return (len(tg.node_meta), len(tg.edge_set))


class CrossSpanGraph:
    """Unified tenant-scoped cross-span relational graph (Rust native with Python parity)."""

    def __init__(self, *, use_native: bool = True) -> None:
        self._use_native = bool(use_native and _RustNativeCrossSpanGraph is not None)
        self._backend: Any = (
            _RustNativeCrossSpanGraph() if self._use_native else PythonCrossSpanGraph()
        )

    @property
    def is_native(self) -> bool:
        return self._use_native

    def put_node(self, tenant_id: str, node_id: str, meta_json: str = "") -> None:
        self._backend.put_node(tenant_id, node_id, meta_json)

    def link_edge(
        self,
        tenant_id: str,
        source: str,
        relation: str,
        target: str,
        doc_id: str = "",
    ) -> bool:
        return bool(self._backend.link_edge(tenant_id, source, relation, target, doc_id))

    def link_edges_batch(self, tenant_id: str, edges: Sequence[EdgeBatchItem]) -> int:
        return int(self._backend.link_edges_batch(tenant_id, list(edges)))

    def remove_document(self, tenant_id: str, doc_id: str) -> int:
        return int(self._backend.remove_document(tenant_id, doc_id))

    def get_node_meta(self, tenant_id: str, node_id: str) -> str | None:
        res = self._backend.get_node_meta(tenant_id, node_id)
        return str(res) if res is not None else None

    def neighbors(
        self,
        tenant_id: str,
        node_id: str,
        relation_filter: str | None = None,
        direction: str = "both",
        allowed_docs: Sequence[str] | None = None,
    ) -> list[EdgeTriple]:
        ad = list(allowed_docs) if allowed_docs is not None else None
        raw = self._backend.neighbors(tenant_id, node_id, relation_filter, direction, ad)
        return [(str(s), str(r), str(t)) for (s, r, t) in raw]

    def bfs_shortest_path(
        self,
        tenant_id: str,
        start: str,
        end: str,
        *,
        max_depth: int = 6,
        relation_filter: Sequence[str] | None = None,
        undirected: bool = True,
        allowed_docs: Sequence[str] | None = None,
    ) -> list[EdgeTriple]:
        rf = list(relation_filter) if relation_filter is not None else None
        ad = list(allowed_docs) if allowed_docs is not None else None
        raw = self._backend.bfs_shortest_path(tenant_id, start, end, max_depth, rf, undirected, ad)
        return [(str(s), str(r), str(t)) for (s, r, t) in raw]

    def extract_subgraph(
        self,
        tenant_id: str,
        center: str,
        *,
        depth: int = 2,
        max_nodes: int = 256,
        relation_filter: Sequence[str] | None = None,
        undirected: bool = True,
        allowed_docs: Sequence[str] | None = None,
    ) -> tuple[list[str], list[EdgeTriple]]:
        rf = list(relation_filter) if relation_filter is not None else None
        ad = list(allowed_docs) if allowed_docs is not None else None
        nodes, edges = self._backend.extract_subgraph(
            tenant_id, center, depth, max_nodes, rf, undirected, ad
        )
        return ([str(n) for n in nodes], [(str(s), str(r), str(t)) for (s, r, t) in edges])

    def stats(self, tenant_id: str) -> tuple[int, int]:
        n, e = self._backend.stats(tenant_id)
        return (int(n), int(e))


# ═══════════════════════════════════════════════════════════════════════════
# Hierarchical Models & Extraction Contracts (Phase P1-A / P1-C)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class CandidateClaim:
    """Candidate claim emitted by an optional neural or custom extractor prior to validation."""

    subject: str
    predicate: str
    object_value: str
    statement: str
    polarity: int = 1


@runtime_checkable
class CandidateClaimExtractor(Protocol):
    """Optional bounded chunk extractor interface (e.g. Phase P4 bounded neural mode)."""

    def extract_candidates(self, span: VerbatimSpan, text: str) -> Sequence[CandidateClaim]: ...


@dataclass(frozen=True)
class ExtractedClaim:
    """Provenance-backed structural assertion extracted from a verbatim span."""

    claim_id: str
    tenant_id: str
    doc_id: str
    span_id: str
    subject: str
    predicate: str
    object_value: str
    polarity: int
    canonical_key: tuple[str, str]
    statement: str
    source_method: str = "deterministic"

    def to_claim_node(self) -> ClaimNode:
        return ClaimNode(
            id=self.claim_id,
            statement=self.statement[:512],
            source_uri=f"span://{self.tenant_id}/{self.doc_id}/{self.span_id}",
            source_type=self.source_method,
            supporting_evidence_ids=[_span_ev_id(self.span_id)],
            domain="large_io_hierarchy",
            scope=Scope(tenant_id=self.tenant_id),
            provenance=Provenance(
                created_by=f"hierarchical_index:{self.source_method}",
                source_type="observed",
                reason=f"Extracted claim from {self.span_id}",
            ),
            properties={
                "doc_id": self.doc_id,
                "span_id": self.span_id,
                "subject": self.subject,
                "predicate": self.predicate,
                "object_value": self.object_value,
                "polarity": self.polarity,
                "canonical_key": list(self.canonical_key),
            },
        )


@dataclass(frozen=True)
class ContradictionLink:
    """Linked contradiction between two claims from distinct/distant spans."""

    claim_a_id: str
    claim_b_id: str
    span_a_id: str
    span_b_id: str
    canonical_key: tuple[str, str]
    reason: str


@dataclass(frozen=True)
class SpanExtractionResult:
    """Deterministic / hybrid extraction outcome for a single span."""

    defined_symbols: tuple[str, ...]
    referenced_symbols: tuple[str, ...]
    dependencies: tuple[tuple[str, str], ...]
    claims: tuple[ExtractedClaim, ...]


@dataclass(frozen=True)
class SectionSummary:
    """Level-1 HCIR aggregation across ~8–16 verbatim spans."""

    section_id: str
    tenant_id: str
    doc_id: str
    ordinal: int
    section_path: tuple[str, ...]
    parent_id: str
    span_ids: tuple[str, ...]
    byte_start: int
    byte_end: int
    token_estimate: int
    local_symbols: tuple[str, ...]
    defined_symbols: tuple[str, ...]
    referenced_symbols: tuple[str, ...]
    claim_ids: tuple[str, ...]
    dependencies: tuple[str, ...]

    def to_concept_node(self) -> ConceptNode:
        label = " > ".join(self.section_path) if self.section_path else f"Section {self.ordinal}"
        return ConceptNode(
            id=self.section_id,
            label=label[:160],
            definition=(
                f"Hierarchical section {self.ordinal} ({len(self.span_ids)} spans, "
                f"bytes {self.byte_start}..{self.byte_end}, ~{self.token_estimate} tokens)"
            ),
            domain="large_io_section",
            scope=Scope(tenant_id=self.tenant_id),
            provenance=Provenance(
                created_by="hierarchical_index",
                source_type="observed",
                reason=f"Level-1 aggregation over {len(self.span_ids)} spans",
            ),
            properties={
                "level": 1,
                "doc_id": self.doc_id,
                "parent_id": self.parent_id,
                "ordinal": self.ordinal,
                "section_path": list(self.section_path),
                "span_ids": list(self.span_ids),
                "byte_start": self.byte_start,
                "byte_end": self.byte_end,
                "token_estimate": self.token_estimate,
                "defined_symbols": list(self.defined_symbols[:32]),
                "referenced_symbols": list(self.referenced_symbols[:32]),
                "claim_count": len(self.claim_ids),
            },
        )


@dataclass(frozen=True)
class GlobalCorpusMap:
    """Level-2 persistent directory and symbol lookup index for a document."""

    map_id: str
    tenant_id: str
    doc_id: str
    total_spans: int
    total_sections: int
    total_tokens_est: int
    section_ids: tuple[str, ...]
    symbol_to_sections: dict[str, tuple[str, ...]]
    symbol_definitions: dict[str, tuple[str, ...]]
    symbol_references: dict[str, tuple[str, ...]]
    claim_count: int
    contradiction_pairs: tuple[ContradictionLink, ...]

    def to_concept_node(self) -> ConceptNode:
        return ConceptNode(
            id=self.map_id,
            label=f"CorpusMap:{self.doc_id}",
            definition=(
                f"Global corpus directory for {self.doc_id}: "
                f"{self.total_sections} sections, {self.total_spans} spans, "
                f"~{self.total_tokens_est} tokens, {len(self.symbol_to_sections)} indexed symbols"
            ),
            domain="large_io_map",
            scope=Scope(tenant_id=self.tenant_id),
            provenance=Provenance(
                created_by="hierarchical_index",
                source_type="observed",
                reason="Level-2 persistent corpus map",
            ),
            properties={
                "level": 2,
                "doc_id": self.doc_id,
                "total_spans": self.total_spans,
                "total_sections": self.total_sections,
                "total_tokens_est": self.total_tokens_est,
                "section_ids": list(self.section_ids[:256]),
                "indexed_symbol_count": len(self.symbol_to_sections),
                "claim_count": self.claim_count,
                "contradiction_count": len(self.contradiction_pairs),
            },
        )


def _deterministic_claim_id(
    tenant_id: str, doc_id: str, span_id: str, key: tuple[str, str], polarity: int
) -> str:
    payload = f"{tenant_id}|{doc_id}|{span_id}|{key[0]}|{key[1]}|{polarity}".encode()
    digest = hashlib.sha256(payload).hexdigest()[:14]
    return f"clm::{span_id}::{digest}"


def extract_span_structure(
    text: str,
    *,
    tenant_id: str,
    doc_id: str,
    span_id: str,
    default_symbols: Sequence[str] = (),
    use_discourse_propositions: bool = True,
) -> SpanExtractionResult:
    """Deterministically extract symbol definitions, references, dependencies, and claims."""
    defined: list[str] = []
    defined_set: set[str] = set()
    referenced: list[str] = []
    referenced_set: set[str] = set()
    deps: list[tuple[str, str]] = []
    deps_set: set[tuple[str, str]] = set()
    claims: list[ExtractedClaim] = []
    claim_ids_seen: set[str] = set()

    def _add_def(sym: str) -> None:
        s = sym.strip()
        if s and len(s) >= 2 and s not in defined_set:
            defined_set.add(s)
            defined.append(s)

    def _add_ref(sym: str) -> None:
        s = sym.strip()
        if s and len(s) >= 2 and s not in _CALL_STOPWORDS and s not in referenced_set:
            referenced_set.add(s)
            referenced.append(s)

    def _add_claim(
        subj: str,
        pred: str,
        obj_val: str,
        polarity: int,
        statement: str,
        method: str = "deterministic",
        canon_override: tuple[str, str] | None = None,
    ) -> None:
        canon = (
            canon_override if canon_override is not None else (_norm_token(subj), _norm_token(pred))
        )
        cid = _deterministic_claim_id(tenant_id, doc_id, span_id, canon, polarity)
        if cid in claim_ids_seen:
            return
        claim_ids_seen.add(cid)
        claims.append(
            ExtractedClaim(
                claim_id=cid,
                tenant_id=tenant_id,
                doc_id=doc_id,
                span_id=span_id,
                subject=_norm_token(subj),
                predicate=_norm_token(pred),
                object_value=_norm_token(obj_val),
                polarity=polarity,
                canonical_key=canon,
                statement=statement.strip(),
                source_method=method,
            )
        )

    for line in text.splitlines():
        pm = _PY_DEF_RE.match(line)
        if pm:
            _add_def(pm.group(1))
            if pm.group(2) and line.lstrip().startswith("class "):
                for base in pm.group(2).split(","):
                    b = base.strip().split("[")[0].strip()
                    if b and b != "object":
                        _add_ref(b)
                        pair = (pm.group(1), b)
                        if pair not in deps_set:
                            deps_set.add(pair)
                            deps.append(pair)
            continue

        rm = _RUST_DEF_RE.match(line)
        if rm:
            _add_def(rm.group(1))
            continue

        jm = _JS_DEF_RE.match(line)
        if jm:
            _add_def(jm.group(1))
            continue

        gm = _GLOSSARY_DEF_RE.match(line)
        if gm:
            _add_def(gm.group(1))

        im = _PY_IMPORT_RE.match(line)
        if im:
            if im.group(1):
                _add_ref(im.group(1).split(".")[0])
                for item in im.group(2).split(","):
                    sym = item.strip().split(" as ")[0].strip()
                    if sym and sym != "*":
                        _add_ref(sym)
            elif im.group(3):
                for mod in im.group(3).split(","):
                    sym = mod.strip().split(" as ")[0].strip().split(".")[0]
                    if sym:
                        _add_ref(sym)

        rum = _RUST_USE_RE.match(line)
        if rum:
            parts = rum.group(1).split("::")
            for p in parts:
                if p and p not in ("crate", "self", "super"):
                    _add_ref(p)

        for cm in _CALL_RE.finditer(line):
            callee = cm.group(1)
            if callee not in defined_set:
                _add_ref(callee)

    # Carry forward notable identifiers from Span metadata when not locally defined.
    for sym in default_symbols:
        if sym not in defined_set:
            _add_ref(sym)

    # Prose / rule / dependency extraction via DiscourseSegmenter + proposition extractor
    has_prose_markers = any(
        ch in text for ch in (". ", "; ", " is ", " are ", " must ", " depends ", " requires ")
    )
    if has_prose_markers:
        clauses = DiscourseSegmenter.segment(text)
        for clause in clauses:
            dm = _DEPENDS_CLAUSE_RE.search(clause)
            if dm:
                src_e, tgt_e = dm.group(1), dm.group(2)
                _add_ref(src_e)
                _add_ref(tgt_e)
                pair = (src_e, tgt_e)
                if pair not in deps_set:
                    deps_set.add(pair)
                    deps.append(pair)

            sm = _IS_STATE_CLAIM_RE.match(clause.strip())
            if sm:
                subj, verb, neg_kw, rhs = sm.group(1), sm.group(2), bool(sm.group(3)), sm.group(4)
                pred_key, canon_rhs, pol = _canonical_predicate_and_polarity(
                    subj, verb, neg_kw, rhs
                )
                canon = (_norm_token(subj), f"{pred_key}:{canon_rhs.split('::', 1)[-1]}")
                _add_claim(
                    subj=subj,
                    pred=pred_key,
                    obj_val=rhs,
                    polarity=pol,
                    statement=clause,
                    canon_override=canon,
                )

        if use_discourse_propositions and len(text) <= 8192:
            # Guard very noisy code-only lines by passing segmented short prose lines cleanly
            prose_lines = [
                c for c in clauses if 8 <= len(c) <= 220 and "def " not in c and "{" not in c
            ]
            if prose_lines:
                props = extract_propositions_from_text(
                    "\n".join(prose_lines[:24]), source_file=span_id
                )
                for p in props:
                    pol = 1 if p.polarity else -1
                    rel_clean = p.relation[4:] if p.relation.startswith("not_") else p.relation
                    canon = (p.subject, f"prop:{rel_clean}:{p.obj}")
                    _add_claim(
                        subj=p.subject,
                        pred=rel_clean,
                        obj_val=p.obj,
                        polarity=pol,
                        statement=p.sentence,
                        canon_override=canon,
                    )

    return SpanExtractionResult(
        defined_symbols=tuple(defined),
        referenced_symbols=tuple(referenced),
        dependencies=tuple(deps),
        claims=tuple(claims),
    )


def _validate_candidate_claim(cand: CandidateClaim) -> bool:
    return (
        bool(cand.subject.strip())
        and bool(cand.predicate.strip())
        and bool(cand.object_value.strip())
        and bool(cand.statement.strip())
        and cand.polarity in (-1, 1)
    )


# ═══════════════════════════════════════════════════════════════════════════
# HierarchicalCorpusIndex (P1 Orchestrator)
# ═══════════════════════════════════════════════════════════════════════════


class HierarchicalCorpusIndex:
    """Builds and queries the 3-level HCIR hierarchy + cross-span relational graph."""

    def __init__(self, *, use_native_graph: bool = True) -> None:
        self._graph = CrossSpanGraph(use_native=use_native_graph)
        self._maps: dict[tuple[str, str], GlobalCorpusMap] = {}
        self._sections: dict[tuple[str, str], SectionSummary] = {}
        self._claims: dict[tuple[str, str], ExtractedClaim] = {}
        self._doc_sections: dict[tuple[str, str], list[str]] = {}
        self._doc_claims: dict[tuple[str, str], list[str]] = {}

    @property
    def cross_span_graph(self) -> CrossSpanGraph:
        return self._graph

    def get_global_map(self, tenant_id: str, doc_id: str) -> GlobalCorpusMap | None:
        return self._maps.get((tenant_id, doc_id))

    def get_section(self, tenant_id: str, section_id: str) -> SectionSummary | None:
        return self._sections.get((tenant_id, section_id))

    def get_claim(self, tenant_id: str, claim_id: str) -> ExtractedClaim | None:
        return self._claims.get((tenant_id, claim_id))

    def remove_document(self, tenant_id: str, doc_id: str) -> None:
        self._maps.pop((tenant_id, doc_id), None)
        for sec_id in self._doc_sections.pop((tenant_id, doc_id), ()):
            self._sections.pop((tenant_id, sec_id), None)
        for cid in self._doc_claims.pop((tenant_id, doc_id), ()):
            self._claims.pop((tenant_id, cid), None)
        self._graph.remove_document(tenant_id, doc_id)

    def build_from_span_store(
        self,
        span_store: ISpanStore,
        *,
        tenant_id: str,
        doc_id: str,
        workspace: Any | None = None,
        tiered_workspace: Any | None = None,
        target_tier: WorkspaceTier = WorkspaceTier.PERSISTENT,
        max_spans_per_section: int = 12,
        min_spans_per_section: int = 4,
        candidate_extractor: CandidateClaimExtractor | None = None,
        use_discourse_propositions: bool = True,
        verify_hashes: bool = False,
        commit_batch_size: int = 128,
    ) -> GlobalCorpusMap:
        """Stream spans from *span_store* into Level 1/2 HCIR nodes and CrossSpanGraph."""
        spans = span_store.list_document_spans(tenant_id, doc_id)
        self.remove_document(tenant_id, doc_id)
        map_id = _map_node_id(tenant_id, doc_id)
        target_ws = workspace
        if target_ws is None and tiered_workspace is not None:
            target_ws = tiered_workspace.get_tier(target_tier)

        max_sps = max(1, int(max_spans_per_section))
        min_sps = max(1, min(int(min_spans_per_section), max_sps))

        # Accumulators bounded per document metadata (zero verbatim text buffering!)
        sym_to_secs: dict[str, list[str]] = {}
        sym_defs: dict[str, list[str]] = {}
        sym_refs: dict[str, list[str]] = {}
        claim_by_canon: dict[tuple[str, str], list[ExtractedClaim]] = {}
        contradictions: list[ContradictionLink] = []
        contradiction_seen: set[tuple[str, str]] = set()
        committed_node_ids: set[str] = set()
        pending_nodes: list[TransactionOperation] = []
        pending_edges: list[TransactionOperation] = []
        pending_graph_edges: list[EdgeBatchItem] = []
        committed_tx_ids: list[str] = []

        def _rollback_committed_batches() -> None:
            if target_ws is None:
                committed_tx_ids.clear()
                return
            tm = getattr(target_ws, "transaction_manager", None)
            if tm is None:
                committed_tx_ids.clear()
                return
            failed_txs: list[str] = []
            for tx_id in reversed(committed_tx_ids):
                try:
                    rb_res = tm.rollback(tx_id, reason="hierarchical_index_rollback")
                    if rb_res is None or getattr(rb_res, "is_committed", False) is not True:
                        failed_txs.append(tx_id)
                        logger.error(
                            "HierarchicalCorpusIndex rollback of tx %s did not commit (status=%s)",
                            tx_id,
                            getattr(rb_res, "status", "none"),
                        )
                except Exception as rb_exc:
                    failed_txs.append(tx_id)
                    logger.warning(
                        "HierarchicalCorpusIndex rollback of tx %s failed: %s", tx_id, rb_exc
                    )
            if failed_txs:
                mark_q = getattr(tm, "mark_quarantined", None)
                if callable(mark_q):
                    mark_q(f"HierarchicalCorpusIndex incomplete rollback for tx(s): {failed_txs}")
            committed_tx_ids.clear()

        def _flush_tx() -> None:
            if target_ws is None:
                if pending_graph_edges:
                    self._graph.link_edges_batch(tenant_id, pending_graph_edges)
                    pending_graph_edges.clear()
                pending_nodes.clear()
                pending_edges.clear()
                return
            if pending_nodes:
                try:
                    res_nodes = target_ws.commit_operations(
                        list(pending_nodes),
                        author="hierarchical_index",
                        tenant_id=tenant_id,
                    )
                    if getattr(res_nodes, "is_committed", False) is not True:
                        raise RuntimeError(
                            f"HierarchicalCorpusIndex node commit rejected: {getattr(res_nodes, 'status', 'rejected')}"
                        )
                    tx_id = str(getattr(res_nodes, "id", "") or "")
                    if tx_id:
                        committed_tx_ids.append(tx_id)
                except BaseException:
                    for op in pending_nodes:
                        if op.node_id:
                            committed_node_ids.discard(op.node_id)
                    _rollback_committed_batches()
                    self.remove_document(tenant_id, doc_id)
                    raise
                pending_nodes.clear()
            if pending_edges:
                try:
                    res_edges = target_ws.commit_operations(
                        list(pending_edges),
                        author="hierarchical_index",
                        tenant_id=tenant_id,
                    )
                    if getattr(res_edges, "is_committed", False) is not True:
                        raise RuntimeError(
                            f"HierarchicalCorpusIndex edge commit rejected: {getattr(res_edges, 'status', 'rejected')}"
                        )
                    tx_id = str(getattr(res_edges, "id", "") or "")
                    if tx_id:
                        committed_tx_ids.append(tx_id)
                except BaseException:
                    _rollback_committed_batches()
                    self.remove_document(tenant_id, doc_id)
                    raise
                pending_edges.clear()
            if pending_graph_edges:
                self._graph.link_edges_batch(tenant_id, pending_graph_edges)
                pending_graph_edges.clear()

        def _queue_node(node: Any) -> None:
            if node.id in committed_node_ids:
                return
            committed_node_ids.add(node.id)
            if target_ws is not None and target_ws.get_node(node.id) is not None:
                return
            pending_nodes.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=node.id, node_data=node.model_dump()
                )
            )

        def _queue_edge(edge: HCIREdge, doc: str, span_ref: str = "") -> None:
            if target_ws is not None:
                pending_edges.append(
                    TransactionOperation(op=TransactionOp.UPSERT_EDGE, edge_data=edge.model_dump())
                )
            for s in edge.sources:
                for t in edge.targets:
                    pending_graph_edges.append((s, edge.edge_type.value, t, doc, span_ref))

        def _ensure_symbol_node(sym: str) -> str:
            sid = _symbol_node_id(tenant_id, doc_id, sym)
            if sid not in committed_node_ids:
                sym_node = ConceptNode(
                    id=sid,
                    label=sym,
                    definition=f"Symbolic entity/identifier {sym!r} in {doc_id}",
                    domain="large_io_symbol",
                    scope=Scope(tenant_id=tenant_id),
                    provenance=Provenance(
                        created_by="hierarchical_index",
                        source_type="observed",
                        reason="Symbol node for cross-span linking",
                    ),
                    properties={"symbol": sym, "doc_id": doc_id},
                )
                _queue_node(sym_node)
                self._graph.put_node(
                    tenant_id, sid, json.dumps({"kind": "symbol", "symbol": sym, "doc_id": doc_id})
                )
            return sid

        def _flush_section(
            sec_ord: int, group: list[tuple[VerbatimSpan, SpanExtractionResult]]
        ) -> SectionSummary:
            sec_id = _section_node_id(tenant_id, doc_id, sec_ord)
            sec_path = group[0][0].section_path or (f"Section {sec_ord}",)
            span_ids_list: list[str] = []
            local_syms: list[str] = []
            local_sym_seen: set[str] = set()
            def_syms: list[str] = []
            def_seen: set[str] = set()
            ref_syms: list[str] = []
            ref_seen: set[str] = set()
            sec_claims: list[str] = []
            sec_deps: list[str] = []
            sec_dep_seen: set[str] = set()
            tok_total = 0

            for sp, ext in group:
                span_ids_list.append(sp.span_id)
                tok_total += sp.token_estimate
                for d in ext.defined_symbols:
                    if d not in def_seen:
                        def_seen.add(d)
                        def_syms.append(d)
                    if d not in local_sym_seen:
                        local_sym_seen.add(d)
                        local_syms.append(d)
                for r in ext.referenced_symbols:
                    if r not in ref_seen:
                        ref_seen.add(r)
                        ref_syms.append(r)
                    if r not in local_sym_seen:
                        local_sym_seen.add(r)
                        local_syms.append(r)
                for c in ext.claims:
                    sec_claims.append(c.claim_id)
                for _, dep_t in ext.dependencies:
                    if dep_t not in sec_dep_seen:
                        sec_dep_seen.add(dep_t)
                        sec_deps.append(dep_t)

            summary = SectionSummary(
                section_id=sec_id,
                tenant_id=tenant_id,
                doc_id=doc_id,
                ordinal=sec_ord,
                section_path=sec_path,
                parent_id=map_id,
                span_ids=tuple(span_ids_list),
                byte_start=group[0][0].byte_start,
                byte_end=group[-1][0].byte_end,
                token_estimate=tok_total,
                local_symbols=tuple(local_syms),
                defined_symbols=tuple(def_syms),
                referenced_symbols=tuple(ref_syms),
                claim_ids=tuple(sec_claims),
                dependencies=tuple(sec_deps),
            )
            self._sections[(tenant_id, sec_id)] = summary
            self._doc_sections.setdefault((tenant_id, doc_id), []).append(sec_id)

            sec_node = summary.to_concept_node()
            _queue_node(sec_node)
            self._graph.put_node(
                tenant_id,
                sec_id,
                json.dumps(
                    {
                        "kind": "section",
                        "ordinal": sec_ord,
                        "doc_id": doc_id,
                        "section_path": list(sec_path),
                    }
                ),
            )

            for sym in local_syms:
                sec_list = sym_to_secs.setdefault(sym, [])
                if not sec_list or sec_list[-1] != sec_id:
                    sec_list.append(sec_id)

            for sp, _ in group:
                ev_id = _span_ev_id(sp.span_id)
                _queue_edge(
                    HCIREdge(
                        id=f"e::contains::{sec_id}::{sp.span_id}",
                        edge_type=HCIREdgeType.CONTAINS,
                        sources=[sec_id],
                        targets=[ev_id],
                        provenance=Provenance(
                            created_by="hierarchical_index",
                            source_type="observed",
                            reason="Level-1 section contains Level-0 span",
                        ),
                    ),
                    doc_id,
                    sp.span_id,
                )
            _queue_edge(
                HCIREdge(
                    id=f"e::partof::{sec_id}::{map_id}",
                    edge_type=HCIREdgeType.PART_OF,
                    sources=[sec_id],
                    targets=[map_id],
                    provenance=Provenance(
                        created_by="hierarchical_index",
                        source_type="observed",
                        reason="Level-1 section part of Level-2 map",
                    ),
                ),
                doc_id,
            )
            return summary

        # Seed map node placeholder upfront so PART_OF edge targets always exist before flush
        placeholder_map = GlobalCorpusMap(
            map_id=map_id,
            tenant_id=tenant_id,
            doc_id=doc_id,
            total_spans=len(spans),
            total_sections=0,
            total_tokens_est=0,
            section_ids=(),
            symbol_to_sections={},
            symbol_definitions={},
            symbol_references={},
            claim_count=0,
            contradiction_pairs=(),
        )
        _queue_node(placeholder_map.to_concept_node())
        self._graph.put_node(
            tenant_id, map_id, json.dumps({"kind": "corpus_map", "doc_id": doc_id})
        )

        current_group: list[tuple[VerbatimSpan, SpanExtractionResult]] = []
        section_ids: list[str] = []
        total_tokens = 0
        total_claims = 0

        for sp in spans:
            if verify_hashes:
                _ = span_store.read_span_bytes(tenant_id, sp.span_id, include_overlap=False)
            span_text = (
                span_store.read_span_text(tenant_id, sp.span_id, include_overlap=False) or ""
            )
            total_tokens += sp.token_estimate

            ev_node = sp.to_evidence_node()
            _queue_node(ev_node)
            self._graph.put_node(
                tenant_id,
                ev_node.id,
                json.dumps(
                    {
                        "kind": "evidence_span",
                        "span_id": sp.span_id,
                        "ordinal": sp.ordinal,
                        "doc_id": doc_id,
                    }
                ),
            )

            ext = extract_span_structure(
                span_text,
                tenant_id=tenant_id,
                doc_id=doc_id,
                span_id=sp.span_id,
                default_symbols=sp.symbols,
                use_discourse_propositions=use_discourse_propositions,
            )

            # Optional neural/custom candidate extractor (validated structurally)
            extra_claims: list[ExtractedClaim] = list(ext.claims)
            if candidate_extractor is not None:
                for cand in candidate_extractor.extract_candidates(sp, span_text):
                    if not _validate_candidate_claim(cand):
                        continue
                    pred_key, canon_rhs, pol = _canonical_predicate_and_polarity(
                        cand.subject, cand.predicate, cand.polarity < 0, cand.object_value
                    )
                    canon = (
                        _norm_token(cand.subject),
                        f"{pred_key}:{canon_rhs.split('::', 1)[-1]}",
                    )
                    cid = _deterministic_claim_id(tenant_id, doc_id, sp.span_id, canon, pol)
                    if all(c.claim_id != cid for c in extra_claims):
                        extra_claims.append(
                            ExtractedClaim(
                                claim_id=cid,
                                tenant_id=tenant_id,
                                doc_id=doc_id,
                                span_id=sp.span_id,
                                subject=_norm_token(cand.subject),
                                predicate=_norm_token(cand.predicate),
                                object_value=_norm_token(cand.object_value),
                                polarity=pol,
                                canonical_key=canon,
                                statement=cand.statement,
                                source_method="neural_candidate",
                            )
                        )
            if len(extra_claims) != len(ext.claims):
                ext = SpanExtractionResult(
                    defined_symbols=ext.defined_symbols,
                    referenced_symbols=ext.referenced_symbols,
                    dependencies=ext.dependencies,
                    claims=tuple(extra_claims),
                )

            # Wire DEFINES, REFERENCES, DEPENDS_ON edges for this span
            for sym in ext.defined_symbols:
                sym_id = _ensure_symbol_node(sym)
                sym_defs.setdefault(sym, []).append(sp.span_id)
                _queue_edge(
                    HCIREdge(
                        id=f"e::def::{sp.span_id}::{sym}",
                        edge_type=HCIREdgeType.DEFINES,
                        sources=[ev_node.id],
                        targets=[sym_id],
                        provenance=Provenance(
                            created_by="hierarchical_index",
                            source_type="observed",
                            reason=f"Span {sp.span_id} defines {sym}",
                        ),
                    ),
                    doc_id,
                    sp.span_id,
                )

            for sym in ext.referenced_symbols:
                sym_id = _ensure_symbol_node(sym)
                sym_refs.setdefault(sym, []).append(sp.span_id)
                _queue_edge(
                    HCIREdge(
                        id=f"e::ref::{sp.span_id}::{sym}",
                        edge_type=HCIREdgeType.REFERENCES,
                        sources=[ev_node.id],
                        targets=[sym_id],
                        provenance=Provenance(
                            created_by="hierarchical_index",
                            source_type="observed",
                            reason=f"Span {sp.span_id} references {sym}",
                        ),
                    ),
                    doc_id,
                    sp.span_id,
                )

            for src_sym, tgt_sym in ext.dependencies:
                src_id = _ensure_symbol_node(src_sym)
                tgt_id = _ensure_symbol_node(tgt_sym)
                _queue_edge(
                    HCIREdge(
                        id=f"e::dep::{src_sym}::{tgt_sym}::{sp.span_id}",
                        edge_type=HCIREdgeType.DEPENDS_ON,
                        sources=[src_id],
                        targets=[tgt_id],
                        provenance=Provenance(
                            created_by="hierarchical_index",
                            source_type="observed",
                            reason=f"Dependency extracted in {sp.span_id}",
                        ),
                    ),
                    doc_id,
                    sp.span_id,
                )

            # Commit claims + DERIVED_FROM + detect cross-span CONTRADICTS
            for claim in ext.claims:
                total_claims += 1
                self._claims[(tenant_id, claim.claim_id)] = claim
                self._doc_claims.setdefault((tenant_id, doc_id), []).append(claim.claim_id)
                cnode = claim.to_claim_node()
                _queue_node(cnode)
                self._graph.put_node(
                    tenant_id,
                    claim.claim_id,
                    json.dumps(
                        {
                            "kind": "claim",
                            "span_id": sp.span_id,
                            "polarity": claim.polarity,
                            "doc_id": doc_id,
                        }
                    ),
                )
                _queue_edge(
                    HCIREdge(
                        id=f"e::drv::{claim.claim_id}::{ev_node.id}",
                        edge_type=HCIREdgeType.DERIVED_FROM,
                        sources=[claim.claim_id],
                        targets=[ev_node.id],
                        provenance=Provenance(
                            created_by="hierarchical_index",
                            source_type="observed",
                            reason="Claim grounded to verbatim evidence span",
                        ),
                    ),
                    doc_id,
                    sp.span_id,
                )

                prior_list = claim_by_canon.setdefault(claim.canonical_key, [])
                for prior in prior_list:
                    if prior.polarity != claim.polarity:
                        pair_key = (
                            min(prior.claim_id, claim.claim_id),
                            max(prior.claim_id, claim.claim_id),
                        )
                        if pair_key not in contradiction_seen:
                            contradiction_seen.add(pair_key)
                            contradictions.append(
                                ContradictionLink(
                                    claim_a_id=prior.claim_id,
                                    claim_b_id=claim.claim_id,
                                    span_a_id=prior.span_id,
                                    span_b_id=claim.span_id,
                                    canonical_key=claim.canonical_key,
                                    reason=(
                                        f"Polarity conflict on {claim.canonical_key[0]}/{claim.canonical_key[1]} "
                                        f"between {prior.span_id} and {claim.span_id}"
                                    ),
                                )
                            )
                            _queue_edge(
                                HCIREdge(
                                    id=f"e::contra::{pair_key[0]}::{pair_key[1]}",
                                    edge_type=HCIREdgeType.CONTRADICTS,
                                    sources=[prior.claim_id],
                                    targets=[claim.claim_id],
                                    provenance=Provenance(
                                        created_by="hierarchical_index",
                                        source_type="inferred",
                                        reason="Cross-span claim polarity contradiction",
                                    ),
                                ),
                                doc_id,
                                sp.span_id,
                            )
                prior_list.append(claim)

            # Group spans into ~8-16 span Level-1 sections cleanly
            if current_group:
                prev_top = current_group[-1][0].section_path[:1]
                cur_top = sp.section_path[:1]
                heading_changed = bool(cur_top and prev_top and cur_top != prev_top)
                if len(current_group) >= max_sps or (
                    heading_changed and len(current_group) >= min_sps
                ):
                    sec = _flush_section(len(section_ids), current_group)
                    section_ids.append(sec.section_id)
                    current_group.clear()

            current_group.append((sp, ext))
            if len(pending_nodes) + len(pending_edges) >= commit_batch_size:
                _flush_tx()

        if current_group:
            sec = _flush_section(len(section_ids), current_group)
            section_ids.append(sec.section_id)
            current_group.clear()

        corpus_map = GlobalCorpusMap(
            map_id=map_id,
            tenant_id=tenant_id,
            doc_id=doc_id,
            total_spans=len(spans),
            total_sections=len(section_ids),
            total_tokens_est=total_tokens,
            section_ids=tuple(section_ids),
            symbol_to_sections={k: tuple(v) for k, v in sym_to_secs.items()},
            symbol_definitions={k: tuple(dict.fromkeys(v)) for k, v in sym_defs.items()},
            symbol_references={k: tuple(dict.fromkeys(v)) for k, v in sym_refs.items()},
            claim_count=total_claims,
            contradiction_pairs=tuple(contradictions),
        )
        # Update Level-2 map ConceptNode with final summary counts
        committed_node_ids.discard(map_id)
        pending_nodes.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=map_id,
                node_data=corpus_map.to_concept_node().model_dump(),
            )
        )
        _flush_tx()
        self._maps[(tenant_id, doc_id)] = corpus_map
        return corpus_map

    # ── Structural & Graph Navigation Helpers ──────────────────────────────────

    def locate_sections(
        self,
        tenant_id: str,
        doc_id: str,
        *,
        query_symbols: Sequence[str] = (),
        query_terms: Sequence[str] = (),
        top_k: int = 8,
    ) -> list[SectionSummary]:
        """Locate relevant Level-1 sections from the Level-2 GlobalCorpusMap without raw scans."""
        cmap = self._maps.get((tenant_id, doc_id))
        if cmap is None:
            return []

        scores: dict[str, float] = {}
        for raw_sym in query_symbols:
            s = raw_sym.strip()
            if not s:
                continue
            for sec_id in cmap.symbol_to_sections.get(s, ()):
                scores[sec_id] = scores.get(sec_id, 0.0) + 3.0
            s_lower = s.lower()
            for idx_sym, secs in cmap.symbol_to_sections.items():
                if idx_sym != s and s_lower in idx_sym.lower():
                    for sec_id in secs:
                        scores[sec_id] = scores.get(sec_id, 0.0) + 1.5

        terms_lower = [t.strip().lower() for t in query_terms if t.strip()]
        if terms_lower:
            for sec_id in cmap.section_ids:
                sec = self._sections.get((tenant_id, sec_id))
                if sec is None:
                    continue
                hay = " ".join((*sec.section_path, *sec.local_symbols)).lower()
                for term in terms_lower:
                    if term in hay:
                        scores[sec_id] = scores.get(sec_id, 0.0) + 1.0

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, top_k)]
        return [
            self._sections[(tenant_id, sid)]
            for sid, _ in ranked
            if (tenant_id, sid) in self._sections
        ]

    def find_symbol_definitions(self, tenant_id: str, doc_id: str, symbol: str) -> list[str]:
        """Return span_ids defining *symbol* via graph ``DEFINES`` neighbors."""
        sym_node = _symbol_node_id(tenant_id, doc_id, symbol)
        edges = self._graph.neighbors(
            tenant_id,
            sym_node,
            relation_filter=HCIREdgeType.DEFINES.value,
            direction="in",
        )
        return [src.removeprefix("ev_") for (src, _rel, _tgt) in edges]

    def find_symbol_references(self, tenant_id: str, doc_id: str, symbol: str) -> list[str]:
        """Return span_ids referencing *symbol* via graph ``REFERENCES`` neighbors."""
        sym_node = _symbol_node_id(tenant_id, doc_id, symbol)
        edges = self._graph.neighbors(
            tenant_id,
            sym_node,
            relation_filter=HCIREdgeType.REFERENCES.value,
            direction="in",
        )
        return [src.removeprefix("ev_") for (src, _rel, _tgt) in edges]

    def trace_span_connection(
        self,
        tenant_id: str,
        start_span_id: str,
        end_span_id: str,
        *,
        max_depth: int = 6,
    ) -> list[EdgeTriple]:
        """Trace shortest cross-span structural path (e.g. def span <-> symbol <-> usage span)."""
        return self._graph.bfs_shortest_path(
            tenant_id,
            _span_ev_id(start_span_id),
            _span_ev_id(end_span_id),
            max_depth=max_depth,
            undirected=True,
        )

    def find_contradictions(self, tenant_id: str, doc_id: str) -> tuple[ContradictionLink, ...]:
        cmap = self._maps.get((tenant_id, doc_id))
        return cmap.contradiction_pairs if cmap is not None else ()

    def build_collection_from_span_store(
        self,
        span_store: ISpanStore,
        *,
        tenant_id: str,
        project_id: str = "default",
        collection_id: str = "default",
        authorized_project_ids: Sequence[str] | None = None,
        workspace: Any | None = None,
        max_spans_per_section: int = 12,
        min_spans_per_section: int = 4,
        candidate_extractor: CandidateClaimExtractor | None = None,
        use_discourse_propositions: bool = True,
    ) -> dict[str, GlobalCorpusMap]:
        """Build per-document maps and cross-document lineage/reference edges for a collection."""
        manifests = span_store.list_documents(
            tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            authorized_project_ids=authorized_project_ids,
            include_superseded=True,
        )
        maps: dict[str, GlobalCorpusMap] = {}
        if not manifests:
            return maps

        target_ws = workspace
        col_doc_ids = [m.doc_id for m in manifests]
        doc_patterns = {
            did: re.compile(rf"(?<![A-Za-z0-9_\-]){re.escape(did)}(?![A-Za-z0-9_\-])")
            for did in col_doc_ids
        }

        for m in manifests:
            cmap = self.build_from_span_store(
                span_store,
                tenant_id=tenant_id,
                doc_id=m.doc_id,
                workspace=target_ws,
                max_spans_per_section=max_spans_per_section,
                min_spans_per_section=min_spans_per_section,
                candidate_extractor=candidate_extractor,
                use_discourse_propositions=use_discourse_propositions,
            )
            maps[m.doc_id] = cmap
            doc_nid = _doc_node_id(tenant_id, m.doc_id)
            self._graph.put_node(
                tenant_id,
                doc_nid,
                json.dumps(
                    {
                        "kind": "document",
                        "doc_id": m.doc_id,
                        "project_id": m.project_id,
                        "collection_id": m.collection_id,
                        "revision_id": m.revision_id,
                        "approval_status": m.approval_status.value,
                    }
                ),
            )

        batch_edges: list[EdgeBatchItem] = []
        tx_ops: list[TransactionOperation] = []

        for m in manifests:
            doc_nid = _doc_node_id(tenant_id, m.doc_id)
            # Document-level revision lineage edges
            if m.supersedes_doc_id:
                tgt_nid = _doc_node_id(tenant_id, m.supersedes_doc_id)
                self._graph.put_node(
                    tenant_id,
                    tgt_nid,
                    json.dumps({"kind": "document", "doc_id": m.supersedes_doc_id}),
                )
                batch_edges.append((doc_nid, HCIREdgeType.SUPERSEDES.value, tgt_nid, m.doc_id, ""))
                if target_ws is not None:
                    tx_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE,
                            edge_data=HCIREdge(
                                id=f"e::sup::{tenant_id}::{m.doc_id}::{m.supersedes_doc_id}",
                                edge_type=HCIREdgeType.SUPERSEDES,
                                sources=[doc_nid],
                                targets=[tgt_nid],
                                provenance=Provenance(
                                    created_by="hierarchical_index",
                                    source_type="observed",
                                    reason=f"{m.doc_id} supersedes {m.supersedes_doc_id}",
                                ),
                            ).model_dump(),
                        )
                    )
            if m.amends_doc_id:
                tgt_nid = _doc_node_id(tenant_id, m.amends_doc_id)
                self._graph.put_node(
                    tenant_id, tgt_nid, json.dumps({"kind": "document", "doc_id": m.amends_doc_id})
                )
                batch_edges.append((doc_nid, HCIREdgeType.AMENDS.value, tgt_nid, m.doc_id, ""))
                if target_ws is not None:
                    tx_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE,
                            edge_data=HCIREdge(
                                id=f"e::amd::{tenant_id}::{m.doc_id}::{m.amends_doc_id}",
                                edge_type=HCIREdgeType.AMENDS,
                                sources=[doc_nid],
                                targets=[tgt_nid],
                                provenance=Provenance(
                                    created_by="hierarchical_index",
                                    source_type="observed",
                                    reason=f"{m.doc_id} amends {m.amends_doc_id}",
                                ),
                            ).model_dump(),
                        )
                    )

            spans = span_store.list_document_spans(tenant_id, m.doc_id)
            span_texts = span_store.read_spans_text_batch(
                tenant_id, [s.span_id for s in spans], include_overlap=False
            )
            for sp in spans:
                ev_nid = _span_ev_id(sp.span_id)
                batch_edges.append(
                    (ev_nid, HCIREdgeType.PART_OF.value, doc_nid, m.doc_id, sp.span_id)
                )
                for sym in sp.symbols:
                    csym_nid = _collection_symbol_node_id(
                        tenant_id, m.project_id, m.collection_id, sym
                    )
                    self._graph.put_node(
                        tenant_id,
                        csym_nid,
                        json.dumps({"kind": "collection_symbol", "symbol": sym}),
                    )
                    batch_edges.append(
                        (ev_nid, HCIREdgeType.REFERENCES.value, csym_nid, m.doc_id, sp.span_id)
                    )

                raw_txt = span_texts.get(sp.span_id, "")
                if not raw_txt:
                    continue
                for other_id, pat in doc_patterns.items():
                    if other_id == m.doc_id:
                        continue
                    if not pat.search(raw_txt):
                        continue
                    other_nid = _doc_node_id(tenant_id, other_id)
                    batch_edges.append(
                        (ev_nid, HCIREdgeType.REFERENCES.value, other_nid, m.doc_id, sp.span_id)
                    )
                    # Determine doc-level DEPENDS_ON vs REFERENCES without misclassifying supersession lines
                    is_dep = any(
                        pat.search(ln)
                        and any(
                            kw in ln.lower()
                            for kw in ("depend", "require", "compliance with", "per ")
                        )
                        for ln in raw_txt.splitlines()
                    )
                    doc_rel = HCIREdgeType.DEPENDS_ON if is_dep else HCIREdgeType.REFERENCES
                    batch_edges.append((doc_nid, doc_rel.value, other_nid, m.doc_id, sp.span_id))

        if target_ws is not None and tx_ops:
            res_coll = target_ws.commit_operations(
                tx_ops,
                author="hierarchical_index",
                tenant_id=tenant_id,
            )
            if not getattr(res_coll, "is_committed", True):
                raise RuntimeError(
                    f"HierarchicalCorpusIndex collection commit rejected: {getattr(res_coll, 'status', 'rejected')}"
                )
        if batch_edges:
            self._graph.link_edges_batch(tenant_id, batch_edges)
        return maps

    def locate_collection_sections(
        self,
        tenant_id: str,
        doc_ids: Sequence[str],
        *,
        query_symbols: Sequence[str] = (),
        query_terms: Sequence[str] = (),
        top_k: int = 8,
    ) -> list[SectionSummary]:
        """Locate relevant Level-1 sections across multiple authorized documents."""
        combined: list[SectionSummary] = []
        for did in doc_ids:
            combined.extend(
                self.locate_sections(
                    tenant_id,
                    did,
                    query_symbols=query_symbols,
                    query_terms=query_terms,
                    top_k=max(2, top_k),
                )
            )
        terms_low = [t.strip().lower() for t in query_terms if t.strip()]
        syms_low = [s.strip().lower() for s in query_symbols if s.strip()]

        def _sec_score(sec: SectionSummary) -> tuple[int, str]:
            hay = " ".join((*sec.section_path, *sec.local_symbols)).lower()
            hits = sum(2 for s in syms_low if s in hay) + sum(1 for t in terms_low if t in hay)
            return (-hits, sec.section_id)

        combined.sort(key=_sec_score)
        return combined[: max(1, top_k)]

    def trace_document_connection(
        self,
        tenant_id: str,
        start_doc_id: str,
        end_doc_id: str,
        *,
        allowed_docs: Sequence[str] | None = None,
        max_depth: int = 6,
        relation_filter: Sequence[str] | None = None,
    ) -> list[EdgeTriple]:
        """Trace shortest authorized cross-document path between *start_doc_id* and *end_doc_id*."""
        return self._graph.bfs_shortest_path(
            tenant_id,
            _doc_node_id(tenant_id, start_doc_id),
            _doc_node_id(tenant_id, end_doc_id),
            max_depth=max_depth,
            relation_filter=relation_filter,
            undirected=True,
            allowed_docs=allowed_docs,
        )
