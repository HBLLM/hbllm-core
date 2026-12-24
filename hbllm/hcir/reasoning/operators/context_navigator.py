"""Large-Scale Cognitive Context Navigator & Map-Reduce Operator (Phase P2-A/B/D).

Enables iterative, budget-governed HCIR reasoning over corpora vastly larger than
any working set or neural context window using:
- Level-2 GlobalCorpusMap inspection (without scanning raw text)
- Incremental hybrid search (`HybridSpanIndex`)
- Cross-span relational graph traversal (`CrossSpanGraph`)
- Bounded partition map-reduce (`GLOBAL_ENUMERATION`, `GLOBAL_AGGREGATION`, `GLOBAL_AUDIT`)
- Immutable, provenance-backed `EvidenceBundle` assembly & transaction proposals

Zero LLM dependencies; 100% deterministic CPU execution.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.memory.hierarchical_index import (
    ContradictionLink,
    EdgeTriple,
    HierarchicalCorpusIndex,
    _doc_node_id,
)
from hbllm.hcir.reasoning.evidence_bundle import (
    CandidateSpan,
    EvidenceBundle,
    EvidenceBundleBuilder,
    NavigatorTaskMode,
)
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    CognitiveResult,
    ProvenanceChain,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
)
from hbllm.hcir.reasoning.quantitative_conflicts import (
    AcceptanceTolerancePolicy,
    CollectionConflictAnalyzer,
    ConflictClassification,
)
from hbllm.hcir.stores.claim_store import IClaimStore
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.stores.span_store import (
    ApprovalStatus,
    ISpanStore,
    VerbatimSpan,
    parallel_filter_matching_indices,
    parallel_scan_terms_lines,
)


def _extract_query_terms(query: str) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for tok in re.findall(r"[A-Za-z0-9_:\u0D80-\u0DFF\u0B80-\u0BFF]{2,}", query):
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


_FOCUS_STOP_WORDS: frozenset[str] = frozenset(
    {
        "what",
        "which",
        "when",
        "where",
        "who",
        "whom",
        "whose",
        "why",
        "how",
        "does",
        "do",
        "did",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "shall",
        "will",
        "would",
        "could",
        "can",
        "may",
        "might",
        "must",
        "should",
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "these",
        "those",
        "into",
        "onto",
        "upon",
        "about",
        "over",
        "under",
        "across",
        "between",
        "within",
        "through",
        "by",
        "of",
        "in",
        "on",
        "to",
        "at",
        "as",
        "if",
        "or",
        "an",
        "not",
        "no",
        "yes",
        "any",
        "all",
        "every",
        "both",
        "each",
        "other",
        "same",
        "such",
        "than",
        "then",
        "there",
        "their",
        "list",
        "show",
        "find",
        "give",
        "tell",
        "report",
        "check",
        "verify",
        "explain",
        "describe",
        "compare",
        "audit",
        "enumerate",
        "identify",
        "required",
        "mandated",
        "specified",
        "active",
        "current",
        "currently",
        "present",
        "latest",
        "recent",
        "now",
        "document",
        "documents",
        "doc",
        "docs",
        "file",
        "files",
        "project",
        "projects",
        "collection",
        "collections",
        "repository",
        "contain",
        "contains",
        "conflict",
        "conflicts",
        "contradict",
        "contradicts",
        "supersede",
        "superseded",
        "supersedes",
        "regarding",
        "related",
        "relation",
        "trace",
        "chain",
        "path",
    }
)


def _extract_focus_terms(query: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for raw in _extract_query_terms(query):
        low = raw.lower()
        if low in _FOCUS_STOP_WORDS or len(low) < 2:
            continue
        if low not in seen:
            seen.add(low)
            out.append(low)
    return out


def _term_in_text(term: str, hay_lower: str) -> bool:
    if term in hay_lower:
        return True
    if len(term) > 4 and term.endswith("ies") and (term[:-3] + "y") in hay_lower:
        return True
    if len(term) > 4 and term.endswith("es") and term[:-2] in hay_lower:
        return True
    if len(term) > 3 and term.endswith("s") and term[:-1] in hay_lower:
        return True
    return False


def _find_mentioned_docs(query: str, doc_ids: Sequence[str]) -> list[str]:
    q_low = query.lower()
    mentioned = [did for did in doc_ids if did.lower() in q_low]
    if mentioned:
        return mentioned
    q_tokens = {t.lower() for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9._-]{2,}", query) if "-" in t}
    if q_tokens:
        for did in doc_ids:
            d_low = did.lower()
            if any(tok in d_low for tok in q_tokens):
                mentioned.append(did)
    return mentioned


@dataclass
class _PartitionAggState:
    """Composable deterministic monoid for map-reduce aggregations across partitions."""

    spans_scanned: int = 0
    spans_matched: int = 0
    record_count: int = 0
    numeric_count: int = 0
    numeric_sum: float = 0.0
    numeric_min: float = math.inf
    numeric_max: float = -math.inf
    distinct_values: set[str] = field(default_factory=set)
    group_counts: dict[str, int] = field(default_factory=dict)
    group_sums: dict[str, float] = field(default_factory=dict)

    def merge(self, other: _PartitionAggState) -> None:
        self.spans_scanned += other.spans_scanned
        self.spans_matched += other.spans_matched
        self.record_count += other.record_count
        self.numeric_count += other.numeric_count
        self.numeric_sum += other.numeric_sum
        if other.numeric_min < self.numeric_min:
            self.numeric_min = other.numeric_min
        if other.numeric_max > self.numeric_max:
            self.numeric_max = other.numeric_max
        self.distinct_values.update(other.distinct_values)
        for k, cnt in other.group_counts.items():
            self.group_counts[k] = self.group_counts.get(k, 0) + cnt
        for k, val in other.group_sums.items():
            self.group_sums[k] = self.group_sums.get(k, 0.0) + val


class ContextNavigatorOperator:
    """A12/P2 ReasoningOperator for out-of-core 1M+ corpus navigation & map-reduce."""

    def __init__(
        self,
        *,
        span_store: ISpanStore | None = None,
        hybrid_index: HybridSpanIndex | None = None,
        hierarchical_index: HierarchicalCorpusIndex | None = None,
    ) -> None:
        self._span_store = span_store
        self._hybrid_index = hybrid_index
        self._hierarchical_index = hierarchical_index

    @property
    def operator_id(self) -> str:
        return "context_navigator"

    @property
    def operator_name(self) -> str:
        return "Large-Scale Cognitive Context Navigator"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def bind_substrates(
        self,
        *,
        span_store: ISpanStore | None = None,
        hybrid_index: HybridSpanIndex | None = None,
        hierarchical_index: HierarchicalCorpusIndex | None = None,
    ) -> None:
        """Attach out-of-core retrieval & hierarchy substrates for reuse across invocations."""
        if span_store is not None:
            self._span_store = span_store
        if hybrid_index is not None:
            self._hybrid_index = hybrid_index
        if hierarchical_index is not None:
            self._hierarchical_index = hierarchical_index

    def _resolve_substrates(
        self, params: dict[str, Any]
    ) -> tuple[ISpanStore | None, HybridSpanIndex | None, HierarchicalCorpusIndex | None]:
        store = params.get("span_store", self._span_store)
        h_idx = params.get("hybrid_index", self._hybrid_index)
        hier = params.get("hierarchical_index", self._hierarchical_index)
        return store, h_idx, hier

    @staticmethod
    def _parse_mode(raw_mode: Any) -> NavigatorTaskMode:
        if isinstance(raw_mode, NavigatorTaskMode):
            return raw_mode
        if isinstance(raw_mode, str) and raw_mode.strip():
            try:
                return NavigatorTaskMode(raw_mode.strip().lower())
            except ValueError:
                return NavigatorTaskMode.LOCAL
        return NavigatorTaskMode.LOCAL

    def can_handle(self, problem: ReasoningProblem, context: CognitiveContext) -> float:
        params = problem.param_dict
        store, h_idx, hier = self._resolve_substrates(params)
        has_mode_or_doc = any(
            k in params
            for k in (
                "navigator_mode",
                "task_mode",
                "doc_id",
                "corpus_query",
                "enum_pattern",
                "agg_pattern",
            )
        )
        if not has_mode_or_doc:
            return 0.0
        if store is None and hier is None and h_idx is None:
            return 0.0
        if "navigator_mode" in params or "task_mode" in params:
            return 0.95
        if "doc_id" in params:
            return 0.85
        return 0.65

    def estimated_cost(self, problem: ReasoningProblem, context: CognitiveContext) -> ResourceCost:
        mode = self._parse_mode(
            problem.param_dict.get("navigator_mode", problem.param_dict.get("task_mode"))
        )
        global_modes = {
            NavigatorTaskMode.GLOBAL_ENUMERATION,
            NavigatorTaskMode.GLOBAL_AGGREGATION,
            NavigatorTaskMode.GLOBAL_AUDIT,
        }
        return ResourceCost(
            wall_clock_ms=40.0 if mode in global_modes else 8.0,
            operators_invoked=1,
            simulation_steps_used=0,
            nodes_read=64 if mode in global_modes else 16,
            edges_read=64 if mode != NavigatorTaskMode.LOCAL else 8,
        )

    def navigate(
        self,
        *,
        tenant_id: str,
        doc_id: str,
        query: str = "",
        mode: NavigatorTaskMode = NavigatorTaskMode.LOCAL,
        span_store: ISpanStore | None = None,
        hybrid_index: HybridSpanIndex | None = None,
        hierarchical_index: HierarchicalCorpusIndex | None = None,
        top_k: int = 8,
        max_hops: int = 3,
        max_bundle_tokens: int = 4096,
        max_items: int = 16,
        partition_size: int = 32,
        seed_symbols: Sequence[str] = (),
        seed_span_ids: Sequence[str] = (),
        relation_filter: Sequence[str] | None = None,
        enum_pattern: str | None = None,
        enum_predicate: Callable[[VerbatimSpan, str], Sequence[dict[str, Any]]] | None = None,
        agg_pattern: str | None = None,
        agg_map_fn: Callable[[VerbatimSpan, str], dict[str, Any] | None] | None = None,
        audit_rules: Sequence[tuple[str, str]] = (),
        verify_hashes: bool = True,
        compute_budget_ms: int = 0,
    ) -> tuple[EvidenceBundle, bool]:
        """Direct out-of-core navigation helper returning ``(EvidenceBundle, budget_exhausted)``."""
        store = span_store or self._span_store
        h_idx = hybrid_index or self._hybrid_index
        hier = hierarchical_index or self._hierarchical_index
        if store is None:
            raise ValueError(
                "ContextNavigatorOperator requires an ISpanStore to assemble evidence."
            )

        t_start = time.perf_counter()
        deadline_ms = float(compute_budget_ms) if compute_budget_ms > 0 else 0.0

        def _over_budget() -> bool:
            if deadline_ms <= 0.0:
                return False
            return ((time.perf_counter() - t_start) * 1000.0) >= deadline_ms

        candidates: list[CandidateSpan] = []
        graph_paths: list[list[EdgeTriple]] = []
        contradictions: list[ContradictionLink] = []
        enumerated: list[dict[str, Any]] = []
        audit_findings: list[dict[str, Any]] = []
        agg_metrics: dict[str, Any] = {}
        partitions_scanned = 0
        total_partitions = 0
        budget_exhausted = False
        coverage_override: float | None = None
        completeness_override: bool | None = None

        query_terms = _extract_query_terms(query)
        seeds = list(dict.fromkeys([*seed_symbols, *query_terms]))

        if mode == NavigatorTaskMode.LOCAL:
            if hier is not None and query_terms:
                sections = hier.locate_sections(
                    tenant_id,
                    doc_id,
                    query_symbols=seeds,
                    query_terms=query_terms,
                    top_k=max(2, top_k),
                )
                for rank, sec in enumerate(sections):
                    # Keep map prior small (< 1/(60+1) RRF) so exact/symbol/BM25 hits rank first.
                    bonus = 0.004 / (rank + 1)
                    for sid in sec.span_ids[:2]:
                        sp = store.get_span(tenant_id, sid)
                        if sp is not None:
                            candidates.append(
                                CandidateSpan(
                                    span_id=sid,
                                    tenant_id=tenant_id,
                                    doc_id=doc_id,
                                    ordinal=sp.ordinal,
                                    score=bonus,
                                    section_path=sp.section_path,
                                    retrieval_mode="hierarchical_map",
                                    reasons=(f"map_section:{sec.section_id}",),
                                )
                            )
            if h_idx is not None and query.strip():
                for hit in h_idx.query(
                    tenant_id=tenant_id,
                    query_text=query,
                    top_k=top_k,
                    doc_filter=doc_id or None,
                ):
                    candidates.append(CandidateSpan.from_search_hit(hit, retrieval_mode="hybrid"))

        elif mode in (NavigatorTaskMode.MULTI_HOP, NavigatorTaskMode.GRAPH_REASONING):
            frontier_spans: dict[str, float] = {}
            for s_id in seed_span_ids:
                frontier_spans[s_id] = max(frontier_spans.get(s_id, 0.0), 1.0)

            if h_idx is not None and query.strip() and mode == NavigatorTaskMode.MULTI_HOP:
                for hit in h_idx.query(
                    tenant_id=tenant_id,
                    query_text=query,
                    top_k=max(4, top_k // 2),
                    doc_filter=doc_id or None,
                ):
                    frontier_spans[hit.span_id] = max(
                        frontier_spans.get(hit.span_id, 0.0), float(hit.score) + 0.5
                    )
                    candidates.append(
                        CandidateSpan.from_search_hit(hit, retrieval_mode="multi_hop_seed")
                    )

            if hier is not None:
                # Expand from seed symbols across DEFINES / REFERENCES / DEPENDS_ON edges
                symbol_nodes: list[str] = []
                for sym in seeds:
                    for sid in hier.find_symbol_definitions(tenant_id, doc_id, sym):
                        frontier_spans[sid] = max(frontier_spans.get(sid, 0.0), 1.2)
                    for sid in hier.find_symbol_references(tenant_id, doc_id, sym):
                        frontier_spans[sid] = max(frontier_spans.get(sid, 0.0), 0.9)
                    symbol_nodes.append(f"sym::{tenant_id}::{doc_id}::{sym}")

                # Traverse bounded subgraphs from both seed spans and seed symbols
                centers = [f"ev_{sid}" for sid in list(frontier_spans.keys())[:4]] + symbol_nodes[
                    :4
                ]
                seen_graph_edges: set[EdgeTriple] = set()
                for center in centers:
                    if _over_budget():
                        budget_exhausted = True
                        break
                    nodes, edges = hier.cross_span_graph.extract_subgraph(
                        tenant_id,
                        center,
                        depth=max(1, max_hops),
                        max_nodes=max(32, top_k * 8),
                        relation_filter=relation_filter,
                        undirected=True,
                    )
                    for nid in nodes:
                        if nid.startswith("ev_") and not nid.startswith("ev_bundle_"):
                            sp_id = nid.removeprefix("ev_")
                            frontier_spans[sp_id] = max(frontier_spans.get(sp_id, 0.0), 0.75)
                    for e in edges:
                        seen_graph_edges.add(e)

                # Connect distinct discovered endpoints by shortest path (e.g. def <-> usage)
                span_list = list(frontier_spans.keys())
                if len(span_list) >= 2:
                    anchor = span_list[0]
                    for other in span_list[1 : min(len(span_list), 6)]:
                        if _over_budget():
                            budget_exhausted = True
                            break
                        path = hier.trace_span_connection(
                            tenant_id, anchor, other, max_depth=max(2, max_hops * 2)
                        )
                        if path:
                            graph_paths.append(path)
                if not graph_paths and seen_graph_edges:
                    graph_paths.append(sorted(seen_graph_edges)[:12])

                contradictions.extend(hier.find_contradictions(tenant_id, doc_id))

            for sp_id, sc in frontier_spans.items():
                sp = store.get_span(tenant_id, sp_id)
                if sp is not None:
                    candidates.append(
                        CandidateSpan(
                            span_id=sp_id,
                            tenant_id=tenant_id,
                            doc_id=sp.doc_id,
                            ordinal=sp.ordinal,
                            score=sc,
                            section_path=sp.section_path,
                            retrieval_mode=mode.value,
                            reasons=(f"graph_hop:{mode.value}",),
                        )
                    )

        elif mode == NavigatorTaskMode.GLOBAL_ENUMERATION:
            all_spans = store.list_document_spans(tenant_id, doc_id)
            p_size = max(1, int(partition_size))
            partitions = [all_spans[i : i + p_size] for i in range(0, len(all_spans), p_size)]
            total_partitions = len(partitions)
            compiled_rx = re.compile(enum_pattern) if enum_pattern else None
            terms_lower = [t.lower() for t in query_terms]

            for part in partitions:
                if _over_budget():
                    budget_exhausted = True
                    break
                part_texts = store.read_spans_text_batch(
                    tenant_id, [sp.span_id for sp in part], include_overlap=False
                )
                if enum_predicate is None and compiled_rx is None and terms_lower:
                    term_hits = parallel_scan_terms_lines(
                        [(sp.span_id, sp.ordinal, part_texts.get(sp.span_id, "")) for sp in part],
                        terms_lower,
                    )
                    hits_by_span: dict[str, int] = {}
                    for sid_h, ord_h, line_h, lno_h in term_hits:
                        sp_meta = next((s for s in part if s.span_id == sid_h), None)
                        sec_p = sp_meta.section_path if sp_meta else ()
                        enumerated.append(
                            {
                                "span_id": sid_h,
                                "ordinal": ord_h,
                                "line": line_h,
                                "line_no": lno_h,
                                "section_path": sec_p,
                            }
                        )
                        hits_by_span[sid_h] = hits_by_span.get(sid_h, 0) + 1
                    for sp in part:
                        c_hit = hits_by_span.get(sp.span_id, 0)
                        if c_hit > 0:
                            candidates.append(
                                CandidateSpan(
                                    span_id=sp.span_id,
                                    tenant_id=tenant_id,
                                    doc_id=doc_id,
                                    ordinal=sp.ordinal,
                                    score=float(c_hit),
                                    section_path=sp.section_path,
                                    retrieval_mode="global_enumeration",
                                    reasons=(f"enum_matches:{c_hit}",),
                                )
                            )
                    partitions_scanned += 1
                    continue

                if enum_predicate is None and compiled_rx is not None and enum_pattern:
                    match_idx_set = set(
                        parallel_filter_matching_indices(
                            [part_texts.get(sp.span_id, "") for sp in part], enum_pattern
                        )
                    )
                else:
                    match_idx_set = set(range(len(part)))

                for p_idx, sp in enumerate(part):
                    if p_idx not in match_idx_set:
                        continue
                    text = part_texts.get(sp.span_id, "")
                    span_hits = 0
                    if enum_predicate is not None:
                        for rec in enum_predicate(sp, text):
                            rec_copy = dict(rec)
                            rec_copy.setdefault("span_id", sp.span_id)
                            rec_copy.setdefault("ordinal", sp.ordinal)
                            enumerated.append(rec_copy)
                            span_hits += 1
                    elif compiled_rx is not None:
                        for m in compiled_rx.finditer(text):
                            groups = m.groupdict()
                            enumerated.append(
                                {
                                    "span_id": sp.span_id,
                                    "ordinal": sp.ordinal,
                                    "match": m.group(0),
                                    "groups": groups if groups else m.groups(),
                                    "char_offset": m.start(),
                                    "section_path": sp.section_path,
                                }
                            )
                            span_hits += 1
                    if span_hits > 0:
                        candidates.append(
                            CandidateSpan(
                                span_id=sp.span_id,
                                tenant_id=tenant_id,
                                doc_id=doc_id,
                                ordinal=sp.ordinal,
                                score=float(span_hits),
                                section_path=sp.section_path,
                                retrieval_mode="global_enumeration",
                                reasons=(f"enum_matches:{span_hits}",),
                            )
                        )
                partitions_scanned += 1

        elif mode == NavigatorTaskMode.GLOBAL_AGGREGATION:
            all_spans = store.list_document_spans(tenant_id, doc_id)
            p_size = max(1, int(partition_size))
            partitions = [all_spans[i : i + p_size] for i in range(0, len(all_spans), p_size)]
            total_partitions = len(partitions)
            agg_rx = re.compile(agg_pattern) if agg_pattern else None
            global_state = _PartitionAggState()

            for part in partitions:
                if _over_budget():
                    budget_exhausted = True
                    break
                part_state = _PartitionAggState()
                part_texts = store.read_spans_text_batch(
                    tenant_id, [sp.span_id for sp in part], include_overlap=False
                )
                if agg_map_fn is None and agg_rx is not None and agg_pattern:
                    match_idx_set = set(
                        parallel_filter_matching_indices(
                            [part_texts.get(sp.span_id, "") for sp in part], agg_pattern
                        )
                    )
                else:
                    match_idx_set = set(range(len(part)))

                for p_idx, sp in enumerate(part):
                    part_state.spans_scanned += 1
                    if p_idx not in match_idx_set:
                        continue
                    text = part_texts.get(sp.span_id, "")
                    span_matches = 0
                    if agg_map_fn is not None:
                        res = agg_map_fn(sp, text)
                        if res:
                            span_matches += int(res.get("count", 1))
                            part_state.record_count += int(res.get("count", 1))
                            if "sum" in res:
                                val = float(res["sum"])
                                part_state.numeric_count += int(res.get("numeric_count", 1))
                                part_state.numeric_sum += val
                                part_state.numeric_min = min(
                                    part_state.numeric_min, float(res.get("min", val))
                                )
                                part_state.numeric_max = max(
                                    part_state.numeric_max, float(res.get("max", val))
                                )
                            for dv in res.get("distinct", ()):
                                part_state.distinct_values.add(str(dv))
                            for gk, gv in (res.get("groups") or {}).items():
                                part_state.group_counts[str(gk)] = part_state.group_counts.get(
                                    str(gk), 0
                                ) + int(gv)
                    elif agg_rx is not None:
                        for m in agg_rx.finditer(text):
                            span_matches += 1
                            part_state.record_count += 1
                            gd = m.groupdict()
                            grp = gd.get("group") or gd.get("key")
                            val_raw = gd.get("value") or (m.group(1) if m.groups() else m.group(0))
                            if grp is not None:
                                part_state.group_counts[grp] = (
                                    part_state.group_counts.get(grp, 0) + 1
                                )
                            part_state.distinct_values.add(str(val_raw))
                            try:
                                num = float(val_raw)
                            except (TypeError, ValueError):
                                num = math.nan
                            if math.isfinite(num):
                                part_state.numeric_count += 1
                                part_state.numeric_sum += num
                                if num < part_state.numeric_min:
                                    part_state.numeric_min = num
                                if num > part_state.numeric_max:
                                    part_state.numeric_max = num
                                if grp is not None:
                                    part_state.group_sums[grp] = (
                                        part_state.group_sums.get(grp, 0.0) + num
                                    )
                    else:
                        part_state.record_count += len(text.splitlines())
                        span_matches += 1

                    if span_matches > 0:
                        part_state.spans_matched += 1
                        if len(candidates) < max_items * 2:
                            candidates.append(
                                CandidateSpan(
                                    span_id=sp.span_id,
                                    tenant_id=tenant_id,
                                    doc_id=doc_id,
                                    ordinal=sp.ordinal,
                                    score=float(span_matches),
                                    section_path=sp.section_path,
                                    retrieval_mode="global_aggregation",
                                    reasons=(f"agg_records:{span_matches}",),
                                )
                            )
                global_state.merge(part_state)
                partitions_scanned += 1

            agg_metrics = {
                "spans_scanned": global_state.spans_scanned,
                "spans_matched": global_state.spans_matched,
                "record_count": global_state.record_count,
                "numeric_count": global_state.numeric_count,
                "numeric_sum": global_state.numeric_sum,
                "numeric_mean": (
                    global_state.numeric_sum / global_state.numeric_count
                    if global_state.numeric_count > 0
                    else None
                ),
                "numeric_min": (
                    global_state.numeric_min if global_state.numeric_count > 0 else None
                ),
                "numeric_max": (
                    global_state.numeric_max if global_state.numeric_count > 0 else None
                ),
                "distinct_count": len(global_state.distinct_values),
                "distinct_sample": sorted(global_state.distinct_values)[:50],
                "group_counts": dict(sorted(global_state.group_counts.items())),
                "group_sums": dict(sorted(global_state.group_sums.items())),
            }

        elif mode == NavigatorTaskMode.GLOBAL_AUDIT:
            all_spans = store.list_document_spans(tenant_id, doc_id)
            p_size = max(1, int(partition_size))
            partitions = [all_spans[i : i + p_size] for i in range(0, len(all_spans), p_size)]
            total_partitions = len(partitions)

            if hier is not None:
                found_contras = list(hier.find_contradictions(tenant_id, doc_id))
                contradictions.extend(found_contras)
                for cl in found_contras:
                    audit_findings.append(
                        {
                            "kind": "contradiction",
                            "span_a_id": cl.span_a_id,
                            "span_b_id": cl.span_b_id,
                            "subject": cl.canonical_key[0],
                            "predicate": cl.canonical_key[1],
                            "reason": cl.reason,
                        }
                    )
                    for sid in (cl.span_a_id, cl.span_b_id):
                        sp = store.get_span(tenant_id, sid)
                        if sp is not None:
                            candidates.append(
                                CandidateSpan(
                                    span_id=sid,
                                    tenant_id=tenant_id,
                                    doc_id=doc_id,
                                    ordinal=sp.ordinal,
                                    score=2.0,
                                    section_path=sp.section_path,
                                    retrieval_mode="global_audit",
                                    reasons=(f"contradiction:{cl.canonical_key[0]}",),
                                )
                            )

            compiled_rules = [(rid, pat, re.compile(pat)) for rid, pat in audit_rules]
            for part in partitions:
                if _over_budget():
                    budget_exhausted = True
                    break
                if compiled_rules:
                    part_texts = store.read_spans_text_batch(
                        tenant_id, [sp.span_id for sp in part], include_overlap=False
                    )
                    for rid, pat_str, rx in compiled_rules:
                        match_idx = parallel_filter_matching_indices(
                            [part_texts.get(sp.span_id, "") for sp in part], pat_str
                        )
                        for p_idx in match_idx:
                            sp = part[p_idx]
                            text = part_texts.get(sp.span_id, "")
                            for m in rx.finditer(text):
                                audit_findings.append(
                                    {
                                        "kind": "rule_match",
                                        "rule_id": rid,
                                        "span_id": sp.span_id,
                                        "ordinal": sp.ordinal,
                                        "match": m.group(0),
                                        "char_offset": m.start(),
                                    }
                                )
                                candidates.append(
                                    CandidateSpan(
                                        span_id=sp.span_id,
                                        tenant_id=tenant_id,
                                        doc_id=doc_id,
                                        ordinal=sp.ordinal,
                                        score=1.5,
                                        section_path=sp.section_path,
                                        exact_offset=m.start(),
                                        retrieval_mode="global_audit",
                                        reasons=(f"audit_rule:{rid}",),
                                    )
                                )
                partitions_scanned += 1

        if mode in (NavigatorTaskMode.GLOBAL_AUDIT,) and hier is not None and not compiled_rules:
            # Partition sweep verified all indexed hierarchy spans + contradictions cleanly
            coverage_override = (
                1.0
                if not budget_exhausted
                else float(partitions_scanned) / max(1, total_partitions)
            )
            completeness_override = not budget_exhausted

        bundle = EvidenceBundleBuilder.build(
            store,
            candidates,
            tenant_id=tenant_id,
            doc_id=doc_id,
            query=query,
            task_mode=mode,
            max_bundle_tokens=max_bundle_tokens,
            max_items=max_items,
            verify_hashes=verify_hashes,
            contradictions=contradictions,
            graph_paths=graph_paths,
            enumerated_records=enumerated,
            aggregated_metrics=agg_metrics,
            audit_findings=audit_findings,
            partitions_scanned=partitions_scanned,
            total_partitions=total_partitions,
            coverage_score=coverage_override,
            completeness_satisfied=completeness_override,
        )
        return bundle, budget_exhausted

    def navigate_collection(
        self,
        *,
        tenant_id: str,
        project_id: str = "default",
        collection_id: str = "default",
        query: str,
        mode: NavigatorTaskMode = NavigatorTaskMode.LOCAL,
        authorized_project_ids: Sequence[str] | None = None,
        as_of_date: str | None = None,
        include_superseded: bool = True,
        span_store: ISpanStore | None = None,
        hybrid_index: HybridSpanIndex | None = None,
        hierarchical_index: HierarchicalCorpusIndex | None = None,
        top_k: int = 8,
        max_hops: int = 3,
        max_bundle_tokens: int = 4096,
        max_items: int = 16,
        partition_size: int = 32,
        seed_symbols: Sequence[str] = (),
        relation_filter: Sequence[str] | None = None,
        enum_pattern: str | None = None,
        verify_hashes: bool = True,
        compute_budget_ms: int = 5000,
        claim_store: IClaimStore | None = None,
        tolerance_policy: AcceptanceTolerancePolicy | None = None,
        min_relevance_score: float = 0.015,
        score_margin_ratio: float = 0.72,
        authorized_doc_ids: frozenset[str] | set[str] | None = None,
    ) -> tuple[EvidenceBundle, bool]:
        """Navigate an authorized multi-document project collection with temporal & conflict awareness."""
        store = span_store or self._span_store
        h_idx = hybrid_index or self._hybrid_index
        hier = hierarchical_index or self._hierarchical_index
        if store is None:
            raise ValueError("ISpanStore must be configured on ContextNavigatorOperator")

        t0 = time.perf_counter()
        budget_ms = max(50, int(compute_budget_ms))
        manifests = store.list_documents(
            tenant_id,
            project_id=project_id,
            collection_id=collection_id,
            authorized_project_ids=authorized_project_ids,
            as_of_date=as_of_date,
            include_superseded=include_superseded,
        )
        if authorized_doc_ids is not None:
            manifests = [m for m in manifests if m.doc_id in authorized_doc_ids]
        allowed_doc_ids = [m.doc_id for m in manifests]
        manifest_by_id = {m.doc_id: m for m in manifests}
        scope_doc_id = f"collection:{project_id}:{collection_id}"

        if not allowed_doc_ids:
            empty_bundle = EvidenceBundleBuilder.build(
                store,
                (),
                tenant_id=tenant_id,
                doc_id=scope_doc_id,
                query=query,
                task_mode=mode,
                max_bundle_tokens=max_bundle_tokens,
                max_items=max_items,
                verify_hashes=verify_hashes,
                extra_provenance={
                    "project_id": project_id,
                    "collection_id": collection_id,
                    "as_of_date": as_of_date,
                    "allowed_doc_ids": [],
                    "classified_conflicts": [],
                },
            )
            return empty_bundle, False

        def _over_budget() -> bool:
            return ((time.perf_counter() - t0) * 1000.0) >= float(budget_ms)

        query_terms = _extract_query_terms(query)
        focus_terms = _extract_focus_terms(query)
        mentioned_docs = _find_mentioned_docs(query, allowed_doc_ids)
        mentioned_set = set(mentioned_docs)
        seeds = list(dict.fromkeys([*seed_symbols, *query_terms]))
        candidates: list[CandidateSpan] = []
        contradictions: list[ContradictionLink] = []
        graph_paths: list[list[EdgeTriple]] = []
        enumerated: list[dict[str, Any]] = []
        audit_findings: list[dict[str, Any]] = []
        classified_records: list[dict[str, Any]] = []
        partitions_scanned = 0
        total_partitions = 0
        budget_exhausted = False
        coverage_override: float | None = None
        completeness_override: bool | None = None
        abstained = False
        abstention_reason = ""
        bundle_confidence: float | None = None

        def _prune_candidates(
            raw: list[CandidateSpan],
            *,
            apply_abstention: bool = True,
        ) -> list[CandidateSpan]:
            nonlocal abstained, abstention_reason, bundle_confidence
            if not raw:
                if apply_abstention:
                    abstained = True
                    abstention_reason = "insufficient_evidence: no candidate spans retrieved"
                    bundle_confidence = 0.0
                return []

            dedup: dict[tuple[str, str], CandidateSpan] = {}
            for cand in raw:
                key = (cand.doc_id, cand.span_id)
                prev = dedup.get(key)
                if prev is None or cand.score > prev.score:
                    dedup[key] = cand

            span_ids = [c.span_id for c in dedup.values()]
            texts = store.read_spans_text_batch(tenant_id, span_ids, include_overlap=False)

            scored: list[tuple[int, float, CandidateSpan]] = []
            max_focus_hits = 0
            for cand in dedup.values():
                txt = texts.get(cand.span_id, "")
                hay = f"{cand.doc_id} {' '.join(cand.section_path)} {txt}".lower()
                hits = sum(1 for ft in focus_terms if _term_in_text(ft, hay))
                max_focus_hits = max(max_focus_hits, hits)
                frac = (hits / len(focus_terms)) if focus_terms else 1.0
                doc_boost = 0.50 if cand.doc_id in mentioned_set else 0.0
                new_score = float(cand.score) + doc_boost + (0.50 * (frac**2))
                sig = dict(cand.signals)
                sig["focus_hits"] = float(hits)
                sig["focus_frac"] = round(frac, 4)
                scored.append(
                    (
                        hits,
                        float(cand.score),
                        CandidateSpan(
                            span_id=cand.span_id,
                            tenant_id=cand.tenant_id,
                            doc_id=cand.doc_id,
                            ordinal=cand.ordinal,
                            score=new_score,
                            signals=sig,
                            section_path=cand.section_path,
                            exact_offset=cand.exact_offset,
                            retrieval_mode=cand.retrieval_mode,
                            reasons=cand.reasons,
                        ),
                    )
                )

            scored.sort(key=lambda item: (-item[2].score, -item[0], item[2].ordinal))
            top_cand = scored[0][2]
            top_raw_score = max(item[1] for item in scored)

            if apply_abstention:
                if top_cand.score < float(min_relevance_score):
                    abstained = True
                    abstention_reason = f"insufficient_evidence: top score {top_cand.score:.4f} < {min_relevance_score:.4f}"
                    bundle_confidence = 0.0
                    return []
                if (
                    focus_terms
                    and max_focus_hits == 0
                    and not mentioned_set
                    and top_raw_score < 0.05
                ):
                    abstained = True
                    abstention_reason = (
                        "insufficient_evidence: no focus term matches above minimum threshold"
                    )
                    bundle_confidence = 0.0
                    return []

            threshold = top_cand.score * float(score_margin_ratio)
            pruned: list[CandidateSpan] = []
            for hits, _raw_sc, cand in scored:
                if cand.score >= threshold or (cand.doc_id in mentioned_set and hits >= 1):
                    pruned.append(cand)
            if not pruned:
                pruned = [top_cand]
            bundle_confidence = min(1.0, max(0.25, top_cand.score))
            return pruned

        if mode == NavigatorTaskMode.LOCAL:
            if hier is not None and query_terms:
                sections = hier.locate_collection_sections(
                    tenant_id,
                    allowed_doc_ids,
                    query_symbols=seeds,
                    query_terms=query_terms,
                    top_k=max(2, top_k),
                )
                for rank, sec in enumerate(sections):
                    bonus = 0.004 / (rank + 1)
                    for sid in sec.span_ids[:2]:
                        sp = store.get_span(tenant_id, sid)
                        if sp is not None and sp.doc_id in manifest_by_id:
                            candidates.append(
                                CandidateSpan(
                                    span_id=sid,
                                    tenant_id=tenant_id,
                                    doc_id=sp.doc_id,
                                    ordinal=sp.ordinal,
                                    score=bonus,
                                    section_path=sp.section_path,
                                    retrieval_mode="hierarchical_map",
                                    reasons=(f"map_section:{sec.section_id}",),
                                )
                            )
            if h_idx is not None and query.strip():
                for hit in h_idx.query(
                    tenant_id=tenant_id,
                    query_text=query,
                    top_k=top_k,
                    doc_ids=allowed_doc_ids,
                ):
                    candidates.append(CandidateSpan.from_search_hit(hit, retrieval_mode="hybrid"))
            candidates = _prune_candidates(candidates, apply_abstention=True)

        elif mode in (NavigatorTaskMode.MULTI_HOP, NavigatorTaskMode.GRAPH_REASONING):
            frontier_spans: dict[str, float] = {}
            hybrid_docs: list[str] = []

            if h_idx is not None and query.strip():
                for hit in h_idx.query(
                    tenant_id=tenant_id,
                    query_text=query,
                    top_k=max(4, top_k),
                    doc_ids=allowed_doc_ids,
                ):
                    frontier_spans[hit.span_id] = max(
                        frontier_spans.get(hit.span_id, 0.0), float(hit.score) + 0.35
                    )
                    if hit.doc_id not in hybrid_docs:
                        hybrid_docs.append(hit.doc_id)
                    candidates.append(
                        CandidateSpan.from_search_hit(hit, retrieval_mode="multi_hop_seed")
                    )

            for m_doc in mentioned_docs:
                for sp in store.list_document_spans(tenant_id, m_doc)[:2]:
                    frontier_spans[sp.span_id] = max(frontier_spans.get(sp.span_id, 0.0), 0.75)

            path_docs: set[str] = set(mentioned_docs)
            if hier is not None:
                centers = [_doc_node_id(tenant_id, did) for did in mentioned_docs[:4]] + [
                    f"ev_{sid}" for sid in list(frontier_spans.keys())[:4]
                ]
                seen_graph_edges: set[EdgeTriple] = set()
                seed_docs: list[str] = list(dict.fromkeys([*mentioned_docs, *hybrid_docs[:3]]))
                discovered_docs: list[str] = list(seed_docs)
                doc_prefix = f"doc::{tenant_id}::"

                for center in centers:
                    if _over_budget():
                        budget_exhausted = True
                        break
                    nodes, edges = hier.cross_span_graph.extract_subgraph(
                        tenant_id,
                        center,
                        depth=max(1, max_hops),
                        max_nodes=max(48, top_k * 8),
                        relation_filter=relation_filter,
                        undirected=True,
                        allowed_docs=allowed_doc_ids,
                    )
                    for nid in nodes:
                        if nid.startswith(doc_prefix):
                            did = nid[len(doc_prefix) :]
                            if did in manifest_by_id and did not in discovered_docs:
                                discovered_docs.append(did)
                        elif nid.startswith("ev_") and not nid.startswith("ev_bundle_"):
                            sp_id = nid.removeprefix("ev_")
                            frontier_spans[sp_id] = max(frontier_spans.get(sp_id, 0.0), 0.55)
                    seen_graph_edges.update(edges)

                trace_targets = seed_docs if len(seed_docs) >= 2 else discovered_docs[:4]
                if len(trace_targets) >= 2:
                    anchor_doc = trace_targets[0]
                    for other_doc in trace_targets[1 : min(len(trace_targets), 6)]:
                        if _over_budget():
                            budget_exhausted = True
                            break
                        path = hier.trace_document_connection(
                            tenant_id,
                            anchor_doc,
                            other_doc,
                            allowed_docs=allowed_doc_ids,
                            max_depth=max(2, max_hops * 2),
                            relation_filter=relation_filter,
                        )
                        if path:
                            graph_paths.append(path)
                            for src_n, _rel_n, dst_n in path:
                                for node_n in (src_n, dst_n):
                                    if node_n.startswith(doc_prefix):
                                        path_docs.add(node_n[len(doc_prefix) :])
                                    elif node_n.startswith("ev_") and not node_n.startswith(
                                        "ev_bundle_"
                                    ):
                                        sp_n = store.get_span(tenant_id, node_n.removeprefix("ev_"))
                                        if sp_n is not None and sp_n.doc_id in manifest_by_id:
                                            path_docs.add(sp_n.doc_id)
                if not graph_paths and seen_graph_edges:
                    graph_paths.append(sorted(seen_graph_edges)[:16])

                for did in path_docs or set(trace_targets[:3]):
                    for sp in store.list_document_spans(tenant_id, did)[:2]:
                        frontier_spans[sp.span_id] = max(frontier_spans.get(sp.span_id, 0.0), 0.65)

            for sp_id, sc in frontier_spans.items():
                sp = store.get_span(tenant_id, sp_id)
                if sp is not None and sp.doc_id in manifest_by_id:
                    if path_docs and sp.doc_id not in path_docs and len(path_docs) >= 2:
                        continue
                    candidates.append(
                        CandidateSpan(
                            span_id=sp_id,
                            tenant_id=tenant_id,
                            doc_id=sp.doc_id,
                            ordinal=sp.ordinal,
                            score=sc,
                            section_path=sp.section_path,
                            retrieval_mode=mode.value,
                            reasons=(f"cross_doc_hop:{mode.value}",),
                        )
                    )
            if path_docs and len(path_docs) >= 2:
                candidates = [c for c in candidates if c.doc_id in path_docs] or candidates
            candidates = _prune_candidates(candidates, apply_abstention=True)

        elif mode == NavigatorTaskMode.GLOBAL_ENUMERATION:
            if authorized_doc_ids is not None:
                all_spans = [
                    sp
                    for did in allowed_doc_ids
                    for sp in store.list_document_spans(tenant_id, did)
                ]
            else:
                all_spans = store.list_collection_spans(
                    tenant_id,
                    project_id=project_id,
                    collection_id=collection_id,
                    authorized_project_ids=authorized_project_ids,
                    as_of_date=as_of_date,
                    include_superseded=include_superseded,
                )
            p_size = max(1, int(partition_size))
            partitions = [all_spans[i : i + p_size] for i in range(0, len(all_spans), p_size)]
            total_partitions = len(partitions)
            compiled_rx = re.compile(enum_pattern) if enum_pattern else None
            enum_terms = focus_terms or [t.lower() for t in query_terms]

            for part in partitions:
                if _over_budget():
                    budget_exhausted = True
                    break
                part_texts = store.read_spans_text_batch(
                    tenant_id, [sp.span_id for sp in part], include_overlap=False
                )
                for sp in part:
                    txt = part_texts.get(sp.span_id, "")
                    section_low = " ".join(sp.section_path).lower()
                    strict_lines: list[tuple[int, str, int]] = []
                    relaxed_lines: list[tuple[int, str, int]] = []
                    for lno, ln in enumerate(txt.splitlines()):
                        ln_s = ln.strip()
                        if not ln_s:
                            continue
                        if compiled_rx is not None:
                            if compiled_rx.search(ln_s):
                                strict_lines.append((lno, ln_s, len(enum_terms) or 1))
                        elif enum_terms:
                            hay_low = f"{section_low} {ln_s.lower()}"
                            hit_cnt = sum(1 for t in enum_terms if _term_in_text(t, hay_low))
                            if hit_cnt == len(enum_terms):
                                strict_lines.append((lno, ln_s, hit_cnt))
                            elif hit_cnt >= max(2, (len(enum_terms) + 1) // 2):
                                relaxed_lines.append((lno, ln_s, hit_cnt))
                        else:
                            strict_lines.append((lno, ln_s, 1))
                    chosen_lines = strict_lines if strict_lines else relaxed_lines
                    if chosen_lines:
                        for lno, ln_s, _hcnt in chosen_lines:
                            enumerated.append(
                                {
                                    "doc_id": sp.doc_id,
                                    "span_id": sp.span_id,
                                    "ordinal": sp.ordinal,
                                    "line_no": lno,
                                    "line": ln_s,
                                    "section_path": sp.section_path,
                                }
                            )
                        best_line_hits = max(h for _, _, h in chosen_lines)
                        candidates.append(
                            CandidateSpan(
                                span_id=sp.span_id,
                                tenant_id=tenant_id,
                                doc_id=sp.doc_id,
                                ordinal=sp.ordinal,
                                score=float(best_line_hits) + 0.1 * len(chosen_lines),
                                section_path=sp.section_path,
                                retrieval_mode="global_enumeration",
                                reasons=(f"collection_enum:{len(chosen_lines)}",),
                            )
                        )
                partitions_scanned += 1
            if not candidates and focus_terms:
                abstained = True
                abstention_reason = "insufficient_evidence: no lines matched enumeration criteria"
                bundle_confidence = 0.0

        elif mode == NavigatorTaskMode.GLOBAL_AUDIT:
            analyzer = CollectionConflictAnalyzer()
            _claims, classified = analyzer.analyze_collection(
                store,
                tenant_id=tenant_id,
                project_id=project_id,
                collection_id=collection_id,
                authorized_project_ids=authorized_project_ids,
                as_of_date=as_of_date,
                include_superseded=include_superseded,
                hierarchical_index=hier,
                claim_store=claim_store,
                tolerance_policy=tolerance_policy,
                authorized_doc_ids=frozenset(allowed_doc_ids),
            )
            if authorized_doc_ids is not None:
                all_spans = [
                    sp
                    for did in allowed_doc_ids
                    for sp in store.list_document_spans(tenant_id, did)
                ]
            else:
                all_spans = store.list_collection_spans(
                    tenant_id,
                    project_id=project_id,
                    collection_id=collection_id,
                    authorized_project_ids=authorized_project_ids,
                    as_of_date=as_of_date,
                    include_superseded=include_superseded,
                )
            total_partitions = max(
                1, (len(all_spans) + max(1, partition_size) - 1) // max(1, partition_size)
            )
            partitions_scanned = total_partitions
            coverage_override = 1.0
            completeness_override = True

            # Determine if the audit query targets specific document IDs or topic focus terms
            audit_filter_terms = [
                ft
                for ft in focus_terms
                if ft not in {"policy", "policies", "standard", "standards", "numerical", "values"}
            ]
            best_by_span: dict[tuple[str, str], tuple[float, str]] = {}
            for cf in classified:
                classified_records.append(
                    {
                        "conflict_id": cf.conflict_id,
                        "conflict_class": cf.conflict_class.value,
                        "doc_a": cf.doc_a,
                        "doc_b": cf.doc_b,
                        "span_a": cf.span_a,
                        "span_b": cf.span_b,
                        "claim_a_text": cf.claim_a_text,
                        "claim_b_text": cf.claim_b_text,
                        "canonical_unit": cf.canonical_unit,
                        "value_a_canonical": list(cf.value_a_canonical),
                        "value_b_canonical": list(cf.value_b_canonical),
                        "lineage_explanation": cf.lineage_explanation,
                        "reasoning_path": [list(e) for e in cf.reasoning_path],
                        "requires_human_review": cf.requires_human_review,
                    }
                )
                audit_findings.append(
                    {
                        "kind": cf.conflict_class.value,
                        "conflict_id": cf.conflict_id,
                        "doc_a": cf.doc_a,
                        "doc_b": cf.doc_b,
                        "requires_human_review": cf.requires_human_review,
                        "explanation": cf.lineage_explanation,
                    }
                )
                if cf.reasoning_path:
                    graph_paths.append(list(cf.reasoning_path))
                if len(contradictions) < 256 and cf.conflict_class in (
                    ConflictClassification.GENUINE_CONTRADICTION,
                    ConflictClassification.STALE_REFERENCE_CONFLICT,
                    ConflictClassification.INDETERMINATE,
                ):
                    contradictions.append(
                        ContradictionLink(
                            claim_a_id=f"{cf.doc_a}:{cf.span_a}",
                            claim_b_id=f"{cf.doc_b}:{cf.span_b}",
                            span_a_id=cf.span_a,
                            span_b_id=cf.span_b,
                            canonical_key=(cf.canonical_unit, cf.conflict_class.value),
                            reason=cf.lineage_explanation,
                        )
                    )
                rel_bonus = 0.0
                if mentioned_set:
                    if (
                        len(mentioned_set) >= 2
                        and cf.doc_a in mentioned_set
                        and cf.doc_b in mentioned_set
                    ):
                        rel_bonus += 2.0
                    elif cf.doc_a in mentioned_set or cf.doc_b in mentioned_set:
                        rel_bonus += 1.0
                if audit_filter_terms:
                    cf_hay = (f"{cf.doc_a} {cf.doc_b} {cf.claim_a_text} {cf.claim_b_text}").lower()
                    term_hits = sum(1 for ft in audit_filter_terms if ft in cf_hay)
                    rel_bonus += 0.5 * term_hits

                base_cf_score = (2.0 if cf.requires_human_review else 1.2) + rel_bonus
                reason_tag = f"classified:{cf.conflict_class.value}"
                for sid, did in ((cf.span_a, cf.doc_a), (cf.span_b, cf.doc_b)):
                    side_score = base_cf_score
                    m_side = manifest_by_id.get(did)
                    if (
                        cf.conflict_class == ConflictClassification.SCOPED_DIFFERENCE
                        and m_side is not None
                        and m_side.approval_status == ApprovalStatus.SUPERSEDED
                        and did not in mentioned_set
                    ):
                        side_score *= 0.5
                    span_key = (did, sid)
                    prev = best_by_span.get(span_key)
                    if prev is None or side_score > prev[0]:
                        best_by_span[span_key] = (side_score, reason_tag)

            if best_by_span:
                top_cf_score = max(sc for sc, _ in best_by_span.values())
                min_keep = top_cf_score * 0.75 if top_cf_score > 2.2 else -1.0
                filtered_spans = [
                    (sc, did, sid, reason_tag)
                    for (did, sid), (sc, reason_tag) in best_by_span.items()
                    if sc >= min_keep
                ]
                filtered_spans.sort(key=lambda item: (-item[0], item[1], item[2]))
                hydration_cap = max(max_items * 3, 48)
                for sc, did, sid, reason_tag in filtered_spans[:hydration_cap]:
                    sp = store.get_span(tenant_id, sid)
                    if sp is not None:
                        candidates.append(
                            CandidateSpan(
                                span_id=sid,
                                tenant_id=tenant_id,
                                doc_id=did,
                                ordinal=sp.ordinal,
                                score=sc,
                                section_path=sp.section_path,
                                retrieval_mode="global_audit",
                                reasons=(reason_tag,),
                            )
                        )
                bundle_confidence = 0.95
            elif h_idx is not None and query.strip():
                fallback_hits = [
                    CandidateSpan.from_search_hit(hit, retrieval_mode="hybrid")
                    for hit in h_idx.query(
                        tenant_id=tenant_id,
                        query_text=query,
                        top_k=top_k,
                        doc_ids=allowed_doc_ids,
                    )
                ]
                candidates = _prune_candidates(fallback_hits, apply_abstention=True)

        bundle = EvidenceBundleBuilder.build(
            store,
            candidates,
            tenant_id=tenant_id,
            doc_id=scope_doc_id,
            query=query,
            task_mode=mode,
            max_bundle_tokens=max_bundle_tokens,
            max_items=max_items,
            verify_hashes=verify_hashes,
            contradictions=contradictions,
            graph_paths=graph_paths,
            enumerated_records=enumerated,
            audit_findings=audit_findings,
            partitions_scanned=partitions_scanned,
            total_partitions=total_partitions,
            coverage_score=coverage_override,
            completeness_satisfied=completeness_override,
            abstained=abstained,
            abstention_reason=abstention_reason,
            confidence=bundle_confidence,
            extra_provenance={
                "project_id": project_id,
                "collection_id": collection_id,
                "as_of_date": as_of_date,
                "allowed_doc_ids": allowed_doc_ids,
                "classified_conflicts": classified_records,
            },
        )
        return bundle, budget_exhausted

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        t0 = time.perf_counter()
        params = problem.param_dict
        store, h_idx, hier = self._resolve_substrates(params)
        if store is None:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                confidence=0.0,
                operator_id=self.operator_id,
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.perf_counter() - t0) * 1000.0,
                    operators_invoked=1,
                ),
                metadata={"reason": "No ISpanStore attached to ContextNavigatorOperator"},
            )

        tenant_id = str(params.get("tenant_id") or context.scope.tenant_id or "default")
        doc_id = str(params.get("doc_id") or "")
        query = str(params.get("query") or params.get("corpus_query") or problem.description or "")
        mode = self._parse_mode(params.get("navigator_mode", params.get("task_mode")))
        max_hops = min(int(params.get("max_hops", 3)), max(1, context.budget.operator_depth))
        budget_tokens = int(params.get("max_bundle_tokens", 4096))
        if context.budget.memory_bytes > 0:
            budget_tokens = min(budget_tokens, max(256, context.budget.memory_bytes // 4))

        bundle, budget_exhausted = self.navigate(
            tenant_id=tenant_id,
            doc_id=doc_id,
            query=query,
            mode=mode,
            span_store=store,
            hybrid_index=h_idx,
            hierarchical_index=hier,
            top_k=int(params.get("top_k", 8)),
            max_hops=max_hops,
            max_bundle_tokens=budget_tokens,
            max_items=int(params.get("max_items", 16)),
            partition_size=int(params.get("partition_size", 32)),
            seed_symbols=tuple(params.get("seed_symbols", ())),
            seed_span_ids=tuple(params.get("seed_span_ids", ())),
            relation_filter=params.get("relation_filter"),
            enum_pattern=params.get("enum_pattern"),
            enum_predicate=params.get("enum_predicate"),
            agg_pattern=params.get("agg_pattern"),
            agg_map_fn=params.get("agg_map_fn"),
            audit_rules=tuple(params.get("audit_rules", ())),
            verify_hashes=bool(params.get("verify_hashes", True)),
            compute_budget_ms=int(params.get("compute_budget_ms", context.budget.compute_ms)),
        )

        existing_ids = context.graph_view.all_node_ids()
        tx_ops = bundle.to_transaction_operations(existing_node_ids=existing_ids)
        ev_refs = [f"ev_{it.span_id}" for it in bundle.items]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        status = (
            ResultStatus.BUDGET_EXCEEDED
            if budget_exhausted
            else (ResultStatus.SUCCESS if bundle.completeness_satisfied else ResultStatus.PARTIAL)
        )
        confidence = (
            max(0.1, min(0.99, 0.4 + 0.59 * bundle.coverage_score))
            if bundle.items
            or bundle.enumerated_records
            or bundle.aggregated_metrics
            or bundle.contradictions
            else 0.0
        )
        if status == ResultStatus.SUCCESS and not (
            bundle.items
            or bundle.enumerated_records
            or bundle.aggregated_metrics
            or bundle.contradictions
        ):
            status = ResultStatus.NO_RESULT

        return CognitiveResult(
            status=status,
            confidence=confidence,
            conclusions={
                "bundle": bundle,
                "task_mode": mode.value,
                "coverage_score": bundle.coverage_score,
                "completeness_satisfied": bundle.completeness_satisfied,
                "enumerated_count": len(bundle.enumerated_records),
                "aggregated_metrics": bundle.aggregated_metrics,
                "contradiction_count": len(bundle.contradictions),
                "graph_path_count": len(bundle.graph_paths),
                "brief": bundle.render_compact_brief(max_chars=2048),
            },
            evidence_refs=ev_refs,
            proposed_transitions=tx_ops,
            provenance_chains=[
                ProvenanceChain(
                    conclusion=f"context_navigator:{mode.value}",
                    evidence_node_ids=ev_refs,
                    input_node_ids=list(problem.focus_node_ids),
                    operator_id=self.operator_id,
                    reasoning_steps=[
                        f"mode={mode.value}",
                        f"partitions={bundle.partitions_scanned}/{bundle.total_partitions}",
                        f"selected_spans={len(bundle.items)}",
                        f"coverage={bundle.coverage_score:.3f}",
                    ],
                    confidence=confidence,
                )
            ],
            operator_id=self.operator_id,
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                operators_invoked=1,
                simulation_steps_used=0,
                nodes_read=bundle.partitions_scanned or len(bundle.items),
                edges_read=sum(len(p) for p in bundle.graph_paths),
            ),
            metadata={
                "bundle_id": bundle.bundle_id,
                "total_tokens_in_bundle": bundle.total_tokens,
                "budget_max_tokens": bundle.budget_max_tokens,
                "budget_exhausted": budget_exhausted,
            },
        )
