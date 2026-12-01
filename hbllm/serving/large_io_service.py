"""Serving coordinator routing large inputs & outputs natively through P0–P3 HCIR.

Operates cleanly in both ``no_llm`` deterministic mode (default, 0 LLM tokens)
and ``bounded_llm`` mode (when an optional ``CognitionProvider`` such as
``plugins.llm_scaffold.BoundedLLMTransducerProvider`` is attached via dependency injection).
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

from hbllm.hcir.memory.hierarchical_index import CandidateClaimExtractor, HierarchicalCorpusIndex
from hbllm.hcir.planning.contract_registry import ContractRegistry
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    CompiledArtifactResult,
    OutputCompiler,
    UnitSynthesizer,
    stream_serialize,
)
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.stores.hybrid_span_index import HybridSpanIndex
from hbllm.hcir.stores.span_store import (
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


class LargeIOService:
    """Unified out-of-core large-I/O pipeline coordinator for serving endpoints."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        cognition_provider: CognitionProvider | None = None,
        unit_synthesizer: UnitSynthesizer | None = None,
        candidate_extractor: CandidateClaimExtractor | None = None,
        auto_threshold_chars: int = 32_000,
    ) -> None:
        self.span_store: ISpanStore = (
            SQLiteSpanStore(db_path) if db_path is not None else InMemorySpanStore()
        )
        self.hybrid_index = HybridSpanIndex(use_native=True)
        self.hierarchical_index = HierarchicalCorpusIndex(use_native_graph=True)
        self.navigator = ContextNavigatorOperator(
            span_store=self.span_store,
            hybrid_index=self.hybrid_index,
            hierarchical_index=self.hierarchical_index,
        )
        self._cognition_provider = cognition_provider
        self._unit_synthesizer = unit_synthesizer
        self._candidate_extractor = candidate_extractor
        self.auto_threshold_chars = max(1024, int(auto_threshold_chars))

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
    ) -> dict[str, Any]:
        """Stream input into P0 VerbatimSpanStore + HybridSpanIndex + P1 HierarchicalCorpusIndex."""
        # Reset existing doc index entries deterministically on re-ingest
        self.hybrid_index.remove_document(tenant_id, doc_id)
        self.hierarchical_index.remove_document(tenant_id, doc_id)
        self.span_store.delete_document(tenant_id, doc_id)

        if isinstance(content, (str, bytes)):
            manifest = ingest_text(
                self.span_store,
                content,
                tenant_id=tenant_id,
                doc_id=doc_id,
                target_span_bytes=target_span_bytes,
                min_span_bytes=min_span_bytes,
                overlap_bytes=overlap_bytes,
                workspace=workspace,
                hybrid_index=self.hybrid_index,
            )
        else:
            manifest = ingest_stream(
                self.span_store,
                content,
                tenant_id=tenant_id,
                doc_id=doc_id,
                target_span_bytes=target_span_bytes,
                min_span_bytes=min_span_bytes,
                overlap_bytes=overlap_bytes,
                workspace=workspace,
                hybrid_index=self.hybrid_index,
            )

        ext = candidate_extractor if candidate_extractor is not None else self._candidate_extractor
        cmap = self.hierarchical_index.build_from_span_store(
            self.span_store,
            tenant_id=tenant_id,
            doc_id=doc_id,
            workspace=workspace,
            max_spans_per_section=max_spans_per_section,
            min_spans_per_section=max(1, min(4, max_spans_per_section // 2)),
            candidate_extractor=ext,
            use_discourse_propositions=manifest.span_count <= 200,
        )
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
        use_transducer: bool = True,
    ) -> dict[str, Any]:
        """Navigate *doc_id* via P2 ContextNavigatorOperator and optionally realize via provider."""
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
        mode: NavigatorTaskMode | str = NavigatorTaskMode.LOCAL,
        use_transducer: bool = True,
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

        resolved_doc_id = doc_id or (
            f"turn_{session_id}_{hashlib.sha256(text[:2048].encode('utf-8', errors='replace')).hexdigest()[:10]}"
        )
        ingest_info = self.ingest_document(
            tenant_id=tenant_id,
            doc_id=resolved_doc_id,
            content=body,
        )
        query_res = await self.query_document(
            tenant_id=tenant_id,
            doc_id=resolved_doc_id,
            query=query,
            mode=mode,
            use_transducer=use_transducer,
        )
        query_res["ingest"] = ingest_info
        return query_res

    def compile_blueprint(
        self,
        blueprint: ArtifactBlueprint,
        *,
        contract_registry: ContractRegistry | None = None,
        workspace: Any | None = None,
        use_transducer: bool = False,
        keep_in_memory: bool = True,
    ) -> CompiledArtifactResult:
        """Execute Phase P3 verified DAG compilation with optional bounded synthesizer."""
        synth = (
            self._unit_synthesizer
            if (use_transducer and self._unit_synthesizer is not None)
            else None
        )
        compiler = OutputCompiler(
            contract_registry=contract_registry,
            synthesizer=synth,
            max_workers=4,
            max_repairs_per_unit=2,
        )
        return compiler.compile_blueprint(
            blueprint,
            workspace=workspace,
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
