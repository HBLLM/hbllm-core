"""Autonomous Epistemic Curiosity Controller for HCIR.

Closes the knowledge-gap loop without any LLM dependency:
  1. Detects high epistemic uncertainty (e.g., unknown concept / missing causal chain).
  2. Dispatches governed ``web.search`` (and optional ``web.fetch``) through
     ``CapabilityResolver`` so all SSRF and sandbox policies remain enforced.
  3. Commits newly discovered facts/summaries transactionally into
     ``TieredWorkspace.persistent`` with explicit source provenance.
  4. Re-synthesizes the answer from the freshly updated persistent graph.

Invariants:
  - Zero LLM dependency.
  - All external network access goes strictly through governed ``CapabilityResolver``.
  - Bounded session deduplication prevents infinite research loops.
  - All state mutations route transactionally via ``commit_operations()``.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.graph import BeliefNode, ConceptNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import EpistemicModality, Provenance, ReliabilitySource

logger = logging.getLogger(__name__)


@dataclass
class CuriosityResult:
    """Outcome of an autonomous epistemic curiosity research cycle."""

    researched: bool = False
    concept: str = ""
    propositions_ingested: int = 0
    sources: list[str] = field(default_factory=list)
    summary: str = ""
    error: str = ""
    disposition: str = "unknown"


class EpistemicCuriosityController:
    """Uncertainty-gated autonomous research loop using governed web capabilities."""

    def __init__(
        self,
        capability_resolver: Any,
        tiered_workspace: Any | None = None,
        *,
        uncertainty_threshold: float = 0.75,
        max_session_queries: int = 64,
        fetch_top_result: bool = True,
        grant: Any | None = None,
        neuromodulation: Any | None = None,
        tenant_id: str = "default",
        principal_id: str | None = None,
        allow_network: bool = True,
    ) -> None:
        self._resolver = capability_resolver
        self._tiered_workspace = tiered_workspace
        self._uncertainty_threshold = uncertainty_threshold
        self._max_session_queries = max(0, int(max_session_queries))
        self._session_query_count: int = 0
        self._fetch_top_result = fetch_top_result
        self._grant = grant
        self._neuromodulation = neuromodulation
        if tenant_id == "default" and tiered_workspace is not None:
            tw_tenant = str(getattr(tiered_workspace, "tenant_id", "") or "").strip()
            self._tenant_id = tw_tenant or tenant_id
        else:
            self._tenant_id = tenant_id
        self._principal_id = principal_id
        self._allow_network = bool(allow_network)
        self._recent_queries: deque[str] = deque(maxlen=max(1, self._max_session_queries))

    @property
    def session_query_count(self) -> int:
        return self._session_query_count

    def should_research(self, concept: str, uncertainty: float = 1.0) -> bool:
        """Return True if epistemic uncertainty and hard session quota justify lookup."""
        clean = concept.strip().lower()
        if not clean or len(clean) < 2:
            return False
        if not math.isfinite(float(uncertainty)):
            return False
        if self._session_query_count >= self._max_session_queries:
            return False
        threshold = self._uncertainty_threshold
        if self._neuromodulation is not None:
            attention = float(self._neuromodulation.get_attention_factor())
            threshold = min(0.95, max(0.25, threshold / max(0.5, attention)))
        if float(uncertainty) < threshold:
            return False
        if clean in self._recent_queries:
            return False
        if self._resolver is None or not self._resolver.has_capability("web.search"):
            return False
        return True

    async def research_concept(
        self,
        concept: str,
        *,
        query_mode: str = "definition",
        uncertainty: float = 1.0,
        read_only: bool = False,
        tenant_id: str | None = None,
        principal_id: str | None = None,
    ) -> CuriosityResult:
        """Execute a governed web search (+ optional fetch) and ingest findings."""
        import os

        clean = concept.strip().lower()
        if read_only:
            return CuriosityResult(
                researched=False,
                concept=clean,
                error="read_only_curiosity_denied",
                disposition="denied_read_only",
            )
        offline_env = os.environ.get("HBLLM_OFFLINE_MODE", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if not self._allow_network or offline_env:
            return CuriosityResult(
                researched=False,
                concept=clean,
                error="network_disabled",
                disposition="denied_offline",
            )
        if self._session_query_count >= self._max_session_queries:
            return CuriosityResult(
                researched=False,
                concept=clean,
                error="session_query_quota_exhausted",
                disposition="quota_exhausted",
            )
        if not self.should_research(clean, uncertainty=uncertainty):
            return CuriosityResult(researched=False, concept=clean, disposition="deferred")

        eff_tenant = tenant_id or self._tenant_id
        eff_principal = principal_id if principal_id is not None else self._principal_id

        self._recent_queries.append(clean)
        self._session_query_count += 1

        search_query = clean
        if query_mode == "why":
            search_query = f"cause of {clean}"
        elif query_mode == "how":
            search_query = f"how {clean} works"

        try:
            search_res = await self._resolver.resolve_and_execute(
                "web.search",
                {"query": search_query, "limit": 3, "auto_ingest": True},
            )
        except Exception as exc:
            logger.warning("EpistemicCuriosity: web.search failed for '%s': %s", clean, exc)
            if self._neuromodulation is not None:
                self._neuromodulation.signal_novelty(0.6)
            return CuriosityResult(researched=False, concept=clean, error=str(exc))

        if not isinstance(search_res, dict) or not search_res.get("ok"):
            err = (
                search_res.get("error", "search failed")
                if isinstance(search_res, dict)
                else "invalid search result"
            )
            if self._neuromodulation is not None:
                self._neuromodulation.signal_novelty(0.6)
            return CuriosityResult(researched=False, concept=clean, error=str(err))

        total_ingested = int(search_res.get("propositions_ingested", 0))
        results = search_res.get("results", []) or []
        sources: list[str] = []
        snippets: list[str] = []

        for item in results[:3]:
            if isinstance(item, dict):
                url = str(item.get("url", "")).strip()
                snippet = str(item.get("snippet", "")).strip()
                if url:
                    sources.append(url)
                if snippet:
                    snippets.append(snippet)

        # Optionally fetch the top result for deeper proposition extraction
        fetched_summary = ""
        if (
            self._fetch_top_result
            and sources
            and self._resolver.has_capability("web.fetch")
            and total_ingested == 0
        ):
            try:
                fetch_res = await self._resolver.resolve_and_execute(
                    "web.fetch",
                    {"url": sources[0], "auto_ingest": True},
                )
                if isinstance(fetch_res, dict) and fetch_res.get("ok"):
                    total_ingested += int(fetch_res.get("propositions_ingested", 0))
                    fetched_summary = str(fetch_res.get("content", "")).strip()
            except Exception as exc:
                logger.debug("EpistemicCuriosity: web.fetch skipped for %s: %s", sources[0], exc)

        lead_snippet = snippets[0] if snippets else fetched_summary[:400]

        # If structured triple extraction yielded 0 propositions, still ground the
        # retrieved lead snippet as a provenance-backed BeliefNode & ConceptNode
        if total_ingested == 0 and lead_snippet:
            stored = self._commit_summary_belief(
                clean,
                lead_snippet,
                sources[0] if sources else "web.search",
                tenant_id=eff_tenant,
                principal_id=eff_principal,
            )
            if stored:
                total_ingested = 1

        # ADLI-014: Ingestion of unverified web snippets is testimony, NOT verified learning reward.
        if self._neuromodulation is not None:
            if total_ingested > 0:
                self._neuromodulation.signal_attention_focus(0.6)
            else:
                self._neuromodulation.signal_novelty(0.6)

        return CuriosityResult(
            researched=True,
            concept=clean,
            propositions_ingested=total_ingested,
            sources=sources,
            summary=lead_snippet,
            disposition="ingested_testimony" if total_ingested > 0 else "no_evidence_found",
        )

    def _commit_summary_belief(
        self,
        concept: str,
        snippet: str,
        source_url: str,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
    ) -> bool:
        """Transactionally store a scoped, provenance-backed testimony belief and verify commit ack."""
        if self._tiered_workspace is None:
            return False

        workspace = getattr(self._tiered_workspace, "persistent", None) or self._tiered_workspace
        if not hasattr(workspace, "commit_operations"):
            return False

        grant = self._grant or getattr(workspace, "system_grant", None)
        import hashlib as _hashlib

        from hbllm.hcir.types import Scope

        eff_tenant = tenant_id or self._tenant_id
        eff_principal = principal_id if principal_id is not None else self._principal_id
        node_scope = Scope(tenant_id=eff_tenant)
        extra_props: dict[str, Any] = {}
        if eff_principal:
            extra_props["owner_principal_id"] = eff_principal

        url_digest = _hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:12]
        content_digest = _hashlib.sha256(snippet.strip().encode("utf-8")).hexdigest()[:12]
        slug = concept.replace(" ", "_")
        cid = f"web_concept_{slug}"
        prov = Provenance(
            created_by="epistemic_curiosity",
            source_type=ReliabilitySource.REPORTED.value,
            epistemic_modality=EpistemicModality.EXTERNAL_DATA,
            non_executable=True,
            reason=f"Reported external snippet from {source_url}",
        )
        # Preserve existing canonical ConceptNode definition instead of overwriting across sources (R23).
        ops: list[TransactionOperation] = []
        ws_graph = getattr(workspace, "graph", None)
        if ws_graph is None or ws_graph.get_node(cid) is None:
            cnode = ConceptNode(
                id=cid,
                label=concept,
                definition=snippet[:300],
                domain="web_curiosity",
                scope=node_scope,
                provenance=prov,
                tags=["web_curiosity", "autonomous_research", "unverified_testimony"],
                properties=dict(extra_props),
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=cnode.id,
                    node_data=cnode.model_dump(),
                )
            )
        # Source+content-digest-keyed belief ID preserves distinct versions of the same URL (R23 / AGKI-006).
        belief = BeliefNode(
            id=f"web_curiosity_belief_{slug}_{url_digest}_{content_digest}",
            claim=f"{concept}: {snippet[:260]}",
            statement=f"{concept}: {snippet[:260]}",
            confidence=0.45,
            scope=node_scope,
            provenance=prov,
            tags=["web_curiosity", "autonomous_research", "unverified_testimony", source_url],
            properties={
                "source_uri": source_url,
                "source_lineage": url_digest,
                "source_digest": url_digest,
                "content_digest": content_digest,
                "concept": concept,
                "verified_evidence": False,
                "evidence_role": "unverified_testimony",
                **extra_props,
            },
        )
        ops.append(
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=belief.id,
                node_data=belief.model_dump(),
            )
        )
        try:
            tx = workspace.commit_operations(
                ops, author="epistemic_curiosity", grant=grant, tenant_id=eff_tenant
            )
            return tx is not None and getattr(tx, "is_committed", None) is True
        except Exception as exc:
            logger.warning("EpistemicCuriosity: failed to commit summary belief: %s", exc)
            return False

    def retract_testimony(
        self, concept: str, source_url: str, *, tenant_id: str | None = None
    ) -> int:
        """Retract unverified testimony beliefs matching *(concept, source_url)* within tenant."""
        if self._tiered_workspace is None:
            return 0
        workspace = getattr(self._tiered_workspace, "persistent", None) or self._tiered_workspace
        ws_graph = getattr(workspace, "graph", None)
        if ws_graph is None or not hasattr(workspace, "commit_operations"):
            return 0
        eff_tenant = tenant_id or self._tenant_id
        clean = concept.strip().lower()
        ops: list[TransactionOperation] = []
        for node in list(ws_graph.all_nodes()):
            if getattr(getattr(node, "scope", None), "tenant_id", None) != eff_tenant:
                continue
            props = getattr(node, "properties", None) or {}
            if (
                props.get("evidence_role") == "unverified_testimony"
                and props.get("concept") == clean
                and props.get("source_uri") == source_url
            ):
                ops.append(TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=node.id))
        if not ops:
            return 0
        tx = workspace.commit_operations(
            ops, author="epistemic_curiosity", grant=self._grant, tenant_id=eff_tenant
        )
        return len(ops) if tx is not None and getattr(tx, "is_committed", None) is True else 0

    def reset_session(self) -> None:
        """Clear session deduplication cache and query counter."""
        self._recent_queries.clear()
        self._session_query_count = 0
