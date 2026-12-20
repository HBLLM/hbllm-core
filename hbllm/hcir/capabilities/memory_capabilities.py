"""Memory capability executors — governed HCIR-native memory operations.

Executors for memory.store, memory.recall, memory.forget, and knowledge.ingest
capabilities. All state mutations route through TieredWorkspace/HCIRMemoryBackend
via TransactionManager (State Ownership Invariant).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

MEMORY_CAPABILITIES: tuple[str, ...] = (
    "memory.store",
    "memory.recall",
    "memory.forget",
    "knowledge.ingest",
    "knowledge.explain",
    "knowledge.explain_why",
    "knowledge.explain_how",
    "discourse.compose",
)


class MemoryCapabilityExecutor:
    """Governed executor for HCIR-native memory operations.

    Uses ``HCIRMemoryBackend`` for all persistent storage to maintain
    the State Ownership Invariant (all mutations via TransactionManager).
    """

    def __init__(
        self,
        default_capability: str,
        tiered_workspace: Any | None = None,
        memory_backend: Any | None = None,
        ontology_store: Any | None = None,
        curiosity_controller: Any | None = None,
        span_store: Any | None = None,
        hybrid_span_index: Any | None = None,
    ) -> None:
        self._default_capability = default_capability
        self._tiered_workspace = tiered_workspace
        self._memory_backend = memory_backend
        self._ontology_store = ontology_store
        self._curiosity_controller = curiosity_controller
        self._span_store = span_store
        self._hybrid_span_index = hybrid_span_index
        self._explainer: Any | None = None

    @property
    def is_available(self) -> bool:
        return (
            self._memory_backend is not None
            or self._tiered_workspace is not None
            or self._ontology_store is not None
            or self._span_store is not None
        )

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability", self._default_capability))

        if cap == "memory.store":
            return await self._exec_memory_store(params)
        if cap == "memory.recall":
            return await self._exec_memory_recall(params)
        if cap == "memory.forget":
            return await self._exec_memory_forget(params)
        if cap == "knowledge.ingest":
            return await self._exec_knowledge_ingest(params)
        if cap == "knowledge.explain":
            return await self._exec_knowledge_explain(params)
        if cap == "knowledge.explain_why":
            return await self._exec_knowledge_explain_why(params)
        if cap == "knowledge.explain_how":
            return await self._exec_knowledge_explain_how(params)
        if cap == "discourse.compose":
            return await self._exec_discourse_compose(params)
        return {"ok": False, "error": f"Unknown memory capability: {cap}"}

    async def _maybe_research_and_explain(
        self,
        concept: str,
        mode: str,
    ) -> tuple[str, dict[str, Any]]:
        """Run ConceptExplainer, invoking autonomous curiosity on knowledge gaps if enabled."""
        explainer = self._get_or_create_explainer()
        snapshot = explainer.gather_knowledge(concept)

        def _render(snap: Any) -> str:
            if mode == "why":
                return str(explainer.explain_why(concept, snapshot=snap))
            if mode == "how":
                return str(explainer.explain_how(concept, snapshot=snap))
            return str(explainer.synthesize_discourse(snap))

        needs_research = (
            (not snapshot.has_knowledge)
            if mode == "definition"
            else (
                (not snapshot.caused_by and not snapshot.causes)
                if mode == "why"
                else (not snapshot.requires and not snapshot.definition)
            )
        )

        meta: dict[str, Any] = {}
        if needs_research and self._curiosity_controller is not None:
            cur_res = await self._curiosity_controller.research_concept(
                concept, query_mode=mode, uncertainty=1.0
            )
            if cur_res.researched:
                meta["curiosity_researched"] = True
                meta["propositions_ingested"] = cur_res.propositions_ingested
                meta["sources"] = cur_res.sources
                # Re-gather from freshly ingested persistent memory
                snapshot = explainer.gather_knowledge(concept)
                text = _render(snapshot)
                if "do not have" in text.lower() and cur_res.summary:
                    text = cur_res.summary
                if cur_res.sources:
                    src_note = f"\n\n[Learned autonomously via web research ({cur_res.propositions_ingested} facts ingested); source: {cur_res.sources[0]}]"
                    text = f"{text}{src_note}"
                return text, meta

        return _render(snapshot), meta

    async def _exec_knowledge_explain_why(self, params: dict[str, Any]) -> dict[str, Any]:
        """Explain why a concept/phenomenon occurs via backwards causal traversal."""
        concept = str(params.get("content", params.get("target", ""))).strip()
        if not concept:
            return {"ok": False, "error": "knowledge.explain_why requires 'content' or 'target'"}

        text, meta = await self._maybe_research_and_explain(concept, mode="why")
        return {
            "ok": True,
            "action": "explained_why",
            "concept": concept,
            "content": text,
            **meta,
        }

    async def _exec_knowledge_explain_how(self, params: dict[str, Any]) -> dict[str, Any]:
        """Explain how a concept/mechanism operates via forward dependency traversal."""
        concept = str(params.get("content", params.get("target", ""))).strip()
        if not concept:
            return {"ok": False, "error": "knowledge.explain_how requires 'content' or 'target'"}

        text, meta = await self._maybe_research_and_explain(concept, mode="how")
        return {
            "ok": True,
            "action": "explained_how",
            "concept": concept,
            "content": text,
            **meta,
        }

    async def _exec_knowledge_explain(self, params: dict[str, Any]) -> dict[str, Any]:
        """Synthesize a structured multi-sentence discourse/explanation for a concept."""
        concept = str(params.get("content", params.get("target", ""))).strip()
        if not concept:
            return {"ok": False, "error": "knowledge.explain requires 'content' or 'target'"}

        text, meta = await self._maybe_research_and_explain(concept, mode="definition")
        return {
            "ok": True,
            "action": "explained",
            "concept": concept,
            "content": text,
            **meta,
        }

    async def _exec_discourse_compose(self, params: dict[str, Any]) -> dict[str, Any]:
        """Compose a grounded multi-sentence narrative, essay, or summary via DiscourseComposer."""
        from hbllm.hcir.capabilities.discourse_composer import (
            DiscourseComposer,
            _resolve_style_cues,
            extract_topic_and_style,
        )

        raw_text = str(params.get("raw_text", params.get("content", ""))).strip()
        patient = str(params.get("patient", "")).strip()
        destination = str(params.get("destination", "")).strip()
        theme = str(params.get("theme", "")).strip()
        topic, inferred_style = extract_topic_and_style(
            raw_text,
            patient=patient,
            destination=destination,
            theme=theme,
            style_cues=_resolve_style_cues(self._tiered_workspace),
        )
        style = str(params.get("style", "") or inferred_style).strip() or "expository"
        explicit_topic = str(params.get("topic", params.get("target", ""))).strip()
        final_topic = explicit_topic or topic
        if not final_topic:
            return {"ok": False, "error": "discourse.compose requires a topic"}

        tenant_id = str(
            params.get("tenant_id")
            or getattr(self._tiered_workspace, "tenant_id", None)
            or "default"
        )
        composer = DiscourseComposer(
            tiered_workspace=self._tiered_workspace,
            ontology_store=self._ontology_store,
            span_store=self._span_store,
            hybrid_span_index=self._hybrid_span_index,
        )
        res = composer.compose(
            topic=final_topic,
            style=style,
            tenant_id=tenant_id,
            raw_text=raw_text,
            output_format=params.get("output_format"),
            mode=params.get("mode"),
            audience=str(params.get("audience") or "general"),
            target_word_count=int(params["target_word_count"])
            if params.get("target_word_count") is not None
            else None,
            seed=int(params.get("seed", 42)),
        )
        res.setdefault("action", "composed")
        return res

    async def _exec_memory_store(self, params: dict[str, Any]) -> dict[str, Any]:
        """Store a concept or belief into persistent memory via HCIRMemoryBackend."""
        content = str(params.get("content", "")).strip()
        if not content:
            return {"ok": False, "error": "memory.store requires 'content'"}

        backend = self._get_or_create_backend()
        if backend is None:
            return {"ok": False, "error": "No memory backend available"}

        # Strip leading "that " if present (e.g. "Remember that X" → "X")
        claim = content
        if claim.lower().startswith("that "):
            claim = claim[5:]

        try:
            # Check for structural contradictions against existing persistent beliefs
            from hbllm.hcir.capabilities.belief_revision import BeliefConflictResolver
            from hbllm.hcir.graph import BeliefNode

            p_ws = (
                getattr(self._tiered_workspace, "persistent", None)
                if self._tiered_workspace is not None
                else getattr(backend, "_workspace", None)
            )
            p_graph = getattr(p_ws, "graph", None)
            confidence = float(params.get("confidence", 0.85))

            node_id = await backend.store_belief(
                claim=claim,
                belief_type="user_stated",
                evidence_sources=["user_dialogue"],
                confidence=confidence,
                owner_principal_id=str(params.get("principal_id", "") or ""),
            )

            conflicts_summary = ""
            contradiction_count = 0
            if p_graph is not None and p_ws is not None and hasattr(p_ws, "commit_operations"):
                probe_belief = BeliefNode(
                    id=node_id,
                    statement=claim,
                    confidence=confidence,
                )
                resolver = BeliefConflictResolver(ontology_store=self._ontology_store)
                rev_report = resolver.evaluate_belief(probe_belief, p_graph)
                if rev_report.has_conflicts:
                    contradiction_count = len(rev_report.conflicts)
                    grant = getattr(p_ws, "system_grant", None)
                    if rev_report.operations:
                        p_ws.commit_operations(
                            rev_report.operations,
                            author="belief_revision",
                            grant=grant,
                            tenant_id=getattr(backend, "tenant_id", None),
                        )
                    first_c = rev_report.conflicts[0]
                    conflicts_summary = (
                        f" (Note: detected contradiction with existing belief "
                        f"'{first_c.existing_statement}' — marked as {first_c.resolution}.)"
                    )

            logger.info("MemoryCapability: stored belief %s: %s", node_id, claim[:60])
            return {
                "ok": True,
                "action": "stored",
                "node_id": node_id,
                "contradictions_detected": contradiction_count,
                "content": f"I will remember that {claim}.{conflicts_summary}",
            }
        except Exception as exc:
            return {"ok": False, "error": f"Memory store failed: {exc}"}

    async def _exec_memory_recall(self, params: dict[str, Any]) -> dict[str, Any]:
        """Recall from persistent memory via HCIRMemoryBackend cross-memory search."""
        query = str(params.get("content", params.get("query", ""))).strip()
        if not query:
            return {"ok": False, "error": "memory.recall requires 'content' or 'query'"}

        backend = self._get_or_create_backend()
        if backend is None:
            return {"ok": False, "error": "No memory backend available"}

        try:
            results = await backend.search_across_memory_types(query, limit=10)
            if not results:
                # Also try without leading articles/prepositions ("the ", "a ", "an ", "about ", "for ")
                normalized = query.lower()
                for prefix in ("the ", "a ", "an ", "about ", "for "):
                    if normalized.startswith(prefix):
                        stripped = query[len(prefix) :].strip()
                        results = await backend.search_across_memory_types(stripped, limit=10)
                        if results:
                            break
            if results:
                content_parts = []
                for r in results[:5]:
                    mem_type = r.get("memory_type", "unknown")
                    text = r.get("content", "")
                    content_parts.append(f"[{mem_type}] {text}")
                return {
                    "ok": True,
                    "action": "recalled",
                    "matches": len(results),
                    "content": "\n".join(content_parts),
                    "results": results[:5],
                }
            # Fallback: check ontology store
            if self._ontology_store is not None:
                try:
                    entries = self._ontology_store.lookup(query)
                    for entry in entries:
                        if entry.definition:
                            return {
                                "ok": True,
                                "action": "recalled",
                                "matches": 1,
                                "content": (f"[ontology] {entry.lemma}: {entry.definition}"),
                                "results": [
                                    {
                                        "content": entry.definition,
                                        "memory_type": "ontology",
                                    }
                                ],
                            }
                except Exception as exc:
                    logger.debug("Ontology fallback lookup failed for query %r: %s", query, exc)
            return {
                "ok": True,
                "action": "recalled",
                "matches": 0,
                "content": f"I do not have any stored memories about '{query}'.",
            }
        except Exception as exc:
            return {"ok": False, "error": f"Memory recall failed: {exc}"}

    async def _exec_memory_forget(self, params: dict[str, Any]) -> dict[str, Any]:
        """Transactionally retract matching memory entries across HCIR workspace tiers."""
        content = str(params.get("content", params.get("query", ""))).strip()
        if not content:
            return {"ok": False, "error": "memory.forget requires 'content'"}

        backend = self._get_or_create_backend()
        if backend is None:
            return {"ok": False, "error": "No memory backend available"}

        try:
            results = await backend.search_across_memory_types(content, limit=25)
            if not results:
                normalized = content.lower()
                for prefix in ("the ", "a ", "an ", "about ", "for "):
                    if normalized.startswith(prefix):
                        stripped = content[len(prefix) :].strip()
                        results = await backend.search_across_memory_types(stripped, limit=25)
                        if results:
                            break
            if not results:
                return {
                    "ok": True,
                    "status": "not_found",
                    "action": "not_found",
                    "matches": 0,
                    "forgotten": 0,
                    "content": f"I have no memories matching '{content}' to forget.",
                }

            from hbllm.hcir.nodes import NodeLifecycle
            from hbllm.hcir.transactions import TransactionOp, TransactionOperation

            forgettable_types = {"belief", "episode", "evidence"}
            principal_id = str(params.get("principal_id", "") or "").strip()
            tenant_id = getattr(backend, "_resolve_tenant", lambda x: "default")(
                params.get("tenant_id")
            )
            # Never trust caller-supplied admin_override params for memory forget ACL checks
            admin_override = False

            def _is_owner_authorized(node_owner: str) -> bool:
                if admin_override:
                    return True
                if principal_id:
                    # Authenticated principals only own records explicitly bound to them (blank is shared/legacy)
                    return node_owner == principal_id
                # Local unauthenticated single-user sessions may forget unowned/local records, never principal-owned
                return node_owner in ("", "__local__")

            candidate_ids = {str(r["id"]) for r in results if r.get("id")}
            workspaces: list[Any] = []
            seen_ws: set[int] = set()
            if self._tiered_workspace is not None:
                for tier_name in ("persistent", "brain", "working_state"):
                    ws = getattr(self._tiered_workspace, tier_name, None)
                    if ws is not None and id(ws) not in seen_ws:
                        workspaces.append(ws)
                        seen_ws.add(id(ws))
            b_ws = backend._workspace_for(tenant_id) if hasattr(backend, "_workspace_for") else None
            if b_ws is not None and id(b_ws) not in seen_ws:
                workspaces.append(b_ws)

            saw_forbidden = False
            attempted_ws = 0
            failed_ws = 0
            removed_ids: set[str] = set()
            for ws in workspaces:
                g = getattr(ws, "graph", None)
                if g is None or not hasattr(ws, "commit_operations"):
                    continue
                ops: list[TransactionOperation] = []
                ws_target_ids: list[str] = []
                for nid in candidate_ids:
                    live = g.get_node(nid)
                    if live is None:
                        continue
                    live_lc = getattr(live, "lifecycle", None)
                    if live_lc in (NodeLifecycle.FORGOTTEN, NodeLifecycle.ARCHIVED):
                        continue
                    live_type = getattr(getattr(live, "node_type", None), "value", "")
                    if live_type not in forgettable_types:
                        saw_forbidden = True
                        continue
                    live_tenant = getattr(getattr(live, "scope", None), "tenant_id", "default")
                    if live_tenant != tenant_id:
                        saw_forbidden = True
                        continue
                    live_props = getattr(live, "properties", None) or {}
                    live_owner = str(live_props.get("owner_principal_id", "") or "").strip()
                    if not _is_owner_authorized(live_owner):
                        saw_forbidden = True
                        continue
                    tomb = live.model_copy(update={"lifecycle": NodeLifecycle.FORGOTTEN})
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=nid,
                            node_data=tomb.model_dump(),
                        )
                    )
                    ws_target_ids.append(nid)
                if not ops:
                    continue
                attempted_ws += 1
                grant = getattr(self._tiered_workspace, "system_grant", None) or getattr(
                    ws, "system_grant", None
                )
                try:
                    tx = ws.commit_operations(
                        ops,
                        author="memory_forget",
                        grant=grant,
                        tenant_id=getattr(ws, "tenant_id", None) or tenant_id,
                    )
                    committed = bool(getattr(tx, "is_committed", False))
                except Exception:
                    committed = False
                if committed:
                    removed_ids.update(ws_target_ids)
                else:
                    failed_ws += 1

            forgotten_count = len(removed_ids)
            if attempted_ws == 0:
                status = "forbidden" if saw_forbidden else "not_found"
                return {
                    "ok": False if saw_forbidden else True,
                    "status": status,
                    "action": status,
                    "matches": len(results),
                    "forgotten": 0,
                    "content": f"I cannot forget memories matching '{content}' ({status}).",
                }
            if failed_ws > 0:
                status = "partial" if forgotten_count > 0 else "commit_failed"
                return {
                    "ok": False,
                    "status": status,
                    "action": status,
                    "matches": len(results),
                    "forgotten": forgotten_count,
                    "forgotten_ids": sorted(removed_ids),
                    "content": f"Memory forget incomplete ({status}) for '{content}'.",
                }
            return {
                "ok": True,
                "status": "forgotten",
                "action": "forgotten",
                "matches": len(results),
                "forgotten": forgotten_count,
                "forgotten_ids": sorted(removed_ids),
                "content": (
                    f"Acknowledged. Forgotten {forgotten_count} matching memories for '{content}'."
                ),
            }
        except Exception as exc:
            return {"ok": False, "error": f"Memory forget failed: {exc}"}

    async def _exec_knowledge_ingest(self, params: dict[str, Any]) -> dict[str, Any]:
        """Ingest documents from a directory into persistent memory."""
        raw_path = str(params.get("path", "."))
        if not raw_path:
            return {"ok": False, "error": "knowledge.ingest requires 'path'"}

        allowed_root = Path(
            str(params.get("allowed_root") or getattr(self, "_ingest_root", None) or Path.cwd())
        ).resolve()
        target = Path(raw_path).resolve()
        try:
            target.relative_to(allowed_root)
        except ValueError:
            return {
                "ok": False,
                "error": f"Path escapes allowed ingest root: {raw_path}",
            }

        backend = self._get_or_create_backend()
        if backend is None:
            return {"ok": False, "error": "No memory backend available"}

        if not target.exists():
            return {"ok": False, "error": f"Path does not exist: {raw_path}"}

        # Collect text files
        files: list[Path] = []
        if target.is_file():
            files = [target]
        elif target.is_dir():
            for ext in ("*.txt", "*.md", "*.rst"):
                files.extend(target.rglob(ext))

        if not files:
            return {"ok": False, "error": f"No text files found in {raw_path}"}

        ingested = 0
        errors = 0
        for f in files[:50]:  # Limit to 50 files per ingest
            try:
                text = f.read_text(encoding="utf-8", errors="replace")[:8192]
                # Chunk into ~512 char segments
                chunks = [text[i : i + 512] for i in range(0, len(text), 512)]
                for chunk in chunks[:16]:  # Max 16 chunks per file
                    if chunk.strip():
                        await backend.store_belief(
                            claim=chunk.strip(),
                            belief_type="document_chunk",
                            evidence_sources=[str(f)],
                        )
                        ingested += 1
            except Exception as exc:
                logger.debug("knowledge.ingest: failed to ingest %s: %s", f, exc)
                errors += 1

        return {
            "ok": True,
            "action": "ingested",
            "files_processed": len(files[:50]),
            "chunks_stored": ingested,
            "errors": errors,
            "content": f"Ingested {ingested} chunks from {len(files[:50])} files.",
        }

    def _get_or_create_backend(self) -> Any | None:
        """Lazily create HCIRMemoryBackend if tiered_workspace is available."""
        if self._memory_backend is not None:
            return self._memory_backend
        if self._tiered_workspace is not None:
            from hbllm.hcir.adapters.hcir_memory_backend import HCIRMemoryBackend

            tenant = getattr(self._tiered_workspace, "tenant_id", None) or "hcir"
            self._memory_backend = HCIRMemoryBackend(
                tiered_workspace=self._tiered_workspace, tenant_id=tenant
            )
            return self._memory_backend
        return None

    def _get_or_create_explainer(self) -> Any:
        """Lazily create ConceptExplainer for structured multi-sentence discourse."""
        if self._explainer is None:
            from hbllm.hcir.capabilities.concept_explainer import ConceptExplainer

            self._explainer = ConceptExplainer(
                tiered_workspace=self._tiered_workspace,
                ontology_store=self._ontology_store,
            )
        return self._explainer
