"""
Cognitive Pipeline — the single entry point for all HBLLM inference.

Orchestrates the full flow:
  Router → Workspace → Domain Experts → Critic → Decision → Response

Used by FastAPI, MCP server, and CLI. Injects memory context, identity
persona, and curiosity goals before routing. Timeout/fallback at each stage.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineResult:
    """Result of a cognitive pipeline execution."""

    text: str
    correlation_id: str
    source_node: str = "hcir"
    confidence: float = 0.0
    tenant_id: str = "default"
    session_id: str = "default"
    latency_ms: float = 0.0
    stages_completed: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    error: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "correlation_id": self.correlation_id,
            "source_node": self.source_node,
            "confidence": self.confidence,
            "tenant_id": self.tenant_id,
            "session_id": self.session_id,
            "latency_ms": self.latency_ms,
            "stages_completed": self.stages_completed,
            "metadata": self.metadata,
            "error": self.error,
        }


from hbllm.network.bus import MessageBus, Subscription
from hbllm.network.messages import Message, MessageType
from hbllm.network.registry import ServiceRegistry
from hbllm.network.tracing import trace_span
from hbllm.serving.errors import sanitize_exception_message
from hbllm.utils.hardware import is_slow_cpu

logger = logging.getLogger(__name__)


def _default_total_timeout() -> float:
    import os

    default_val = 300.0 if is_slow_cpu() else 60.0
    return float(os.getenv("HBLLM_TOTAL_TIMEOUT", str(default_val)))


@dataclass
class PipelineConfig:
    """Configuration for the cognitive pipeline."""

    router_timeout: float = 15.0
    workspace_timeout: float = 30.0
    decision_timeout: float = 30.0
    total_timeout: float = field(default_factory=_default_total_timeout)
    max_context_tokens: int = 131072  # 128k context support via SWA + Cognitive RAG
    inject_memory: bool = True
    inject_identity: bool = True
    inject_curiosity: bool = True
    inject_context_fusion: bool = True
    auto_route_large_io: bool = True
    large_io_threshold_chars: int = 32_000


class CognitivePipeline:
    """
    Orchestrates the full HBLLM cognitive inference flow.

    This is the single, canonical entry point for all inference—used by
    the FastAPI server, MCP server, CLI, and integration tests.

    Flow:
    1. Pre-processing: inject memory context, identity, curiosity goals
    2. Routing: send to RouterNode for intent classification
    3. Workspace: blackboard aggregates thoughts from domain experts
    4. Critic: evaluates and scores proposals
    5. Decision: selects best approach and generates final response
    6. Post-processing: store in memory, update value signals

    Each stage has independent timeouts and graceful fallbacks.
    """

    def __init__(
        self,
        bus: MessageBus,
        registry: ServiceRegistry | None = None,
        config: PipelineConfig | None = None,
        large_io_service: Any | None = None,
    ) -> None:
        self.bus = bus
        self.registry = registry
        self.config = config or PipelineConfig()
        self._large_io_service = large_io_service
        self._response_futures: dict[str, asyncio.Future[Message]] = {}
        self._response_creation_times: dict[str, float] = {}
        self._subscriptions: list[Subscription] = []
        self._cleanup_task: asyncio.Task[None] | None = None

        # Context Fusion Engine
        self.context_fusion = getattr(self.config, "context_fusion", None)
        if self.context_fusion is None and getattr(self.config, "inject_context_fusion", True):
            try:
                from hbllm.hcir.reasoning.context_fusion import ContextFusionEngine

                self.context_fusion = ContextFusionEngine()
            except Exception as e:
                logger.debug("ContextFusionEngine init skipped: %s", e)

    async def start(self) -> None:
        """Subscribe to decision output and sensory output to capture final responses."""
        if self.registry:
            from hbllm.network.node import HealthStatus, NodeHealth, NodeInfo, NodeType

            node_info = NodeInfo(
                node_id="pipeline",
                node_type=NodeType.CORE,
                scopes=["admin", "episodic", "public"],
                capabilities=["pipeline"],
                description="Cognitive Pipeline Entry Point",
            )
            await self.registry.register(node_info)
            await self.registry.update_health(
                NodeHealth(node_id="pipeline", status=HealthStatus.HEALTHY)
            )

        self._subscriptions = [
            await self.bus.subscribe("decision.output", self._handle_decision_output),
            await self.bus.subscribe("sensory.output", self._handle_decision_output),
        ]
        self._cleanup_task = asyncio.create_task(self._cleanup_stale_futures())
        logger.info("CognitivePipeline started")

    async def stop(self) -> None:
        """Clean up subscriptions and pending futures."""
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

        if self._subscriptions:
            for sub in self._subscriptions:
                await self.bus.unsubscribe(sub)

        for future in self._response_futures.values():
            if not future.done():
                future.cancel()
        self._response_futures.clear()
        self._response_creation_times.clear()
        logger.info("CognitivePipeline stopped")

    async def _cleanup_stale_futures(self) -> None:
        """Periodically cancel futures that have been pending longer than total_timeout."""
        while True:
            try:
                await asyncio.sleep(30.0)
                import time

                now = time.monotonic()
                stale_ids = []
                for cid, fut in list(self._response_futures.items()):
                    if fut.done():
                        self._response_futures.pop(cid, None)
                        self._response_creation_times.pop(cid, None)
                    else:
                        created_at = self._response_creation_times.get(cid, now)
                        if now - created_at > self.config.total_timeout:
                            stale_ids.append(cid)

                for cid in stale_ids:
                    fut = self._response_futures.pop(cid) if cid in self._response_futures else None
                    self._response_creation_times.pop(cid, None)
                    if fut is not None and not fut.done():
                        fut.cancel()
                        logger.debug("Cleaned up stale future: %s", cid)
            except asyncio.CancelledError:
                break
            except Exception:
                logger.exception("Error in future cleanup task")

    async def _emit_thought(self, text: str, correlation_id: str, tenant_id: str) -> None:
        """Emit an internal thought to the bus for observability."""
        msg = Message(
            type=MessageType.EVENT,
            source_node_id="pipeline",
            topic="system.thought",
            tenant_id=tenant_id,
            payload={"text": text},
            correlation_id=correlation_id,
        )
        await self.bus.publish("system.thought", msg)
        logger.info("[Thought] %s", text)

    async def process(
        self,
        text: str,
        tenant_id: str = "default",
        session_id: str = "default",
        model_size: str = "125M",
        media: list[dict[str, Any]] | None = None,
    ) -> PipelineResult:
        """
        Process a query (optionally with media) through the full cognitive pipeline.
        """
        start_time = time.monotonic()
        correlation_id = str(uuid.uuid4())
        stages: list[str] = []
        model_size = model_size or "125M"

        with trace_span(
            "pipeline.process",
            {"correlation_id": correlation_id, "tenant_id": tenant_id, "session_id": session_id},
        ):
            try:
                # ── Stage 0: Out-of-core Large-I/O Auto-Routing (P0–P4) ──
                threshold = int(getattr(self.config, "large_io_threshold_chars", 32_000))
                if getattr(self.config, "auto_route_large_io", True) and len(text) >= threshold:
                    if self._large_io_service is None:
                        from hbllm.serving.large_io_service import LargeIOService

                        self._large_io_service = LargeIOService(auto_threshold_chars=threshold)
                    lio_res = await self._large_io_service.process_large_turn(
                        tenant_id=tenant_id,
                        text=text,
                        session_id=session_id,
                        use_transducer=getattr(self._large_io_service, "_cognition_provider", None)
                        is not None,
                    )
                    stages.extend(["large_io_ingest", "large_io_hierarchy", "large_io_navigate"])
                    latency_ms = (time.monotonic() - start_time) * 1000
                    return PipelineResult(
                        text=str(lio_res["answer"]),
                        correlation_id=correlation_id,
                        source_node="hcir-large-io",
                        confidence=float(lio_res["confidence"]),
                        tenant_id=tenant_id,
                        session_id=session_id,
                        latency_ms=latency_ms,
                        stages_completed=stages,
                        metadata={
                            "doc_id": lio_res["doc_id"],
                            "mode": lio_res["mode"],
                            "provider_used": lio_res["provider_used"],
                            "llm_tokens_used": lio_res["llm_tokens_used"],
                            "ingest": lio_res.get("ingest", {}),
                        },
                    )

                # ── Stage 1: Pre-processing (memory + identity injection) ──
                await self._emit_thought(
                    "Initializing cognitive pre-processing...", correlation_id, tenant_id
                )
                context = await self._pre_process(text, tenant_id, session_id, correlation_id)
                stages.append("pre_process")

                # ── Stage 1.5: Fast Path Check ──
                complexity = self._classify_complexity(text)
                if complexity == "trivial":
                    await self._emit_thought(
                        "Query is trivial, routing to fast path...", correlation_id, tenant_id
                    )
                    response = await self._fast_path(
                        text, context, tenant_id, session_id, correlation_id
                    )
                    stages.append("fast_path")
                    # Skip normal routing/workspace stages
                else:
                    # ── Stage 2: Route through cognitive pipeline ──
                    await self._emit_thought(
                        f"Routing task to specialized experts (media: {len(media) if media else 0} items)...",
                        correlation_id,
                        tenant_id,
                    )
                    response = await self._route_and_wait(
                        text=text,
                        context=context,
                        tenant_id=tenant_id,
                        session_id=session_id,
                        correlation_id=correlation_id,
                        model_size=model_size,
                        media=media,
                    )
                    stages.append("route")
                    stages.append("workspace")
                    stages.append("decision")

                # ── Stage 3: Post-processing (memory storage) ──
                await self._emit_thought(
                    "Consolidating interaction into long-term memory...", correlation_id, tenant_id
                )
                await self._post_process(text, response, tenant_id, session_id, correlation_id)
                stages.append("post_process")

                latency_ms = (time.monotonic() - start_time) * 1000

                return PipelineResult(
                    text=str(response.get("text", response.get("response", ""))),
                    correlation_id=correlation_id,
                    source_node=str(response.get("source_node", "decision")),
                    confidence=float(response.get("confidence", 0.0)),
                    tenant_id=tenant_id,
                    session_id=session_id,
                    latency_ms=latency_ms,
                    stages_completed=stages,
                    metadata=response,
                )

            except (TimeoutError, asyncio.TimeoutError):
                latency_ms = (time.monotonic() - start_time) * 1000
                logger.warning(
                    "Pipeline timed out after %.0fms for '%s...'",
                    latency_ms,
                    text[:30],
                )
                return PipelineResult(
                    text="I'm taking longer than expected to think about this. Please try again.",
                    correlation_id=correlation_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    latency_ms=latency_ms,
                    stages_completed=stages,
                    error=True,
                )
            except Exception as e:
                latency_ms = (time.monotonic() - start_time) * 1000
                logger.exception("Pipeline error: %s", e)
                safe_message = sanitize_exception_message(e)
                return PipelineResult(
                    text=safe_message,
                    correlation_id=correlation_id,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    latency_ms=latency_ms,
                    stages_completed=stages,
                    error=True,
                )

    async def _pre_process(
        self,
        text: str,
        tenant_id: str,
        session_id: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        """
        Gather context from memory, identity, and curiosity before routing.
        Each sub-query has its own timeout and fails gracefully.
        """
        context: dict[str, Any] = {}

        # Gather context from memory, identity, and curiosity concurrently
        async def _fetch_memory() -> list[Any]:
            if not self.config.inject_memory:
                return []
            try:
                mem_msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="pipeline",
                    topic="memory.search",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    payload={"query_text": text, "top_k": 20},
                )
                mem_resp = await asyncio.wait_for(
                    self.bus.request("memory.search", mem_msg, timeout=5.0),
                    timeout=5.0,
                )
                return mem_resp.payload.get("results", [])
            except (TimeoutError, asyncio.TimeoutError):
                logger.debug("Memory retrieval timed out, continuing without")
                return []
            except Exception:
                logger.warning("Memory retrieval failed, continuing without", exc_info=True)
                return []

        async def _fetch_identity() -> dict[str, Any]:
            if not self.config.inject_identity:
                return {}
            try:
                id_msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="pipeline",
                    topic="identity.query",
                    tenant_id=tenant_id,
                    payload={},
                )
                id_resp = await asyncio.wait_for(
                    self.bus.request("identity.query", id_msg, timeout=3.0),
                    timeout=3.0,
                )
                return id_resp.payload
            except (TimeoutError, asyncio.TimeoutError):
                return {}
            except Exception:
                logger.warning("Identity retrieval failed, continuing without", exc_info=True)
                return {}

        async def _fetch_curiosity() -> list[Any]:
            if not self.config.inject_curiosity:
                return []
            try:
                cur_msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="pipeline",
                    topic="curiosity.goals",
                    tenant_id=tenant_id,
                    payload={},
                )
                cur_resp = await asyncio.wait_for(
                    self.bus.request("curiosity.goals", cur_msg, timeout=3.0),
                    timeout=3.0,
                )
                return cur_resp.payload.get("goals", [])
            except (TimeoutError, asyncio.TimeoutError):
                return []
            except Exception:
                logger.warning(
                    "Curiosity goals retrieval failed, continuing without", exc_info=True
                )
                return []

        mem_results, id_results, cur_results = await asyncio.gather(
            _fetch_memory(),
            _fetch_identity(),
            _fetch_curiosity(),
        )
        context["memory"] = mem_results
        context["identity"] = id_results
        context["curiosity_goals"] = cur_results

        # Context Fusion: synthesize and priority-budget context
        if self.context_fusion is not None:
            try:
                extra = {}
                if context.get("memory"):
                    mem_strs = [
                        str(m.get("content", m))
                        for m in context["memory"]
                        if m and isinstance(m, dict)
                    ]
                    if mem_strs:
                        extra["episodic_memory"] = "\n".join(mem_strs)
                if context.get("identity"):
                    extra["self_model"] = str(context["identity"])
                if context.get("curiosity_goals"):
                    extra["active_goals"] = "\n".join([str(g) for g in context["curiosity_goals"]])

                fused = await self.context_fusion.fuse(
                    query=text,
                    tenant_id=tenant_id,
                    extra_context=extra,
                )
                context["fused_context"] = fused.to_system_prompt()
                context["fused_metadata"] = fused.to_dict()
            except Exception as e:
                logger.debug("Context fusion failed (non-critical): %s", e)

        return context

    async def _route_and_wait(
        self,
        text: str,
        context: dict[str, Any],
        tenant_id: str,
        session_id: str,
        correlation_id: str,
        model_size: str,
        media: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """
        Send query to the router and wait for the decision output.
        """
        # Create a future for the final decision output
        import time

        future: asyncio.Future[Message] = asyncio.get_running_loop().create_future()
        self._response_futures[correlation_id] = future
        self._response_creation_times[correlation_id] = time.monotonic()

        # Build prompt augmentation metadata so downstream execution nodes
        # (GenerationNode, BaseModule, LogicNode, ApiNode) receive
        # cognitive context rather than discarding it.
        metadata: dict[str, Any] = {}
        if context.get("fused_context"):
            metadata["augmented_prompt"] = (
                f"{context['fused_context']}\n\nUser: {text}\n\nAssistant:"
            )
        elif context.get("memory") or context.get("identity") or context.get("curiosity_goals"):
            parts: list[str] = []
            if context.get("memory"):
                mem_strs = [
                    str(m.get("content", m)) for m in context["memory"] if m and isinstance(m, dict)
                ]
                if mem_strs:
                    parts.append("Relevant Memory:\n" + "\n".join(mem_strs))
            if context.get("identity"):
                parts.append(f"Identity:\n{context['identity']}")
            if context.get("curiosity_goals"):
                parts.append("Goals:\n" + "\n".join([str(g) for g in context["curiosity_goals"]]))
            if parts:
                metadata["augmented_prompt"] = (
                    f"{chr(10).join(parts)}\n\nUser: {text}\n\nAssistant:"
                )

        # Build the router message with enriched context
        query_msg = Message(
            id=correlation_id,
            type=MessageType.QUERY,
            source_node_id="pipeline",
            topic="router.query",
            tenant_id=tenant_id,
            session_id=session_id,
            payload={
                "text": text,
                "model_size": model_size,
                "context": context,
                "media": media or [],
                "metadata": metadata,
            },
        )

        # Publish to router
        await self.bus.publish("router.query", query_msg)

        # Wait for decision output with total timeout
        try:
            response = await asyncio.wait_for(future, timeout=self.config.total_timeout)
            return response.payload
        finally:
            self._response_futures.pop(correlation_id, None)
            self._response_creation_times.pop(correlation_id, None)

    # Verbs that should never be routed to the fast path, even in short queries.
    _DANGEROUS_VERBS = {
        "delete",
        "remove",
        "execute",
        "run",
        "kill",
        "drop",
        "destroy",
        "erase",
        "wipe",
        "shutdown",
        "restart",
        "reset",
        "purge",
        "clear",
        "install",
        "uninstall",
        "deploy",
        "terminate",
        "format",
    }

    @staticmethod
    def _is_web_search_query(text: str) -> bool:
        """Detect live external information cues without legacy router imports."""
        lower = text.lower()
        return any(
            cue in lower
            for cue in (
                "search the web",
                "search online",
                "look up",
                "latest news",
                "current weather",
                "stock price",
                "today's",
            )
        )

    def _classify_complexity(self, text: str) -> str:
        """
        Heuristic check to see if a query is trivial enough to skip the full pipeline.
        """
        if not text:
            return "trivial"

        if self._is_web_search_query(text):
            return "complex"

        # Any explicit question mark → complex
        if "?" in text:
            return "complex"

        query_words = text.lower().split()

        # Safety check: queries containing dangerous action verbs are always
        # complex regardless of length (e.g. "Delete all my data" is 4 words
        # but must NOT be trivially fast-pathed).
        if self._DANGEROUS_VERBS.intersection(query_words):
            return "complex"

        # Question words at the start of a token → complex
        question_words = {"who", "what", "where", "when", "why", "how", "which"}
        if query_words and query_words[0] in question_words:
            return "complex"

        # Very short statements (e.g., "Hello", "Good morning", "Thanks")
        if len(query_words) < 6:
            return "trivial"

        return "complex"

    async def _fast_path(
        self,
        text: str,
        context: dict[str, Any],
        tenant_id: str,
        session_id: str,
        correlation_id: str,
    ) -> dict[str, Any]:
        """
        Execute a fast, direct LLM call bypassing the workspace and planners.
        """
        # We simulate the router's quick response here by asking the domain.general.query directly
        # or sending a direct sensory output if it's just a greeting.
        if text.lower().strip() in {"hello", "hi", "hey", "good morning", "good evening"}:
            return {
                "text": "Hello! How can I help you today?",
                "source_node": "fast_path",
                "confidence": 1.0,
            }

        metadata: dict[str, Any] = {}
        if context.get("fused_context"):
            metadata["augmented_prompt"] = (
                f"{context['fused_context']}\n\nUser: {text}\n\nAssistant:"
            )

        # If it's short but not a canned greeting, we ask the intuition engine directly
        query_msg = Message(
            id=correlation_id,
            type=MessageType.QUERY,
            source_node_id="pipeline",
            topic="domain.general.query",
            tenant_id=tenant_id,
            session_id=session_id,
            payload={
                "text": text,
                "context": context,
                "metadata": metadata,
            },
        )
        try:
            resp = await asyncio.wait_for(
                self.bus.request("domain.general.query", query_msg, timeout=3.0),
                timeout=3.0,
            )
            return {
                "text": str(resp.payload.get("text", "")),
                "source_node": "fast_path_llm",
                "confidence": 0.9,
            }
        except Exception:
            logger.warning("Fast-path LLM call failed, using fallback", exc_info=True)
            return {
                "text": "I'm here! What's on your mind?",
                "source_node": "fast_path_fallback",
                "confidence": 0.5,
            }

    async def _handle_decision_output(self, message: Message) -> None:
        """Capture decision output and resolve the corresponding future."""
        corr_id = message.correlation_id
        if corr_id and corr_id in self._response_futures:
            future = self._response_futures.get(corr_id)
            if future and not future.done():
                future.set_result(message)

    async def _post_process(
        self,
        query: str,
        response: dict[str, Any],
        tenant_id: str,
        session_id: str,
        correlation_id: str,
    ) -> None:
        """Store the interaction in memory (fire-and-forget)."""
        try:
            # 1. Store user query
            user_msg = Message(
                type=MessageType.EVENT,
                source_node_id="pipeline",
                topic="memory.store",
                tenant_id=tenant_id,
                session_id=session_id,
                payload={
                    "session_id": session_id,
                    "role": "user",
                    "content": query,
                    "correlation_id": correlation_id,
                },
            )
            await self.bus.publish("memory.store", user_msg)

            # 2. Store assistant response
            assistant_msg = Message(
                type=MessageType.EVENT,
                source_node_id="pipeline",
                topic="memory.store",
                tenant_id=tenant_id,
                session_id=session_id,
                payload={
                    "session_id": session_id,
                    "role": "assistant",
                    "content": response.get("text", response.get("response", "")),
                    "correlation_id": correlation_id,
                },
            )
            await self.bus.publish("memory.store", assistant_msg)
        except Exception:
            logger.exception("Post-process memory store failed")

    async def health(self) -> dict[str, Any]:
        """Pipeline health check."""
        node_count = 0
        if self.registry:
            all_nodes = await self.registry.discover(healthy_only=False)
            node_count = len(all_nodes)

        return {
            "status": "healthy",
            "bus_type": type(self.bus).__name__,
            "nodes": node_count,
            "config": {
                "total_timeout": self.config.total_timeout,
                "max_context_tokens": self.config.max_context_tokens,
            },
        }

    # ─── Multi-Modal Support ──────────────────────────────────────────────

    async def process_multimodal(
        self,
        text: str = "",
        images: list[bytes] | None = None,
        audio: bytes | None = None,
        tenant_id: str = "default",
        session_id: str = "default",
        model_size: str = "125M",
    ) -> PipelineResult:
        """
        Process a multi-modal query through the cognitive pipeline.

        Images are captioned via VisionNode, audio is transcribed via
        AudioInputNode. Results are injected as context before routing.

        Args:
            text: Optional text query
            images: Optional list of image bytes
            audio: Optional audio bytes
            tenant_id: Tenant for isolation
            session_id: Session continuity
            model_size: Model size hint

        Returns:
            PipelineResult with unified response.
        """
        context_parts: list[str] = []

        # Process images → captions
        if images:
            for i, img_bytes in enumerate(images):
                try:
                    caption_msg = Message(
                        type=MessageType.QUERY,
                        source_node_id="pipeline",
                        topic="vision.caption",
                        tenant_id=tenant_id,
                        payload={"image_data": img_bytes.hex(), "index": i},
                    )
                    resp = await asyncio.wait_for(
                        self.bus.request("vision.caption", caption_msg, timeout=10.0),
                        timeout=10.0,
                    )
                    caption = str(resp.payload.get("caption", ""))
                    if caption:
                        context_parts.append(f"[Image {i + 1}]: {caption}")
                except (TimeoutError, asyncio.TimeoutError):
                    context_parts.append(f"[Image {i + 1}]: (could not process)")
                except Exception:
                    logger.warning("Image %d caption failed", i + 1, exc_info=True)
                    context_parts.append(f"[Image {i + 1}]: (processing error)")

        # Process audio → transcript
        if audio:
            try:
                audio_msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="pipeline",
                    topic="audio.transcribe",
                    tenant_id=tenant_id,
                    payload={"audio_data": audio.hex()},
                )
                resp = await asyncio.wait_for(
                    self.bus.request("audio.transcribe", audio_msg, timeout=15.0),
                    timeout=15.0,
                )
                transcript = str(resp.payload.get("transcript", ""))
                if transcript:
                    context_parts.append(f"[Audio transcript]: {transcript}")
            except (TimeoutError, asyncio.TimeoutError):
                context_parts.append("[Audio]: (could not transcribe)")
            except Exception:
                logger.warning("Audio transcription failed", exc_info=True)
                context_parts.append("[Audio]: (transcription error)")

        # Combine text + multi-modal context
        combined = text
        if context_parts:
            modal_context = "\n".join(context_parts)
            combined = f"{modal_context}\n\n{text}" if text else modal_context

        return await self.process(
            text=combined,
            tenant_id=tenant_id,
            session_id=session_id,
            model_size=model_size,
        )
