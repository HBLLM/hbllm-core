"""Bounded Linguistic Transducer Plugin behind ``CognitionProvider`` (Phase P4).

Strictly optional & strictly outside ``hbllm/hcir/**``:
- Enforces ``max_context_tokens <= 16384`` so an LLM never acts as a 1M context store.
- Supports interchangeable OpenAI-compatible HTTP endpoints (vLLM, SGLang, llama.cpp,
  NVIDIA NIM, OpenAI API) as well as injectable offline callables for deterministic tests.
- Bridges cleanly to P1-C (`CandidateClaimExtractor`), P2/P4 (`BoundedEvidenceRealizer`),
  and P3 (`UnitSynthesizer`) while keeping the entire core 100% runnable without any LLM.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

from hbllm.hcir.memory.hierarchical_index import CandidateClaim
from hbllm.hcir.planning.output_compiler import (
    DeterministicArtifactSynthesizer,
    SynthesisContext,
)
from hbllm.hcir.reasoning.evidence_bundle import EvidenceBundle
from hbllm.hcir.stores.span_store import VerbatimSpan
from hbllm.runtime.providers.capability import ProviderCapability
from hbllm.runtime.providers.cognition import CognitionProvider, CognitionRequest, ThoughtResult

logger = logging.getLogger(__name__)

MAX_TRANSDUCER_CONTEXT_TOKENS = 16_384
_JSON_ARRAY_OR_OBJ_RE = re.compile(r"(\[.*\]|\{.*\})", re.DOTALL)

TransportCallable = Callable[[list[dict[str, str]], int, float], str]


def _estimate_tokens(text: str) -> int:
    return max(0, (len(text) + 3) // 4)


def _clamp_prompt_chars(text: str, max_tokens: int) -> str:
    cap_chars = max(256, int(max_tokens) * 4)
    if len(text) <= cap_chars:
        return text
    return text[:cap_chars]


class BoundedLLMTransducerProvider:
    """``CognitionProvider`` implementation enforcing a strict ``<= 16,384`` token window."""

    def __init__(
        self,
        *,
        provider_id: str = "bounded_vllm_transducer",
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_context_tokens: int = 8192,
        temperature: float = 0.0,
        timeout_s: float = 30.0,
        transport_fn: TransportCallable | None = None,
    ) -> None:
        if max_context_tokens <= 0 or max_context_tokens > MAX_TRANSDUCER_CONTEXT_TOKENS:
            raise ValueError(
                f"BoundedLLMTransducerProvider enforces 1 <= max_context_tokens <= "
                f"{MAX_TRANSDUCER_CONTEXT_TOKENS}, got {max_context_tokens}"
            )
        self.provider_id = provider_id
        self.base_url = (
            base_url or os.getenv("HBLLM_TRANSDUCER_BASE_URL") or "http://127.0.0.1:8000/v1"
        ).rstrip("/")
        self.model = model or os.getenv("HBLLM_TRANSDUCER_MODEL") or "Qwen/Qwen2.5-7B-Instruct"
        self.api_key = (
            api_key or os.getenv("HBLLM_TRANSDUCER_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        )
        self.max_context_tokens = int(max_context_tokens)
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self._transport_fn = transport_fn
        self.total_tokens_consumed = 0
        self.last_prompt_tokens = 0

    @property
    def capability(self) -> ProviderCapability:
        return ProviderCapability(
            provider_id=self.provider_id,
            provider_type="cognition",
            capabilities=[
                "extract_claims",
                "synthesize_unit",
                "realize_evidence",
                "bounded_transduction",
            ],
            modalities=["text"],
            latency_profile="medium",
            quality_profile="high",
            risk_profile="low",
            requires_network=self._transport_fn is None
            and not self.base_url.startswith(("http://127.0.0.1", "http://localhost")),
            max_input_tokens=self.max_context_tokens,
        )

    def _serialize_request_messages(
        self, request: CognitionRequest
    ) -> tuple[list[dict[str, str]], int]:
        """Serialize a structured ``CognitionRequest`` strictly within the token cap."""
        budget_tok = min(
            self.max_context_tokens,
            max(512, int(request.reasoning_budget_tokens or self.max_context_tokens)),
        )
        # Reserve up to 25% of the envelope for output tokens cleanly
        input_token_budget = max(256, int(budget_tok * 0.75))

        body_obj = {
            "intent": request.intent,
            "goals": request.goals[:8],
            "constraints": request.constraints[:16],
            "evidence_refs": request.evidence_refs[:24],
            "state": request.cognitive_state_summary,
            "output_schema": request.output_schema,
        }
        raw_user = json.dumps(body_obj, ensure_ascii=False, sort_keys=True)
        system_msg = (
            "You are a bounded linguistic transducer inside HBLLM. "
            "Operate strictly over the structured evidence and contracts provided; "
            "never fabricate facts outside cited evidence_refs."
        )
        avail_user_tok = max(128, input_token_budget - _estimate_tokens(system_msg) - 32)
        bounded_user = _clamp_prompt_chars(raw_user, avail_user_tok)
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": bounded_user},
        ]
        prompt_tokens = _estimate_tokens(system_msg) + _estimate_tokens(bounded_user)
        return messages, prompt_tokens

    def _call_openai_compatible(
        self, messages: list[dict[str, str]], max_tokens: int, temperature: float
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        if not url.startswith(("https://", "http://")):
            raise ValueError(f"Unsupported OpenAI-compatible URL scheme: {url!r}")
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max(64, min(max_tokens, 4096)),
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # nosec B310
                parsed = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Transducer endpoint call failed ({url}): {exc}") from exc

        choices = parsed.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content", "") or "")

    def reason_sync(self, request: CognitionRequest) -> ThoughtResult:
        """Execute synchronous bounded transduction and track exact envelope token counts."""
        t0 = time.perf_counter()
        messages, prompt_tokens = self._serialize_request_messages(request)
        if prompt_tokens > self.max_context_tokens:
            raise ValueError(
                f"Bounded prompt exceeded max_context_tokens={self.max_context_tokens}"
            )
        self.last_prompt_tokens = prompt_tokens
        max_out = max(128, min(4096, self.max_context_tokens - prompt_tokens))

        if self._transport_fn is not None:
            out_text = str(self._transport_fn(messages, max_out, self.temperature))
        else:
            out_text = self._call_openai_compatible(messages, max_out, self.temperature)

        completion_tokens = _estimate_tokens(out_text)
        total_tok = prompt_tokens + completion_tokens
        self.total_tokens_consumed += total_tok
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ThoughtResult(
            conclusion=out_text.strip(),
            confidence=0.82 if out_text.strip() else 0.0,
            reasoning_trace=[
                f"bounded_transducer:{self.model}",
                f"prompt_tokens={prompt_tokens}/{self.max_context_tokens}",
                f"completion_tokens={completion_tokens}",
            ],
            evidence_produced=list(request.evidence_refs),
            tokens_used=total_tok,
            latency_ms=elapsed_ms,
            provider_id=self.provider_id,
        )

    async def reason(self, request: CognitionRequest) -> ThoughtResult:
        """Async ``CognitionProvider.reason`` implementation."""
        return await asyncio.to_thread(self.reason_sync, request)

    async def initialize(self) -> None:
        """No-op lifecycle hook required by ``CognitionProvider`` protocol."""
        return None

    async def shutdown(self) -> None:
        """No-op lifecycle hook required by ``CognitionProvider`` protocol."""
        return None


class BoundedNeuralClaimExtractor:
    """Phase P1-C optional ``CandidateClaimExtractor`` using a bounded <=2k-token provider."""

    def __init__(
        self,
        provider: BoundedLLMTransducerProvider,
        *,
        max_chunk_tokens: int = 2048,
    ) -> None:
        self._provider = provider
        self._max_chunk_tokens = max(256, min(int(max_chunk_tokens), 4096))

    def extract_candidates(self, span: VerbatimSpan, text: str) -> list[CandidateClaim]:
        bounded_text = _clamp_prompt_chars(text, self._max_chunk_tokens)
        req = CognitionRequest(
            intent="extract_claims",
            cognitive_state_summary={
                "span_id": span.span_id,
                "doc_id": span.doc_id,
                "section_path": list(span.section_path),
                "text": bounded_text,
            },
            evidence_refs=[span.span_id],
            constraints=[
                "Return JSON list of {subject, predicate, object_value, statement, polarity}"
            ],
            reasoning_budget_tokens=min(
                self._provider.max_context_tokens, self._max_chunk_tokens + 1024
            ),
        )
        try:
            res = self._provider.reason_sync(req)
        except Exception as exc:
            logger.debug("BoundedNeuralClaimExtractor fallback on %s: %s", span.span_id, exc)
            return []

        m = _JSON_ARRAY_OR_OBJ_RE.search(res.conclusion)
        if not m:
            return []
        try:
            raw = json.loads(m.group(0))
        except json.JSONDecodeError:
            return []
        if isinstance(raw, dict):
            raw_list = raw.get("claims") or []
        elif isinstance(raw, list):
            raw_list = raw
        else:
            return []

        out: list[CandidateClaim] = []
        for item in raw_list:
            if not isinstance(item, dict):
                continue
            subj = str(item.get("subject", "")).strip()
            pred = str(item.get("predicate", "is")).strip()
            obj = str(item.get("object_value", "")).strip()
            stmt = str(item.get("statement", "")).strip()
            pol = -1 if int(item.get("polarity", 1)) < 0 else 1
            if subj and obj and stmt:
                out.append(
                    CandidateClaim(
                        subject=subj,
                        predicate=pred,
                        object_value=obj,
                        statement=stmt,
                        polarity=pol,
                    )
                )
        return out


class BoundedArtifactUnitSynthesizer:
    """Phase P3/P4 bounded synthesizer wrapping ``CognitionProvider`` with deterministic fallback."""

    def __init__(
        self,
        provider: BoundedLLMTransducerProvider,
        *,
        fallback: DeterministicArtifactSynthesizer | None = None,
    ) -> None:
        self._provider = provider
        self._fallback = fallback or DeterministicArtifactSynthesizer()
        self.tokens_used = 0
        self.fallback_count = 0

    def synthesize(self, context: SynthesisContext) -> str:
        req = CognitionRequest(
            intent="synthesize_unit",
            cognitive_state_summary={
                "unit_id": context.unit.unit_id,
                "title": context.unit.title,
                "format": context.unit.artifact_format.value,
                "spec": context.unit.spec_text[:2000],
                "contract_slice": context.contract_slice[:3000],
                "upstream_exports": {k: list(v) for k, v in context.upstream_exports.items()},
                "seam_tail": context.seam_tail[-1024:],
                "evidence_brief": context.evidence_brief[:2000],
                "prior_violations": [
                    {"id": v.contract_id, "reason": v.reason, "hint": v.repair_hint}
                    for v in context.prior_violations
                ],
            },
            evidence_refs=list(context.unit.evidence_refs),
            constraints=[f"Target format: {context.unit.artifact_format.value}"],
            goals=[f"Compile unit {context.unit.unit_id}"],
            reasoning_budget_tokens=min(
                self._provider.max_context_tokens, context.max_context_tokens
            ),
        )
        try:
            res = self._provider.reason_sync(req)
            self.tokens_used += res.tokens_used
            if res.conclusion:
                return res.conclusion + ("\n" if not res.conclusion.endswith("\n") else "")
        except Exception as exc:
            logger.debug(
                "BoundedArtifactUnitSynthesizer fallback on %s: %s", context.unit.unit_id, exc
            )
        self.fallback_count += 1
        return self._fallback.synthesize(context)


class BoundedEvidenceRealizer:
    """Renders verified ``EvidenceBundle`` answers in either ``no_llm`` or ``bounded_llm`` mode."""

    def __init__(
        self, provider: CognitionProvider | BoundedLLMTransducerProvider | None = None
    ) -> None:
        self._provider = provider

    def realize(self, bundle: EvidenceBundle, *, max_chars: int = 4000) -> ThoughtResult:
        brief = bundle.render_compact_brief(max_chars=max_chars)
        refs = [it.span_id for it in bundle.items]
        if self._provider is None:
            return ThoughtResult(
                conclusion=brief,
                confidence=max(0.5, min(0.99, 0.5 + 0.49 * bundle.coverage_score)),
                reasoning_trace=[f"deterministic_hcir:{bundle.task_mode.value}"],
                evidence_produced=refs,
                tokens_used=0,
                latency_ms=0.0,
                provider_id="pure-hcir",
            )

        req = CognitionRequest(
            intent="realize_evidence",
            cognitive_state_summary={
                "query": bundle.query,
                "task_mode": bundle.task_mode.value,
                "coverage_score": bundle.coverage_score,
                "completeness_satisfied": bundle.completeness_satisfied,
                "aggregated_metrics": bundle.aggregated_metrics,
                "enumerated_count": len(bundle.enumerated_records),
                "enumerated_sample": list(bundle.enumerated_records[:16]),
                "contradictions": [c.reason for c in bundle.contradictions[:8]],
                "graph_paths": [list(p) for p in bundle.graph_paths[:4]],
                "brief": brief,
            },
            evidence_refs=refs,
            constraints=[
                "Cite span_ids accurately; never contradict aggregated_metrics or contradictions."
            ],
            reasoning_budget_tokens=8192,
        )
        if isinstance(self._provider, BoundedLLMTransducerProvider):
            return self._provider.reason_sync(req)

        # Generic CognitionProvider fallback
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop is None:
            return asyncio.run(self._provider.reason(req))
        # Deterministic backup if called synchronously inside active loop
        return ThoughtResult(
            conclusion=brief,
            confidence=bundle.coverage_score,
            evidence_produced=refs,
            tokens_used=0,
            provider_id="pure-hcir-fallback",
        )


def attach_bounded_transducer_from_env(
    large_io_service: Any,
    *,
    base_url: str | None = None,
    model: str | None = None,
    max_context_tokens: int | None = None,
    transport_fn: TransportCallable | None = None,
) -> BoundedLLMTransducerProvider | None:
    """Attach a ``<= 16k`` transducer plugin to ``LargeIOService`` if configured or injected.

    Reads ``HBLLM_TRANSDUCER_BASE_URL``, ``HBLLM_TRANSDUCER_MODEL``, and
    ``HBLLM_TRANSDUCER_MAX_TOKENS`` (clamped to ``<= 16384``). Returns ``None`` if no
    endpoint/model/transport is configured so core stays 100% LLM-free by default.
    """
    resolved_url = (base_url or os.getenv("HBLLM_TRANSDUCER_BASE_URL", "")).strip()
    resolved_model = (model or os.getenv("HBLLM_TRANSDUCER_MODEL", "")).strip()
    if not resolved_url and not resolved_model and transport_fn is None:
        return None

    raw_max = os.getenv("HBLLM_TRANSDUCER_MAX_TOKENS", "").strip()
    tok_cap = (
        max_context_tokens
        if max_context_tokens is not None
        else (int(raw_max) if raw_max.isdigit() else 8192)
    )
    tok_cap = max(256, min(tok_cap, MAX_TRANSDUCER_CONTEXT_TOKENS))
    provider = BoundedLLMTransducerProvider(
        base_url=resolved_url or None,
        model=resolved_model or None,
        max_context_tokens=tok_cap,
        transport_fn=transport_fn,
    )
    large_io_service.attach_transducer(
        cognition_provider=provider,
        unit_synthesizer=BoundedArtifactUnitSynthesizer(provider),
        candidate_extractor=BoundedNeuralClaimExtractor(provider),
    )
    return provider
