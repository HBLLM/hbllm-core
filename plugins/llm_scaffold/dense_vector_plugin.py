"""Optional DenseVectorIndex plugin adapter for Phase P0/P4 HybridSpanIndex (Decision 2).

Provides an OpenAI-compatible ``/embeddings`` client (or injectable custom ``embed_fn``)
implementing ``hbllm.hcir.stores.hybrid_span_index.DenseVectorIndex`` strictly outside
``hbllm/hcir/`` so core remains 100% deterministic and neural-model independent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

from hbllm.hcir.stores.hybrid_span_index import DenseVectorIndex

logger = logging.getLogger(__name__)

EmbedCallable = Callable[[str], Sequence[float]]


class OpenAICompatibleDenseVectorIndex:
    """Optional ``DenseVectorIndex`` backed by a custom ``embed_fn`` or ``/embeddings`` API."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 15.0,
        embed_fn: EmbedCallable | None = None,
        max_cache_entries: int = 2048,
        fail_open: bool = True,
        max_input_chars: int = 8192,
    ) -> None:
        self.base_url = (
            base_url or os.getenv("HBLLM_EMBEDDING_BASE_URL") or "http://127.0.0.1:8000/v1"
        ).rstrip("/")
        self.model = model or os.getenv("HBLLM_EMBEDDING_MODEL") or "BAAI/bge-small-en-v1.5"
        self.api_key = (
            api_key or os.getenv("HBLLM_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        )
        self.timeout_s = float(timeout_s)
        self._embed_fn = embed_fn
        self._max_cache_entries = max(0, int(max_cache_entries))
        self.fail_open = bool(fail_open)
        self.max_input_chars = max(128, int(max_input_chars))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self.embed_calls = 0
        self.cache_hits = 0

    def _request_embedding(self, text: str) -> tuple[float, ...]:
        bounded = text[: self.max_input_chars]
        if self._embed_fn is not None:
            return tuple(float(x) for x in self._embed_fn(bounded))

        url = f"{self.base_url}/embeddings"
        if not url.startswith(("https://", "http://")):
            raise ValueError(f"Unsupported embeddings URL scheme: {url!r}")
        payload = {"model": self.model, "input": bounded}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # nosec B310
            parsed = json.loads(resp.read().decode("utf-8"))
        data = parsed.get("data") or []
        if not data or not isinstance(data[0], dict):
            return ()
        vec = data[0].get("embedding") or ()
        return tuple(float(x) for x in vec)

    def _encode_cached(self, text: str) -> tuple[float, ...]:
        clean = text.strip()
        if not clean:
            return ()
        key = hashlib.sha256(clean.encode("utf-8")).hexdigest()
        if self._max_cache_entries > 0:
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
                    self.cache_hits += 1
                    return cached
        try:
            vec = self._request_embedding(clean)
        except (
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            OSError,
            ValueError,
        ) as exc:
            if self.fail_open:
                logger.debug("DenseVectorIndex fail-open on %s: %s", self.base_url, exc)
                return ()
            raise RuntimeError(f"Dense embedding request failed: {exc}") from exc

        if self._max_cache_entries > 0:
            with self._lock:
                self._cache[key] = vec
                self._cache.move_to_end(key)
                while len(self._cache) > self._max_cache_entries:
                    self._cache.popitem(last=False)
                self.embed_calls += 1
        else:
            with self._lock:
                self.embed_calls += 1
        return vec

    def encode_span(self, text: str) -> Sequence[float]:
        """Encode an out-of-core span text chunk into a dense vector."""
        return self._encode_cached(text)

    def encode_query(self, query_text: str) -> Sequence[float]:
        """Encode a retrieval query into the same dense vector space."""
        return self._encode_cached(query_text)


def attach_dense_vector_index_from_env(
    service: Any | None = None,
    *,
    base_url: str | None = None,
    model: str | None = None,
    embed_fn: EmbedCallable | None = None,
    reindex_existing: bool = False,
) -> OpenAICompatibleDenseVectorIndex | None:
    """Instantiate & optionally inject ``DenseVectorIndex`` when configured by env or callback."""
    resolved_url = (base_url or os.getenv("HBLLM_EMBEDDING_BASE_URL", "")).strip()
    resolved_model = (model or os.getenv("HBLLM_EMBEDDING_MODEL", "")).strip()
    if embed_fn is None and not resolved_url and not resolved_model:
        return None
    encoder = OpenAICompatibleDenseVectorIndex(
        base_url=resolved_url or None,
        model=resolved_model or None,
        embed_fn=embed_fn,
    )
    assert isinstance(encoder, DenseVectorIndex)
    if service is not None and hasattr(service, "attach_dense_encoder"):
        service.attach_dense_encoder(encoder, reindex_existing=reindex_existing)
    return encoder


__all__ = [
    "EmbedCallable",
    "OpenAICompatibleDenseVectorIndex",
    "attach_dense_vector_index_from_env",
]
