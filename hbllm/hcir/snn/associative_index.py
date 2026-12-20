"""Sparse Spiking / k-WTA Associative Memory Index for Large-Scale HCIR Retrieval.

Provides sub-millisecond pre-activation of candidate ``SkillNode`` /
``ConstructionNode`` / ``ConceptNode`` entries from ``TieredWorkspace`` before
exact graph unification (``Opcode.UNIFY`` / ``Opcode.CALL``).
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

try:
    from hbllm_compute import snn_sparse_wta_topk as _RUST_SPARSE_WTA_TOPK
except ImportError:
    _RUST_SPARSE_WTA_TOPK = None


def _hash_token_u64(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _extract_tokens(value: Any, *, prefix: str = "") -> set[int]:
    """Extract deterministic 64-bit token hashes from nested mappings/strings."""
    hashes: set[int] = set()
    if value is None:
        return hashes
    if isinstance(value, Mapping):
        for k, v in value.items():
            ks = str(k).strip().lower()
            if not ks or ks.startswith("__"):
                continue
            sub_prefix = f"{prefix}.{ks}" if prefix else ks
            if isinstance(v, (str, int, float, bool)):
                val_s = str(v).strip().lower()
                if val_s and not val_s.startswith("$") and not val_s.startswith("?"):
                    hashes.add(_hash_token_u64(f"{ks}={val_s}"))
                    hashes.add(_hash_token_u64(val_s))
                hashes.add(_hash_token_u64(ks))
            else:
                hashes.add(_hash_token_u64(ks))
                hashes.update(_extract_tokens(v, prefix=sub_prefix))
        return hashes
    if isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            hashes.update(_extract_tokens(item, prefix=prefix))
        return hashes
    text = str(value).strip().lower()
    if not text or text.startswith("$") or text.startswith("?"):
        return hashes
    for part in text.replace("_", " ").replace("-", " ").split():
        if part:
            hashes.add(_hash_token_u64(part))
    if prefix:
        hashes.add(_hash_token_u64(f"{prefix}:{text}"))
    return hashes


def _python_sparse_wta_topk(
    query_tokens: list[int],
    doc_offsets: list[int],
    doc_tokens: list[int],
    doc_weights: list[float],
    top_k: int,
    lateral_inhibition: float,
    threshold: float,
) -> list[tuple[int, float]]:
    n_docs = len(doc_offsets) - 1
    if n_docs <= 0 or not query_tokens or top_k <= 0:
        return []
    q_set = set(query_tokens)
    raw = [0.0] * n_docs
    pos_sum = 0.0
    pos_cnt = 0
    for idx in range(n_docs):
        start, end = doc_offsets[idx], doc_offsets[idx + 1]
        if start == end:
            continue
        score = sum(doc_weights[j] for j in range(start, end) if doc_tokens[j] in q_set)
        if score > 0.0:
            normed = score / math.sqrt(float(end - start) + 1.0)
            raw[idx] = normed
            pos_sum += normed
            pos_cnt += 1
    if pos_cnt == 0:
        return []
    inhib = lateral_inhibition * (pos_sum / pos_cnt)
    hits = [
        (idx, act)
        for idx, val in enumerate(raw)
        if val > 0.0 and (act := max(0.0, val - inhib)) >= threshold
    ]
    hits.sort(key=lambda item: (-item[1], item[0]))
    return hits[:top_k]


class SpikingAssociativeIndex:
    """CSR sparse spiking / k-WTA associative index over HCIR nodes."""

    def __init__(self) -> None:
        self._doc_ids: list[str] = []
        self._doc_offsets: list[int] = [0]
        self._doc_tokens: list[int] = []
        self._doc_weights: list[float] = []

    @property
    def size(self) -> int:
        return len(self._doc_ids)

    def build(self, nodes: Sequence[Any]) -> None:
        """Index nodes into CSR token/weight buffers weighted by empirical reliability."""
        doc_ids: list[str] = []
        doc_offsets: list[int] = [0]
        doc_tokens: list[int] = []
        doc_weights: list[float] = []

        for node in nodes:
            tok_set: set[int] = set()
            for field_name in (
                "postcondition_pattern",
                "precondition_pattern",
                "name",
                "skill_name",
                "procedure_name",
                "label",
                "domain",
                "properties",
            ):
                val = getattr(node, field_name, None)
                if val is not None:
                    tok_set.update(_extract_tokens(val, prefix=field_name))

            rel = getattr(node, "success_rate", None)
            if rel is None:
                rel = getattr(node, "reliability_mean", 0.5)
            base_w = max(
                0.25, min(1.5, 0.5 + float(rel) if isinstance(rel, (int, float)) else 0.75)
            )
            doc_ids.append(str(getattr(node, "id", len(doc_ids))))
            for tok in sorted(tok_set):
                doc_tokens.append(tok)
                doc_weights.append(base_w)
            doc_offsets.append(len(doc_tokens))

        self._doc_ids = doc_ids
        self._doc_offsets = doc_offsets
        self._doc_tokens = doc_tokens
        self._doc_weights = doc_weights

    def retrieve(
        self,
        query: Mapping[str, Any] | str,
        *,
        top_k: int = 24,
        lateral_inhibition: float = 0.2,
        threshold: float = 0.05,
    ) -> list[tuple[str, float]]:
        """Return top-k ``(node_id, score)`` candidates via sparse k-WTA competition."""
        if not self._doc_ids or top_k <= 0:
            return []
        q_tokens = sorted(_extract_tokens(query))
        if not q_tokens:
            return []
        if _RUST_SPARSE_WTA_TOPK is not None:
            hits = _RUST_SPARSE_WTA_TOPK(
                q_tokens,
                self._doc_offsets,
                self._doc_tokens,
                self._doc_weights,
                top_k,
                lateral_inhibition,
                threshold,
            )
        else:
            hits = _python_sparse_wta_topk(
                q_tokens,
                self._doc_offsets,
                self._doc_tokens,
                self._doc_weights,
                top_k,
                lateral_inhibition,
                threshold,
            )
        return [
            (self._doc_ids[idx], float(score))
            for idx, score in hits
            if 0 <= idx < len(self._doc_ids)
        ]
