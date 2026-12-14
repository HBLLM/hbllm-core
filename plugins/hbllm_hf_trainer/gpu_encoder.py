"""GPU-accelerated batched dense span encoder for Pure-HCIR hybrid search.

Provides a zero-download deterministic PyTorch CUDA/MPS/CPU projection encoder
(word + character-trigram CountSketch L2-normalized vectors) plus optional
local Hugging Face/Sentence-Transformers model support when requested.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Any

from plugins.hbllm_hf_trainer.hardware import detect_hardware_profile

_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


class GPUBatchDenseEncoder:
    """Batched dense vector encoder implementing ``DenseVectorIndex`` + ``encode_spans_batch``."""

    def __init__(
        self,
        *,
        device: str | None = None,
        dim: int = 256,
        model_name: str | None = None,
        batch_size: int = 128,
    ) -> None:
        hw = detect_hardware_profile()
        self.device = device or hw.gpu_backend
        self.dim = max(32, int(dim))
        self.model_name = model_name
        self.batch_size = max(1, int(batch_size))
        self._st_model: Any | None = None
        if self.model_name:
            import importlib

            try:
                st_mod = importlib.import_module("sentence_transformers")
                self._st_model = st_mod.SentenceTransformer(self.model_name, device=self.device)
            except ImportError as exc:
                raise RuntimeError(
                    "Install 'sentence-transformers' to use --dense-model transformer embeddings."
                ) from exc

    @staticmethod
    def _feature_hashes(text: str, dim: int) -> tuple[list[int], list[float]]:
        """Extract deterministic signed CountSketch bucket indices and TF weights."""
        counts: dict[int, float] = {}
        for m in _TOKEN_RE.finditer(text.lower()):
            tok = m.group(0)
            feats = [f"w:{tok}"]
            if len(tok) >= 4:
                feats.extend(f"g:{tok[i : i + 3]}" for i in range(len(tok) - 2))
            for feat in feats:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                raw_int = int.from_bytes(digest, "little", signed=False)
                bucket = raw_int % dim
                sign = 1.0 if ((raw_int >> 63) & 1) == 0 else -1.0
                counts[bucket] = counts.get(bucket, 0.0) + sign
        if not counts:
            return [], []
        return list(counts.keys()), list(counts.values())

    def encode_spans_batch(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode a batch of text spans using CUDA/MPS tensor scatter-add + L2 norm."""
        if not texts:
            return []
        if self._st_model is not None:
            embs = self._st_model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return [[float(x) for x in row] for row in embs.tolist()]

        try:
            import torch

            if not callable(getattr(torch, "zeros", None)) or "Mock" in type(torch).__name__:
                raise RuntimeError("Real torch runtime unavailable")

            rows_idx: list[int] = []
            cols_idx: list[int] = []
            vals: list[float] = []
            for r_i, text in enumerate(texts):
                buckets, weights = self._feature_hashes(text, self.dim)
                for b_i, w_v in zip(buckets, weights):
                    rows_idx.append(r_i)
                    cols_idx.append(b_i)
                    vals.append(w_v)

            if not vals:
                return [[0.0] * self.dim for _ in texts]

            dev = torch.device(self.device if self.device in ("cuda", "mps") else "cpu")
            mat = torch.zeros((len(texts), self.dim), dtype=torch.float32, device=dev)
            r_t = torch.tensor(rows_idx, dtype=torch.long, device=dev)
            c_t = torch.tensor(cols_idx, dtype=torch.long, device=dev)
            v_t = torch.tensor(vals, dtype=torch.float32, device=dev)
            mat.index_put_((r_t, c_t), v_t, accumulate=True)
            norms = torch.linalg.vector_norm(mat, dim=1, keepdim=True).clamp_min(1e-12)
            out = (mat / norms).detach().cpu().tolist()
            if not isinstance(out, list) or len(out) != len(texts):
                raise RuntimeError("Invalid tensor output from torch backend")
            parsed = [[float(x) for x in row] for row in out]
            if any(len(row) != self.dim for row in parsed):
                raise RuntimeError("Unexpected embedding dimension from torch backend")
            return parsed
        except Exception:
            import math

            out_py: list[list[float]] = []
            for text in texts:
                vec = [0.0] * self.dim
                buckets, weights = self._feature_hashes(text, self.dim)
                for b_i, w_v in zip(buckets, weights):
                    vec[b_i] += w_v
                norm = math.sqrt(sum(x * x for x in vec))
                if norm > 1e-12:
                    vec = [x / norm for x in vec]
                out_py.append(vec)
            return out_py

    def encode_span(self, text: str) -> Sequence[float]:
        return self.encode_spans_batch([text])[0]

    def encode_query(self, query_text: str) -> Sequence[float]:
        return self.encode_spans_batch([query_text])[0]
