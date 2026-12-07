"""Tenant-isolated, content-addressed raw audio blob storage external to HCIR.

Keeps raw PCM / WAV buffers out of HCIR graph nodes while returning stable,
verifiable ``audio_blob://<tenant_id>/<digest>#t=<start>-<end>`` evidence URIs.
"""

from __future__ import annotations

from pathlib import Path

from hbllm.hcir.grounding.contracts.audio_scene import _blake3_or_sha256


class AudioEvidenceBlobStore:
    """Content-addressed raw WAV/PCM store keeping heavy payloads outside HCIR."""

    def __init__(self, storage_dir: Path | str | None = None) -> None:
        self._blobs: dict[tuple[str, str], bytes] = {}
        self._storage_dir = Path(storage_dir) if storage_dir is not None else None
        if self._storage_dir is not None:
            self._storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_digest(payload: bytes) -> str:
        return _blake3_or_sha256(payload)[:24]

    def put_wav(self, tenant_id: str, wav_bytes: bytes) -> str:
        """Persist raw WAV bytes and return a content-addressed ``audio_blob://`` URI."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        if not wav_bytes:
            raise ValueError("wav_bytes must be non-empty")
        digest = self.compute_digest(wav_bytes)
        self._blobs[(tenant_id, digest)] = wav_bytes
        if self._storage_dir is not None:
            tenant_dir = self._storage_dir / tenant_id
            tenant_dir.mkdir(parents=True, exist_ok=True)
            blob_path = tenant_dir / f"{digest}.wav"
            if not blob_path.exists():
                blob_path.write_bytes(wav_bytes)
        return f"audio_blob://{tenant_id}/{digest}"

    @staticmethod
    def make_segment_ref(blob_ref: str, start_s: float, end_s: float) -> str:
        """Attach a time-range fragment to an existing ``audio_blob://`` or ``audio_hash://`` URI."""
        base = blob_ref.split("#", 1)[0]
        return f"{base}#t={float(start_s):.4f}-{float(end_s):.4f}"

    def get_wav(self, ref: str, *, tenant_id: str | None = None) -> bytes | None:
        """Retrieve WAV bytes for ``ref``, enforcing tenant isolation if ``tenant_id`` is passed."""
        base = ref.split("#", 1)[0]
        if not base.startswith("audio_blob://"):
            return None
        rest = base[len("audio_blob://") :]
        if "/" not in rest:
            return None
        ref_tenant, digest = rest.split("/", 1)
        if tenant_id is not None and ref_tenant != tenant_id:
            return None
        cached = self._blobs.get((ref_tenant, digest))
        if cached is not None:
            return cached
        if self._storage_dir is not None:
            blob_path = self._storage_dir / ref_tenant / f"{digest}.wav"
            if blob_path.exists():
                data = blob_path.read_bytes()
                self._blobs[(ref_tenant, digest)] = data
                return data
        return None

    def count(self, tenant_id: str | None = None) -> int:
        if tenant_id is None:
            return len(self._blobs)
        return sum(1 for (t, _) in self._blobs if t == tenant_id)


__all__ = ["AudioEvidenceBlobStore"]
