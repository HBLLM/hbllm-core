"""Tenant-isolated, content-addressed raw image blob storage external to HCIR.

Keeps raw PNG/JPEG buffers outside HCIR graph nodes while providing verifiable
``visual_blob://<tenant_id>/<digest>#rect=<x>,<y>,<w>,<h>`` evidence references.
"""

from __future__ import annotations

from pathlib import Path

from hbllm.hcir.grounding.contracts.scene import _blake3_or_sha256


class VisualEvidenceBlobStore:
    """Content-addressed raw image store keeping heavy payloads outside HCIR."""

    def __init__(self, storage_dir: Path | str | None = None) -> None:
        self._blobs: dict[tuple[str, str], bytes] = {}
        self._storage_dir = Path(storage_dir) if storage_dir is not None else None
        if self._storage_dir is not None:
            self._storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_digest(payload: bytes) -> str:
        return _blake3_or_sha256(payload)[:24]

    def put_image(self, tenant_id: str, image_bytes: bytes) -> str:
        """Persist raw image bytes and return a content-addressed ``visual_blob://`` URI."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        if not image_bytes:
            raise ValueError("image_bytes must be non-empty")
        digest = self.compute_digest(image_bytes)
        self._blobs[(tenant_id, digest)] = image_bytes
        if self._storage_dir is not None:
            tenant_dir = self._storage_dir / tenant_id
            tenant_dir.mkdir(parents=True, exist_ok=True)
            blob_path = tenant_dir / f"{digest}.bin"
            if not blob_path.exists():
                blob_path.write_bytes(image_bytes)
        return f"visual_blob://{tenant_id}/{digest}"

    @staticmethod
    def make_region_ref(blob_ref: str, bbox: tuple[float, float, float, float]) -> str:
        """Attach a bounding region fragment to an existing ``visual_blob://`` or ``visual_hash://`` URI."""
        base = blob_ref.split("#", 1)[0]
        return f"{base}#rect={float(bbox[0]):.1f},{float(bbox[1]):.1f},{float(bbox[2]):.1f},{float(bbox[3]):.1f}"

    def get_image(self, ref: str, *, tenant_id: str | None = None) -> bytes | None:
        """Retrieve image bytes for ``ref``, enforcing tenant isolation when ``tenant_id`` is passed."""
        base = ref.split("#", 1)[0]
        if not base.startswith("visual_blob://"):
            return None
        rest = base[len("visual_blob://") :]
        if "/" not in rest:
            return None
        ref_tenant, digest = rest.split("/", 1)
        if tenant_id is not None and ref_tenant != tenant_id:
            return None
        cached = self._blobs.get((ref_tenant, digest))
        if cached is not None:
            return cached
        if self._storage_dir is not None:
            blob_path = self._storage_dir / ref_tenant / f"{digest}.bin"
            if blob_path.exists():
                data = blob_path.read_bytes()
                self._blobs[(ref_tenant, digest)] = data
                return data
        return None

    def count(self, tenant_id: str | None = None) -> int:
        if tenant_id is None:
            return len(self._blobs)
        return sum(1 for (t, _) in self._blobs if t == tenant_id)


__all__ = ["VisualEvidenceBlobStore"]
