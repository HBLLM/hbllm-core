"""Tenant-isolated, content-addressed raw video frame & motion clip storage external to HCIR."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from hbllm.hcir.grounding.contracts.motion_scene import MotionClipPacket
from hbllm.hcir.grounding.contracts.scene import _blake3_or_sha256


class MotionEvidenceBlobStore:
    """Content-addressed storage keeping raw PNG frame sequences & tracks outside HCIR."""

    def __init__(self, storage_dir: Path | str | None = None) -> None:
        self._blobs: dict[tuple[str, str], bytes] = {}
        self._storage_dir = Path(storage_dir) if storage_dir is not None else None
        if self._storage_dir is not None:
            self._storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_digest(payload: bytes) -> str:
        return _blake3_or_sha256(payload)[:24]

    def put_clip(self, tenant_id: str, packet: MotionClipPacket) -> str:
        """Persist clip summary + frame hashes/bytes outside HCIR and return ``motion_blob://``."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        manifest = {
            "summary": packet.summary_dict(),
            "tracks": [t.to_dict() for t in packet.tracks],
            "frames_sha256": [
                [float(ts), hashlib.sha256(buf).hexdigest(), len(buf)]
                for ts, buf in packet.frames_png
            ],
        }
        payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = self.compute_digest(payload)
        self._blobs[(tenant_id, digest)] = payload
        if self._storage_dir is not None:
            tenant_dir = self._storage_dir / tenant_id
            tenant_dir.mkdir(parents=True, exist_ok=True)
            blob_path = tenant_dir / f"{digest}.json"
            if not blob_path.exists():
                blob_path.write_bytes(payload)
        return f"motion_blob://{tenant_id}/{digest}"

    @staticmethod
    def make_track_ref(blob_ref: str, track_id: str) -> str:
        base = blob_ref.split("#", 1)[0]
        return f"{base}#track={track_id}"

    def get_clip_bytes(self, ref: str, *, tenant_id: str | None = None) -> bytes | None:
        """Retrieve serialized clip manifest bytes with tenant isolation."""
        base = ref.split("#", 1)[0]
        if not base.startswith("motion_blob://"):
            return None
        rest = base[len("motion_blob://") :]
        if "/" not in rest:
            return None
        ref_tenant, digest = rest.split("/", 1)
        if tenant_id is not None and ref_tenant != tenant_id:
            return None
        cached = self._blobs.get((ref_tenant, digest))
        if cached is not None:
            return cached
        if self._storage_dir is not None:
            blob_path = self._storage_dir / ref_tenant / f"{digest}.json"
            if blob_path.exists():
                data = blob_path.read_bytes()
                self._blobs[(ref_tenant, digest)] = data
                return data
        return None

    def count(self, tenant_id: str | None = None) -> int:
        if tenant_id is None:
            return len(self._blobs)
        return sum(1 for (t, _) in self._blobs if t == tenant_id)


__all__ = ["MotionEvidenceBlobStore"]
