"""Tenant-isolated, content-addressed raw sensory packet storage external to HCIR.

Keeps large multi-channel 1D signals, 2D spatial fields, and 3D point clouds
outside HCIR graph nodes while providing verifiable
``sensory_blob://<tenant_id>/<digest>#ch=<channel_id>`` evidence references.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hbllm.hcir.grounding.contracts.sensory_scene import SensoryPacket, _blake3_or_sha256


class SensoryEvidenceBlobStore:
    """Content-addressed sensory packet store keeping heavy arrays outside HCIR."""

    def __init__(self, storage_dir: Path | str | None = None) -> None:
        self._blobs: dict[tuple[str, str], bytes] = {}
        self._storage_dir = Path(storage_dir) if storage_dir is not None else None
        if self._storage_dir is not None:
            self._storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_digest(payload: bytes) -> str:
        return _blake3_or_sha256(payload)[:24]

    def put_packet(self, tenant_id: str, packet: SensoryPacket | dict[str, Any]) -> str:
        """Persist raw ``SensoryPacket`` outside HCIR and return a ``sensory_blob://`` URI."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        raw_dict = packet.to_dict() if isinstance(packet, SensoryPacket) else dict(packet)
        payload = json.dumps(raw_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = self.compute_digest(payload)
        self._blobs[(tenant_id, digest)] = payload
        if self._storage_dir is not None:
            tenant_dir = self._storage_dir / tenant_id
            tenant_dir.mkdir(parents=True, exist_ok=True)
            blob_path = tenant_dir / f"{digest}.json"
            if not blob_path.exists():
                blob_path.write_bytes(payload)
        return f"sensory_blob://{tenant_id}/{digest}"

    @staticmethod
    def make_channel_ref(blob_ref: str, channel_id: str) -> str:
        base = blob_ref.split("#", 1)[0]
        return f"{base}#ch={channel_id}"

    def get_packet_bytes(self, ref: str, *, tenant_id: str | None = None) -> bytes | None:
        """Retrieve raw JSON bytes for ``ref``, enforcing tenant isolation when ``tenant_id`` is passed."""
        base = ref.split("#", 1)[0]
        if not base.startswith("sensory_blob://"):
            return None
        rest = base[len("sensory_blob://") :]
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

    def get_packet(self, ref: str, *, tenant_id: str | None = None) -> SensoryPacket | None:
        raw = self.get_packet_bytes(ref, tenant_id=tenant_id)
        if raw is None:
            return None
        return SensoryPacket.from_dict(json.loads(raw.decode("utf-8")))

    def count(self, tenant_id: str | None = None) -> int:
        if tenant_id is None:
            return len(self._blobs)
        return sum(1 for (t, _) in self._blobs if t == tenant_id)


__all__ = ["SensoryEvidenceBlobStore"]
