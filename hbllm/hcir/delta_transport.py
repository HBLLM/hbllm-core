"""
Distributed HCIR Delta Transport — multi-device swarm state synchronization.

Provides network transport and merge validation for distributed HCIR nodes:

    Device A (Local Workspace)
            │
      HCIRDelta Packet
            │
    DeltaTransportProtocol (JSON serialization & HMAC verification)
            │
    Device B (Remote Workspace Merge)

Security model (federation rebuild):
    * The secret key is REQUIRED (>= 32 bytes) — there are no defaults.
    * Packets are authenticated with HMAC-SHA256 over a canonical
      sorted-key JSON encoding of the full packet contents (payload
      included), verified with ``hmac.compare_digest``.
    * Every envelope carries a nonce + timestamp; peers reject envelopes
      older/newer than ``MAX_CLOCK_SKEW_S`` seconds or replayed nonces
      (bounded ``MAX_NONCES`` LRU).
    * Deltas are applied through the target workspace's own
      ``transaction_manager`` so every merged op is verified; the
      envelope tenant is stamped on the transaction and mismatched
      tenant-bound workspaces reject the packet.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.identity import HCIRObjectID
from hbllm.hcir.transactions import HCIRDelta
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)

MIN_SECRET_BYTES: int = 32
MAX_CLOCK_SKEW_S: float = 300.0
MAX_NONCES: int = 100_000


def _require_secret(secret_key: str | bytes | None) -> bytes:
    """Validate a federation secret: required, at least 32 bytes."""
    if secret_key is None:
        raise ValueError("Federation secret key is required (no default)")
    raw = secret_key.encode() if isinstance(secret_key, str) else bytes(secret_key)
    if len(raw) < MIN_SECRET_BYTES:
        raise ValueError(
            f"Federation secret key must be >= {MIN_SECRET_BYTES} bytes (got {len(raw)})"
        )
    return raw


def _canonical_json(payload: Any) -> str:
    """Canonical sorted-key JSON used as the HMAC signing base."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _sign_payload(secret: bytes, payload: dict[str, Any]) -> str:
    """Full-length HMAC-SHA256 hex digest over the canonical payload."""
    return hmac.new(secret, _canonical_json(payload).encode(), hashlib.sha256).hexdigest()


def _check_timestamp(timestamp: float) -> bool:
    return abs(time.time() - float(timestamp)) <= MAX_CLOCK_SKEW_S


class _NonceCache:
    """Bounded LRU of seen nonces for replay rejection."""

    def __init__(self, max_size: int = MAX_NONCES) -> None:
        self._max_size = max(1, max_size)
        self._seen: OrderedDict[str, None] = OrderedDict()

    def check_and_add(self, nonce: str) -> bool:
        """Return True if the nonce is fresh; False on replay."""
        if not nonce or nonce in self._seen:
            return False
        self._seen[nonce] = None
        self._seen.move_to_end(nonce)
        while len(self._seen) > self._max_size:
            self._seen.popitem(last=False)
        return True


def _delta_to_dict(delta: HCIRDelta) -> dict[str, Any]:
    return {
        "add_nodes": [n if isinstance(n, dict) else n.model_dump() for n in delta.add_nodes],
        "remove_node_ids": list(delta.remove_node_ids),
        "add_edges": [e if isinstance(e, dict) else e.model_dump() for e in delta.add_edges],
        "remove_edge_ids": list(delta.remove_edge_ids),
    }


def _delta_to_operations(delta_raw: dict[str, Any]) -> list[Any]:
    """Convert a serialized delta payload into transaction operations (ALL types)."""
    from hbllm.hcir.transactions import TransactionOp, TransactionOperation

    ops: list[TransactionOperation] = []
    for node_data in delta_raw.get("add_nodes", []):
        ops.append(
            TransactionOperation(
                op=TransactionOp.ADD_NODE, node_id=node_data.get("id"), node_data=node_data
            )
        )
    for edge_data in delta_raw.get("add_edges", []):
        ops.append(
            TransactionOperation(
                op=TransactionOp.ADD_EDGE, edge_id=edge_data.get("id"), edge_data=edge_data
            )
        )
    for node_id in delta_raw.get("remove_node_ids", []):
        ops.append(TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=node_id))
    for edge_id in delta_raw.get("remove_edge_ids", []):
        ops.append(TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=edge_id))
    return ops


@dataclass
class DeltaPacket:
    """Network packet carrying an HCIRDelta for swarm node synchronization."""

    packet_id: str = field(default_factory=lambda: f"pkt_{HCIRObjectID().uuid}")
    source_device_id: str = "local"
    target_device_id: str = "broadcast"
    tenant_id: str = "default"
    delta: HCIRDelta = field(default_factory=HCIRDelta)
    timestamp: float = field(default_factory=time.time)
    nonce: str = field(default_factory=lambda: secrets.token_hex(16))
    signature: str = ""

    def _signing_payload(self) -> dict[str, Any]:
        return {
            "packet_id": self.packet_id,
            "source_device_id": self.source_device_id,
            "target_device_id": self.target_device_id,
            "tenant_id": self.tenant_id,
            "delta": _delta_to_dict(self.delta),
            "timestamp": self.timestamp,
            "nonce": self.nonce,
        }

    def compute_signature(self, secret_key: str | bytes) -> str:
        """Compute the HMAC-SHA256 signature over the full packet contents."""
        return _sign_payload(_require_secret(secret_key), self._signing_payload())

    def to_dict(self) -> dict[str, Any]:
        """Serialize packet to dictionary format."""
        return {
            "packet_id": self.packet_id,
            "source_device_id": self.source_device_id,
            "target_device_id": self.target_device_id,
            "tenant_id": self.tenant_id,
            "delta": _delta_to_dict(self.delta),
            "timestamp": self.timestamp,
            "nonce": self.nonce,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, packet_dict: dict[str, Any]) -> DeltaPacket:
        """Rebuild a packet from its wire representation."""
        raw = dict(packet_dict.get("delta", {}))
        return cls(
            packet_id=str(packet_dict.get("packet_id", "")),
            source_device_id=str(packet_dict.get("source_device_id", "")),
            target_device_id=str(packet_dict.get("target_device_id", "broadcast")),
            tenant_id=str(packet_dict.get("tenant_id", "default")),
            delta=HCIRDelta(
                add_nodes=list(raw.get("add_nodes", [])),
                remove_node_ids=list(raw.get("remove_node_ids", [])),
                add_edges=list(raw.get("add_edges", [])),
                remove_edge_ids=list(raw.get("remove_edge_ids", [])),
            ),
            timestamp=float(packet_dict.get("timestamp", 0.0)),
            nonce=str(packet_dict.get("nonce", "")),
            signature=str(packet_dict.get("signature", "")),
        )


class DeltaTransportProtocol:
    """Protocol for sending and receiving distributed HCIR deltas across swarm nodes."""

    def __init__(
        self,
        device_id: str = "local_node",
        secret_key: str | bytes | None = None,
    ) -> None:
        self._device_id = device_id
        self._secret = _require_secret(secret_key)
        self._nonces = _NonceCache()

    def create_packet(
        self,
        delta: HCIRDelta,
        target_device_id: str = "broadcast",
        tenant_id: str = "default",
    ) -> DeltaPacket:
        """Package a local HCIRDelta into a signed network DeltaPacket."""
        pkt = DeltaPacket(
            source_device_id=self._device_id,
            target_device_id=target_device_id,
            tenant_id=tenant_id,
            delta=delta,
        )
        pkt.signature = pkt.compute_signature(self._secret)
        return pkt

    def verify_and_apply(
        self,
        packet_dict: dict[str, Any],
        target_workspace: HCIRWorkspaceState,
    ) -> bool:
        """Verify signature/freshness and apply a remote delta transactionally."""
        try:
            pkt = DeltaPacket.from_dict(packet_dict)

            expected_sig = pkt.compute_signature(self._secret)
            if not hmac.compare_digest(pkt.signature, expected_sig):
                logger.warning("Delta packet %s signature verification failed", pkt.packet_id)
                return False

            if not _check_timestamp(pkt.timestamp):
                logger.warning("Delta packet %s rejected: stale/future timestamp", pkt.packet_id)
                return False
            if not self._nonces.check_and_add(pkt.nonce):
                logger.warning("Delta packet %s rejected: replayed nonce", pkt.packet_id)
                return False

            ws_tenant = target_workspace.tenant_id
            if ws_tenant and pkt.tenant_id != ws_tenant:
                logger.warning(
                    "Delta packet %s rejected: tenant %s != workspace tenant %s",
                    pkt.packet_id,
                    pkt.tenant_id,
                    ws_tenant,
                )
                return False

            ops = _delta_to_operations(packet_dict.get("delta", {}))
            if ops:
                from hbllm.hcir.transactions import HCIRTransaction

                tx = HCIRTransaction(
                    author=f"federation:{pkt.source_device_id}",
                    tenant_id=pkt.tenant_id,
                    operations=ops,
                )
                result = target_workspace.transaction_manager.commit(tx)
                if not result.is_committed:
                    logger.warning(
                        "Delta packet %s rejected by target verification pipeline",
                        pkt.packet_id,
                    )
                    return False

            logger.info(
                "Applied distributed delta packet %s from device '%s'",
                pkt.packet_id,
                pkt.source_device_id,
            )
            return True

        except Exception as exc:
            logger.error("Failed to apply delta packet: %s", exc)
            return False
