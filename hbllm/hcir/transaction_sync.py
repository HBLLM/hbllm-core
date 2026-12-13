"""
Transaction Sync Protocol — federation via transaction & intention sync.

Extends the existing DeltaTransport with:

    1. TransactionSyncProtocol: Full transaction (not just delta) sync
       between federated HCIR workspaces, with conflict detection.

    2. IntentionSet: Lightweight declaration of *intended* state changes
       that peers can review before committing, enabling pre-commit
       coordination in distributed cognitive architectures.

Usage::

    sync = TransactionSyncProtocol(device_id="node_a")

    # Export a committed transaction for federation
    envelope = sync.export_transaction(committed_tx)

    # Import and apply a remote transaction
    success = sync.import_transaction(envelope, local_workspace)

    # Declare intentions before commit
    intentions = IntentionSet(device_id="node_a")
    intentions.declare("plan_goal_g1", "Will add goal G1")
    peer_intents = intentions.to_dict()  # Send to peers
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import secrets
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.bytecode import _strict_json_dumps
from hbllm.hcir.delta_transport import (
    _check_timestamp,
    _NonceCache,
    _require_secret,
    _sign_payload,
)
from hbllm.hcir.identity import HCIRObjectID
from hbllm.hcir.nodes import EvidenceNode
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionAnnotation,
    TransactionOp,
    TransactionOperation,
    TransactionStatus,
)
from hbllm.hcir.types import Provenance, Scope
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)

_WS_SYNC_LOCK_GUARD = threading.Lock()
_WS_SYNC_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = weakref.WeakKeyDictionary()
_FALLBACK_SYNC_LOCK = threading.RLock()


def _get_ws_sync_lock(workspace: Any) -> threading.RLock:
    with _WS_SYNC_LOCK_GUARD:
        try:
            lock = _WS_SYNC_LOCKS.get(workspace)
            if lock is None:
                lock = threading.RLock()
                _WS_SYNC_LOCKS[workspace] = lock
            return lock
        except TypeError:
            return _FALLBACK_SYNC_LOCK


# ═══════════════════════════════════════════════════════════════════════════
# Transaction Envelope (for federation)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class TransactionEnvelope:
    """A signed envelope carrying a committed transaction between peers.

    Unlike DeltaPacket (which carries raw deltas), this carries
    the full transaction including provenance, annotations, and status.
    """

    envelope_id: str = field(default_factory=lambda: f"env_{HCIRObjectID().uuid}")
    source_device_id: str = "local"
    target_device_id: str = "broadcast"
    tenant_id: str = "default"
    transaction_id: str = ""
    transaction_author: str = ""
    operations: list[dict[str, Any]] = field(default_factory=list)
    annotations: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    nonce: str = field(default_factory=lambda: secrets.token_hex(16))
    signature: str = ""

    def _signing_payload(self) -> dict[str, Any]:
        """Canonical signing base: the entire envelope except the signature."""
        return {
            "envelope_id": self.envelope_id,
            "source_device_id": self.source_device_id,
            "target_device_id": self.target_device_id,
            "tenant_id": self.tenant_id,
            "transaction_id": self.transaction_id,
            "transaction_author": self.transaction_author,
            "operations": self.operations,
            "annotations": self.annotations,
            "provenance": self.provenance,
            "timestamp": self.timestamp,
            "nonce": self.nonce,
        }

    def compute_signature(self, secret_key: str | bytes) -> str:
        """HMAC-SHA256 over the canonical full envelope (all operations included)."""
        return _sign_payload(_require_secret(secret_key), self._signing_payload())


# ═══════════════════════════════════════════════════════════════════════════
# IntentionSet — pre-commit coordination
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Intention:
    """A single declared intention."""

    intention_id: str
    description: str
    target_node_ids: list[str] = field(default_factory=list)
    declared_at: float = field(default_factory=time.time)


class IntentionSet:
    """Lightweight declaration of intended state changes.

    Peers broadcast their intentions before committing, enabling
    pre-commit conflict detection across federated workspaces.

    Usage::

        intentions = IntentionSet(device_id="node_a")
        intentions.declare("plan_goal", "Will create goal G1", ["g1"])
        # Send to peers for review
        conflict = other_intentions.check_conflict(intentions)
    """

    def __init__(self, device_id: str = "local") -> None:
        self._device_id = device_id
        self._intentions: list[Intention] = []

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def intentions(self) -> list[Intention]:
        return list(self._intentions)

    def declare(
        self,
        intention_id: str,
        description: str,
        target_node_ids: list[str] | None = None,
    ) -> Intention:
        """Declare an intention to modify specific nodes."""
        intent = Intention(
            intention_id=intention_id,
            description=description,
            target_node_ids=target_node_ids or [],
        )
        self._intentions.append(intent)
        return intent

    def check_conflict(self, other: IntentionSet) -> list[str]:
        """Check for conflicting intentions with another set.

        Returns list of node IDs that both sets intend to modify.
        """
        my_targets = set()
        for i in self._intentions:
            my_targets.update(i.target_node_ids)

        their_targets = set()
        for i in other.intentions:
            their_targets.update(i.target_node_ids)

        return sorted(my_targets & their_targets)

    def clear(self) -> None:
        self._intentions.clear()

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_id": self._device_id,
            "intentions": [
                {
                    "intention_id": i.intention_id,
                    "description": i.description,
                    "target_node_ids": i.target_node_ids,
                    "declared_at": i.declared_at,
                }
                for i in self._intentions
            ],
        }


# ═══════════════════════════════════════════════════════════════════════════
# TransactionSyncProtocol
# ═══════════════════════════════════════════════════════════════════════════


class TransactionSyncProtocol:
    """Full transaction sync between federated HCIR workspaces.

    Unlike the DeltaTransportProtocol (which syncs raw graph deltas),
    this syncs *committed transactions* with full provenance, annotations,
    and governance metadata.

    Usage::

        sync = TransactionSyncProtocol(device_id="node_a")
        envelope = sync.export_transaction(committed_tx)
        success = sync.import_transaction(envelope, local_workspace)
    """

    def __init__(
        self,
        device_id: str = "local",
        secret_key: str | bytes | None = None,
        *,
        allowed_peers: Collection[str] | None = None,
        allow_broadcast: bool = True,
        max_synced_cache: int = 4096,
    ) -> None:
        self._device_id = device_id
        self._secret = _require_secret(secret_key)
        self._allowed_peers: frozenset[str] | None = (
            frozenset(allowed_peers) if allowed_peers is not None else None
        )
        self._allow_broadcast: bool = allow_broadcast
        self._max_synced_cache: int = max(1, max_synced_cache)
        self._synced_tx_digests: OrderedDict[tuple[int, str, str, str], str] = OrderedDict()
        self._nonces = _NonceCache()
        self._conflict_count: int = 0

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def synced_count(self) -> int:
        return len(self._synced_tx_digests)

    @property
    def conflict_count(self) -> int:
        return self._conflict_count

    def export_transaction(
        self,
        transaction: HCIRTransaction,
        target_device_id: str = "broadcast",
        tenant_id: str | None = None,
    ) -> TransactionEnvelope:
        """Export a committed transaction as a signed envelope.

        Uncommitted transactions and conflicting tenant overrides are rejected fail-closed.
        """
        if transaction.status != TransactionStatus.COMMITTED:
            raise ValueError(
                f"Cannot export uncommitted transaction {transaction.id} "
                f"(status={transaction.status})"
            )
        if tenant_id is not None and transaction.tenant_id and tenant_id != transaction.tenant_id:
            raise ValueError(
                f"Export tenant_id override '{tenant_id}' conflicts with transaction "
                f"tenant '{transaction.tenant_id}'"
            )
        envelope = TransactionEnvelope(
            source_device_id=self._device_id,
            target_device_id=target_device_id,
            tenant_id=tenant_id or transaction.tenant_id or "default",
            transaction_id=transaction.id,
            transaction_author=transaction.author,
            operations=[op.model_dump() for op in transaction.operations],
            annotations=[a.model_dump() for a in transaction.annotations],
            provenance=transaction.provenance.model_dump(),
        )
        envelope.signature = envelope.compute_signature(self._secret)
        return envelope

    def import_transaction(
        self,
        envelope: TransactionEnvelope,
        target_workspace: HCIRWorkspaceState,
    ) -> bool:
        """Import and apply a remote transaction envelope.

        Verifies HMAC signature, recipient/peer authorization, timestamp freshness,
        nonce replay, tenant match, durable payload-digest deduplication, and
        commits atomically with a durable sync-receipt marker.
        """
        # Verify signature (constant-time comparison)
        expected_sig = envelope.compute_signature(self._secret)
        if not hmac.compare_digest(envelope.signature, expected_sig):
            logger.warning("Envelope %s signature mismatch", envelope.envelope_id)
            return False

        # Recipient and peer authorization boundary
        if envelope.target_device_id == "broadcast":
            if not self._allow_broadcast:
                logger.warning(
                    "Envelope %s rejected: broadcast disallowed on device %s",
                    envelope.envelope_id,
                    self._device_id,
                )
                return False
        elif envelope.target_device_id != self._device_id:
            logger.warning(
                "Envelope %s rejected: target %s != local device %s",
                envelope.envelope_id,
                envelope.target_device_id,
                self._device_id,
            )
            return False

        if self._allowed_peers is not None and envelope.source_device_id not in self._allowed_peers:
            logger.warning(
                "Envelope %s rejected: peer %s not in allowlist",
                envelope.envelope_id,
                envelope.source_device_id,
            )
            return False

        # Freshness: bounded clock skew + replayed-nonce rejection
        if not _check_timestamp(envelope.timestamp):
            logger.warning("Envelope %s rejected: stale/future timestamp", envelope.envelope_id)
            return False
        if not self._nonces.check_and_add(envelope.nonce):
            logger.warning("Envelope %s rejected: replayed nonce", envelope.envelope_id)
            return False

        # Tenant boundary: a tenant-bound workspace only accepts its tenant
        ws_tenant = target_workspace.tenant_id
        if ws_tenant and envelope.tenant_id != ws_tenant:
            logger.warning(
                "Envelope %s rejected: tenant %s != workspace tenant %s",
                envelope.envelope_id,
                envelope.tenant_id,
                ws_tenant,
            )
            return False

        payload_digest = hashlib.sha256(
            _strict_json_dumps(
                {
                    "transaction_author": envelope.transaction_author,
                    "operations": envelope.operations,
                    "annotations": envelope.annotations,
                    "provenance": envelope.provenance,
                }
            ).encode("utf-8")
        ).hexdigest()

        dedup_key = (
            id(target_workspace),
            envelope.tenant_id,
            envelope.source_device_id,
            envelope.transaction_id,
        )
        receipt_node_id = (
            "sync_tx_"
            + hashlib.sha256(
                _strict_json_dumps(
                    [envelope.tenant_id, envelope.source_device_id, envelope.transaction_id]
                ).encode("utf-8")
            ).hexdigest()[:24]
        )

        # Serialize check + commit per destination workspace so concurrent importers
        # cannot both pass the pre-commit marker check, and never trust memory cache
        # if the durable marker is absent/rolled back in target_workspace.
        with _get_ws_sync_lock(target_workspace):
            existing_marker = target_workspace.get_node(receipt_node_id)
            if existing_marker is None:
                self._synced_tx_digests.pop(dedup_key, None)
            else:
                existing_digest: str | None = None
                if isinstance(existing_marker.properties, dict):
                    raw_digest = existing_marker.properties.get("payload_digest")
                    if isinstance(raw_digest, str) and raw_digest:
                        existing_digest = raw_digest
                if existing_digest is not None:
                    if existing_digest != payload_digest:
                        self._conflict_count += 1
                        logger.warning(
                            "Conflicting payload digest for transaction %s from %s",
                            envelope.transaction_id,
                            envelope.source_device_id,
                        )
                        return False
                    self._synced_tx_digests[dedup_key] = existing_digest
                    logger.debug("Transaction %s already synced", envelope.transaction_id)
                    return True

            # Reconstruct operations plus durable atomic sync marker
            ops = []
            for op_data in envelope.operations:
                ops.append(TransactionOperation.model_validate(op_data))
            marker = EvidenceNode(
                id=receipt_node_id,
                claim_id=envelope.transaction_id,
                source_uri=f"federation://{envelope.source_device_id}/{envelope.transaction_id}",
                scope=Scope(tenant_id=envelope.tenant_id),
                provenance=Provenance(
                    created_by=f"federation:{envelope.source_device_id}",
                    reason=f"Durable sync marker for {envelope.transaction_id}",
                ),
                tags=["federation_sync_receipt"],
                properties={
                    "sync_source_device": envelope.source_device_id,
                    "sync_transaction_id": envelope.transaction_id,
                    "sync_tenant_id": envelope.tenant_id,
                    "payload_digest": payload_digest,
                },
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=marker.id,
                    node_data=marker.model_dump(),
                )
            )

            # Commit through the target workspace's own commit authority
            tx_mgr = target_workspace.transaction_manager
            tx = HCIRTransaction(
                author=f"sync:{envelope.source_device_id}:{envelope.transaction_author}",
                tenant_id=envelope.tenant_id,
                operations=ops,
                provenance=Provenance(
                    created_by=f"federation:{envelope.source_device_id}",
                    reason=f"Synced from {envelope.source_device_id}",
                ),
                annotations=[
                    TransactionAnnotation(
                        author="TransactionSyncProtocol",
                        assertion=f"Imported from {envelope.source_device_id}",
                        severity="info",
                    )
                ],
            )
            result = tx_mgr.commit(tx)

            if result.is_committed:
                self._synced_tx_digests[dedup_key] = payload_digest
                if len(self._synced_tx_digests) > self._max_synced_cache:
                    self._synced_tx_digests.popitem(last=False)
                logger.info(
                    "Synced transaction %s from %s",
                    envelope.transaction_id,
                    envelope.source_device_id,
                )
                return True
            else:
                self._conflict_count += 1
                logger.warning(
                    "Failed to sync transaction %s from %s",
                    envelope.transaction_id,
                    envelope.source_device_id,
                )
                return False
