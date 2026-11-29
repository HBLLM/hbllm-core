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

import hmac
import logging
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.delta_transport import (
    _check_timestamp,
    _NonceCache,
    _require_secret,
    _sign_payload,
)
from hbllm.hcir.identity import HCIRObjectID
from hbllm.hcir.transactions import (
    HCIRTransaction,
    TransactionAnnotation,
    TransactionOperation,
)
from hbllm.hcir.types import Provenance
from hbllm.hcir.workspace import HCIRWorkspaceState

logger = logging.getLogger(__name__)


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
    ) -> None:
        self._device_id = device_id
        self._secret = _require_secret(secret_key)
        self._synced_tx_ids: set[str] = set()
        self._nonces = _NonceCache()
        self._conflict_count: int = 0

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def synced_count(self) -> int:
        return len(self._synced_tx_ids)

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

        Only committed transactions should be exported.
        """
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

        Verifies HMAC signature, timestamp freshness, nonce replay, tenant
        match, deduplicates, and commits through the target workspace's own
        ``transaction_manager``.
        """
        # Verify signature (constant-time comparison)
        expected_sig = envelope.compute_signature(self._secret)
        if not hmac.compare_digest(envelope.signature, expected_sig):
            logger.warning("Envelope %s signature mismatch", envelope.envelope_id)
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

        # Deduplicate
        if envelope.transaction_id in self._synced_tx_ids:
            logger.debug("Transaction %s already synced", envelope.transaction_id)
            return True

        # Reconstruct operations
        ops = []
        for op_data in envelope.operations:
            ops.append(TransactionOperation.model_validate(op_data))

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
            self._synced_tx_ids.add(envelope.transaction_id)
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
