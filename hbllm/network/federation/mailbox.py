"""
Federated Mailbox — Sandbox inbox for incoming intent envelopes.
"""

from __future__ import annotations

import logging
from typing import Any

from hbllm.network.federation.cipher import EnvelopeCipher
from hbllm.network.federation.firewall import FederatedFirewall, FederationSecurityError
from hbllm.network.messages import Message, MessageType

logger = logging.getLogger(__name__)


class FederatedMailbox:
    """
    Sovereign mailbox gateway that accepts, authenticates, authorizes, and filters intent envelopes.

    Enforces registered peer authorization, recipient binding, topic allowlisting,
    EnvelopeCipher verification/replay protection, and FederatedFirewall audits before
    dispatching to the local MessageBus.
    """

    def __init__(
        self,
        bus: Any = None,
        cipher: EnvelopeCipher | None = None,
        embedder: Any = None,
        *,
        allowed_topics: frozenset[str] = frozenset({"external.event"}),
        allowed_topic_prefixes: tuple[str, ...] = ("federation.", "external."),
    ) -> None:
        self.bus = bus
        self.cipher = cipher or EnvelopeCipher()
        self.embedder = embedder
        self.peer_public_keys: dict[str, str] = {}  # alias -> public_key_b64/hex
        self._key_to_alias: dict[str, str] = {}
        self._peer_allowed_topics: dict[str, frozenset[str]] = {}
        self._peer_allowed_tenants: dict[str, frozenset[str]] = {}
        self._allowed_topics = frozenset(allowed_topics)
        self._allowed_topic_prefixes = tuple(allowed_topic_prefixes)

        # Simple schema keys for standard task intent payloads
        self.intent_schema_keys = {"task_description", "context_query", "code_payload"}

    def register_peer(
        self,
        alias: str,
        public_key_hex: str,
        *,
        allowed_topics: frozenset[str] | set[str] | None = None,
        allowed_tenants: frozenset[str] | set[str] | None = None,
    ) -> None:
        """Register a trusted external peer's public key and optional topic/tenant scopes."""
        prev_key = self.peer_public_keys.get(alias)
        if prev_key and prev_key != public_key_hex:
            self._key_to_alias.pop(prev_key, None)
        self.peer_public_keys[alias] = public_key_hex
        self._key_to_alias[public_key_hex] = alias
        if allowed_topics is not None:
            self._peer_allowed_topics[alias] = frozenset(allowed_topics)
        else:
            self._peer_allowed_topics.pop(alias, None)
        if allowed_tenants is not None:
            self._peer_allowed_tenants[alias] = frozenset(allowed_tenants)
        else:
            self._peer_allowed_tenants.pop(alias, None)
        logger.info("Registered federated peer alias '%s' -> %s...", alias, public_key_hex[:12])

    def revoke_peer(self, alias: str) -> bool:
        """Revoke a previously trusted federated peer alias."""
        key = self.peer_public_keys.pop(alias, None)
        self._peer_allowed_topics.pop(alias, None)
        self._peer_allowed_tenants.pop(alias, None)
        if key is None:
            return False
        if self._key_to_alias.get(key) == alias:
            self._key_to_alias.pop(key, None)
        return True

    def _is_topic_allowed(self, topic: str) -> bool:
        return bool(topic) and (
            topic in self._allowed_topics or topic.startswith(self._allowed_topic_prefixes)
        )

    async def receive_envelope(self, envelope_package: dict[str, Any]) -> dict[str, Any]:
        """Receive, authenticate, authorize, audit, and dispatch an incoming envelope."""
        envelope = envelope_package.get("envelope")
        signature = envelope_package.get("signature")

        if not isinstance(envelope, dict) or not signature:
            logger.error(
                "Envelope validation failed: Missing payload or signature envelope structure."
            )
            return {"status": "error", "reason": "Malformed payload packaging structure."}

        sender_key = envelope.get("sender")
        if not isinstance(sender_key, str) or not sender_key:
            logger.error("Envelope validation failed: Missing sender key provenance.")
            return {"status": "error", "reason": "Missing sender cryptographic identifier."}

        # 1. Peer authorization check against authoritative peer registry
        peer_alias = self._key_to_alias.get(sender_key)
        if peer_alias is None or self.peer_public_keys.get(peer_alias) != sender_key:
            logger.warning("Envelope rejected: unregistered or revoked sender key.")
            return {"status": "error", "reason": "Unauthorized or unregistered federated peer."}

        # 2. Recipient binding and cryptographic signature + replay verification
        local_recipient = self.cipher.public_key_hex
        if envelope.get("recipient") != local_recipient:
            logger.warning("Envelope rejected: recipient does not match local mailbox identity.")
            return {"status": "error", "reason": "Envelope recipient mismatch."}

        is_valid = self.cipher.verify_envelope(
            sender_key,
            envelope,
            signature,
            expected_recipient=local_recipient,
            check_replay=False,
        )
        if not is_valid:
            logger.error(
                "Envelope validation failed: Invalid signature, timestamp skew, or recipient."
            )
            return {"status": "error", "reason": "Cryptographic signature validation failure."}

        # 3. Topic and peer-scoped tenant authorization
        topic = str(envelope.get("topic") or "external.event")
        if not self._is_topic_allowed(topic):
            logger.warning("Envelope rejected: disallowed federation topic '%s'.", topic)
            return {"status": "error", "reason": f"Disallowed federated topic '{topic}'."}
        peer_topics = self._peer_allowed_topics.get(peer_alias)
        if peer_topics is not None and topic not in peer_topics:
            logger.warning(
                "Envelope rejected: topic '%s' disallowed for peer '%s'.", topic, peer_alias
            )
            return {
                "status": "error",
                "reason": f"Peer '{peer_alias}' unauthorized for topic '{topic}'.",
            }

        envelope_tenant = str(envelope.get("tenant_id") or "")
        peer_tenants = self._peer_allowed_tenants.get(peer_alias)
        if peer_tenants is not None and (
            not envelope_tenant or envelope_tenant not in peer_tenants
        ):
            logger.warning(
                "Envelope rejected: tenant '%s' disallowed for peer '%s'.",
                envelope_tenant,
                peer_alias,
            )
            return {
                "status": "error",
                "reason": f"Peer '{peer_alias}' unauthorized for tenant '{envelope_tenant}'.",
            }

        # 4. Payload quarantine sanitization
        intent_data = envelope.get("data")
        if not isinstance(intent_data, dict):
            logger.error(
                "Envelope validation failed: Quarantined intent payload must be a dictionary."
            )
            return {"status": "error", "reason": "Invalid payload dictionary format."}

        sanitized_data = FederatedFirewall.sanitize_payload_structure(
            intent_data, self.intent_schema_keys
        )

        # 5. Security gates audits
        try:
            for text_field in ("task_description", "context_query"):
                if text_field in sanitized_data:
                    FederatedFirewall.audit_text_field(
                        text_field, sanitized_data[text_field], embedder=self.embedder
                    )

            if "code_payload" in sanitized_data:
                FederatedFirewall.audit_python_code("code_payload", sanitized_data["code_payload"])
        except FederationSecurityError as fse:
            logger.warning("Threat Shield Triggered: Federation Security Error: %s", fse)
            return {"status": "blocked", "reason": str(fse)}

        # 6. Check bus availability, record atomic replay admission, and publish
        if self.bus is None:
            logger.error("Federated envelope rejected: no local MessageBus attached.")
            return {"status": "unavailable", "reason": "No local MessageBus attached."}
        if getattr(self.bus, "_running", True) is False:
            logger.warning("Federated envelope rejected: local MessageBus is not running.")
            return {"status": "unavailable", "reason": "Local MessageBus is not running."}

        if not self.cipher.admit_replay(sender_key, envelope, signature):
            logger.error("Envelope validation failed: replay or saturated replay cache.")
            return {"status": "error", "reason": "Replay validation failure."}

        try:
            internal_msg = Message(
                type=MessageType.EVENT,
                source_node_id=f"federation_peer:{peer_alias}",
                tenant_id=envelope_tenant or "default",
                topic=topic,
                is_security_cleared=False,
                payload={
                    "peer_alias": peer_alias,
                    "sender": sender_key,
                    "data": sanitized_data,
                    "timestamp": envelope.get("timestamp"),
                },
            )
            if hasattr(self.bus, "_publish_admitted"):
                admitted = await self.bus._publish_admitted(topic, internal_msg)
                if admitted is None:
                    self.cipher.release_replay(sender_key, envelope, signature)
                    return {
                        "status": "rejected",
                        "reason": "Local MessageBus rejected or dropped the federated message.",
                    }
            else:
                ack = await self.bus.publish(topic, internal_msg)
                if not (ack is True or isinstance(ack, Message)):
                    self.cipher.release_replay(sender_key, envelope, signature)
                    return {
                        "status": "unacknowledged",
                        "reason": "Local MessageBus did not acknowledge message admission.",
                    }
        except Exception as e:
            self.cipher.release_replay(sender_key, envelope, signature)
            logger.error("Failed to publish federated message onto local bus: %s", e)
            return {"status": "error", "reason": f"Bus publish failed: {e}"}

        return {
            "status": "success",
            "message": "Payload verified, scanned, and successfully queued for internal processing.",
            "recipient": local_recipient,
            "peer_alias": peer_alias,
        }
