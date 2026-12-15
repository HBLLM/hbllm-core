"""
Trust Chain — Cryptographic governance for HBLLM nodes.

Enables the Owner Node (Root of Trust) to sign joining node certificates,
ensuring that only authorized hardware can participate in the sovereign network.
"""

from __future__ import annotations

import hmac
import logging

from hbllm.security.identity import NodeIdentity

logger = logging.getLogger(__name__)


class TrustChain:
    """
    Manages node certificates and Root of Trust (RoT) signatures.
    """

    def __init__(
        self,
        owner_identity: NodeIdentity | None = None,
        *,
        pinned_owner_public_key_b64: str | None = None,
        require_pinned_owner: bool = False,
    ):
        self._owner_identity = owner_identity
        self._pinned_owner_public_key_b64 = pinned_owner_public_key_b64 or (
            owner_identity.public_key_b64 if owner_identity is not None else None
        )
        self._require_pinned_owner = require_pinned_owner

    @property
    def has_owner(self) -> bool:
        return self._owner_identity is not None

    @property
    def pinned_owner_public_key_b64(self) -> str | None:
        return self._pinned_owner_public_key_b64

    def sign_node_registration(self, node_id: str, public_key_b64: str) -> str:
        """
        Owner Node signs a registration request from a new node.
        """
        if not self._owner_identity:
            raise RuntimeError("Cannot sign registration: Owner identity not set.")

        # Data to sign: node_id + public_key
        payload = f"register:{node_id}:{public_key_b64}"
        signature = self._owner_identity.sign(payload.encode())
        return signature

    def verify_node_registration(
        self,
        node_id: str,
        public_key_b64: str,
        owner_signature_b64: str,
        owner_public_key_b64: str | None = None,
    ) -> bool:
        """
        Verify that a node's registration was signed by the pinned Root-of-Trust Owner.
        """
        if not node_id or not public_key_b64 or not owner_signature_b64:
            return False

        if self._pinned_owner_public_key_b64 is not None:
            if owner_public_key_b64 is not None and not hmac.compare_digest(
                owner_public_key_b64, self._pinned_owner_public_key_b64
            ):
                logger.warning(
                    "[TrustChain] Rejected owner key mismatch during verification for node '%s'",
                    node_id,
                )
                return False
            effective_owner_key = self._pinned_owner_public_key_b64
        else:
            if self._require_pinned_owner or not owner_public_key_b64:
                return False
            effective_owner_key = owner_public_key_b64

        payload = f"register:{node_id}:{public_key_b64}"
        return NodeIdentity.verify(
            public_key_b64=effective_owner_key,
            data=payload.encode(),
            signature_b64=owner_signature_b64,
        )
