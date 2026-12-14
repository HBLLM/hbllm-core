"""
Federation Cipher — Ed25519 authenticity and replay-freshness signing.

Note: ``EnvelopeCipher`` provides asymmetric message integrity/authenticity and
bounded replay resistance; confidentiality requires TLS/mTLS at the transport layer.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import time
import uuid
from typing import Any

logger = logging.getLogger(__name__)

try:
    from cryptography.hazmat.primitives.asymmetric import ed25519
except ImportError:
    ed25519 = None  # type: ignore

_MAX_SEEN_ENVELOPES = 4096


class EnvelopeCipher:
    """
    Manages asymmetric Ed25519 key pairs, replay protection, and envelope verification.

    Requires ``cryptography`` in production. Mock SHA-256 signing is disabled unless
    ``allow_mock=True`` is explicitly requested for isolated tests.
    """

    def __init__(
        self,
        private_key_bytes: bytes | None = None,
        *,
        allow_mock: bool = False,
        max_age_s: float = 300.0,
        max_future_skew_s: float = 30.0,
    ) -> None:
        self._private_key: Any = None
        self._public_key: Any = None
        self._allow_mock = bool(allow_mock)
        self._max_age_s = float(max_age_s)
        self._max_future_skew_s = float(max_future_skew_s)
        self._seen_envelopes: dict[str, float] = {}

        if ed25519 is not None:
            if private_key_bytes is not None:
                try:
                    self._private_key = ed25519.Ed25519PrivateKey.from_private_bytes(
                        private_key_bytes
                    )
                    self._public_key = self._private_key.public_key()
                except Exception as exc:
                    raise ValueError(f"Invalid Ed25519 private_key_bytes: {exc}") from exc
            else:
                self._generate_fresh_keypair()
        elif self._allow_mock:
            logger.warning("cryptography absent; explicit allow_mock=True enabled test mock cipher")
        else:
            raise RuntimeError(
                "cryptography package is required for EnvelopeCipher "
                "(pass allow_mock=True only in isolated mock tests)"
            )

    def _generate_fresh_keypair(self) -> None:
        if ed25519 is not None:
            self._private_key = ed25519.Ed25519PrivateKey.generate()
            self._public_key = self._private_key.public_key()

    @property
    def public_key_hex(self) -> str:
        """Get the base64-encoded public key representation."""
        if ed25519 is not None and self._public_key:
            return base64.b64encode(self._public_key.public_bytes_raw()).decode("utf-8")
        if self._allow_mock:
            return base64.b64encode(b"mock_public_key_bytes_128_bit_signing").decode("utf-8")
        raise RuntimeError("EnvelopeCipher has no active Ed25519 public key")

    def export_replay_state(self) -> dict[str, float]:
        """Export non-expired seen-envelope replay tokens for restart persistence."""
        now = time.time()
        self._prune_seen(now)
        return dict(self._seen_envelopes)

    def import_replay_state(self, state: dict[str, float]) -> None:
        """Restore seen-envelope replay tokens after process restart."""
        now = time.time()
        ttl = self._max_age_s + self._max_future_skew_s
        for k, ts in state.items():
            if isinstance(k, str) and isinstance(ts, (int, float)) and not isinstance(ts, bool):
                if math.isfinite(ts) and (now - float(ts)) <= ttl:
                    self._seen_envelopes[k] = float(ts)
        self._prune_seen(now)

    def _prune_seen(self, now: float) -> None:
        ttl = self._max_age_s + self._max_future_skew_s
        expired = [k for k, ts in self._seen_envelopes.items() if (now - ts) > ttl]
        for k in expired:
            self._seen_envelopes.pop(k, None)
        while len(self._seen_envelopes) > _MAX_SEEN_ENVELOPES:
            oldest_key = min(self._seen_envelopes, key=lambda k: self._seen_envelopes[k])
            self._seen_envelopes.pop(oldest_key, None)

    def sign_payload(self, payload: dict[str, Any]) -> str:
        """Sign a dictionary payload and return a base64-encoded signature."""
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if ed25519 is not None and self._private_key:
            signature = self._private_key.sign(serialized)
            return base64.b64encode(signature).decode("utf-8")
        if not self._allow_mock:
            raise RuntimeError("Real cryptography required for EnvelopeCipher.sign_payload")
        h = hashlib.sha256(serialized)
        h.update(b"mock_private_key_fallback")
        return base64.b64encode(h.digest()).decode("utf-8")

    def verify_envelope(
        self,
        sender_public_key_hex: str,
        payload: dict[str, Any],
        signature_b64: str,
        *,
        expected_recipient: str | None = None,
        check_replay: bool = True,
    ) -> bool:
        """
        Verify signature, bounded bidirectional timestamp freshness, recipient, and non-replay.
        """
        raw_ts = payload.get("timestamp")
        if isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)):
            logger.warning("Envelope validation failed: non-numeric timestamp %r", raw_ts)
            return False
        ts = float(raw_ts)
        if not math.isfinite(ts):
            logger.warning("Envelope validation failed: non-finite timestamp %r", raw_ts)
            return False

        now = time.time()
        if (now - ts) > self._max_age_s:
            logger.warning("Envelope validation failed: expired timestamp.")
            return False
        if (ts - now) > self._max_future_skew_s:
            logger.warning("Envelope validation failed: timestamp exceeds allowed future skew.")
            return False

        if expected_recipient is not None and payload.get("recipient") != expected_recipient:
            logger.warning("Envelope validation failed: recipient mismatch.")
            return False

        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        sig_valid = False
        try:
            if ed25519 is not None:
                public_bytes = base64.b64decode(sender_public_key_hex)
                pub_key = ed25519.Ed25519PublicKey.from_public_bytes(public_bytes)
                signature = base64.b64decode(signature_b64)
                pub_key.verify(signature, serialized)
                sig_valid = True
            elif self._allow_mock:
                expected_hash = hashlib.sha256(serialized)
                expected_hash.update(b"mock_private_key_fallback")
                expected = base64.b64encode(expected_hash.digest()).decode("utf-8")
                sig_valid = hmac.compare_digest(signature_b64, expected)
            else:
                return False
        except Exception as e:
            logger.warning("Cryptographic signature validation failed: %s", e)
            return False

        if not sig_valid:
            return False

        if check_replay:
            self._prune_seen(now)
            nonce = str(payload.get("nonce") or "")
            replay_key = hashlib.sha256(
                f"{sender_public_key_hex}|{payload.get('recipient', '')}|{nonce}|{signature_b64}".encode()
            ).hexdigest()
            if replay_key in self._seen_envelopes:
                logger.warning("Envelope validation failed: replay detected.")
                return False
            self._seen_envelopes[replay_key] = now

        return True

    def pack_envelope(
        self, recipient_public_hex: str, topic: str, intent_data: dict[str, Any]
    ) -> dict[str, Any]:
        """Pack intent data into a signed, nonce-stamped, timestamped envelope."""
        payload = {
            "topic": topic,
            "data": intent_data,
            "timestamp": time.time(),
            "nonce": uuid.uuid4().hex,
            "sender": self.public_key_hex,
            "recipient": recipient_public_hex,
        }
        signature = self.sign_payload(payload)
        return {
            "envelope": payload,
            "signature": signature,
        }
