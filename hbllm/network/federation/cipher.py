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
from pathlib import Path
from typing import Any

from hbllm.persistence.sqlite_profiles import open_connection

logger = logging.getLogger(__name__)

try:
    from cryptography.hazmat.primitives.asymmetric import ed25519
except ImportError:
    ed25519 = None  # type: ignore

_MAX_SEEN_ENVELOPES = 4096


class SQLiteReplayLedger:
    """Durable SQLite-backed atomic replay admission ledger for federated envelopes."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS federation_replay_ledger (
                    replay_key TEXT PRIMARY KEY,
                    expires_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'claimed'
                )
                """
            )
            cols = {
                row[1]
                for row in conn.execute("PRAGMA table_info(federation_replay_ledger)").fetchall()
            }
            if "status" not in cols:
                conn.execute(
                    "ALTER TABLE federation_replay_ledger ADD COLUMN status TEXT NOT NULL DEFAULT 'claimed'"
                )

    def _connect(self) -> Any:
        return open_connection(
            self._db_path,
            profile="event_log",
            isolation_level=None,
        )

    def check_and_record(self, replay_key: str, now: float, ttl: float) -> bool:
        """Atomically admit an unseen key or reject replay across restarts."""
        expires_at = now + ttl
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute("DELETE FROM federation_replay_ledger WHERE expires_at < ?", (now,))
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO federation_replay_ledger (replay_key, expires_at, status) "
                    "VALUES (?, ?, 'claimed')",
                    (replay_key, expires_at),
                )
                conn.execute("COMMIT")
                return cursor.rowcount == 1
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def release(self, replay_key: str) -> None:
        """Release a claimed replay token ONLY when outcome is known pre-enqueue rejection."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "DELETE FROM federation_replay_ledger "
                    "WHERE replay_key = ? AND status = 'claimed'",
                    (replay_key,),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def mark_status(self, replay_key: str, status: str) -> None:
        """Persist replay admission state ('claimed', 'accepted', or 'unknown')."""
        if status not in {"claimed", "accepted", "unknown"}:
            raise ValueError(f"Unsupported replay status: {status!r}")
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    "UPDATE federation_replay_ledger SET status = ? WHERE replay_key = ?",
                    (status, replay_key),
                )
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise

    def get_status(self, replay_key: str) -> str | None:
        """Return persisted replay state for *replay_key*, if present."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT status FROM federation_replay_ledger WHERE replay_key = ?",
                (replay_key,),
            ).fetchone()
            return str(row[0]) if row is not None else None

    def list_pending_recovery(self) -> list[tuple[str, str]]:
        """List non-accepted replay entries requiring recovery inspection after restart."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT replay_key, status FROM federation_replay_ledger "
                "WHERE status IN ('claimed', 'unknown')"
            ).fetchall()
            return [(str(r[0]), str(r[1])) for r in rows]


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
        max_seen_envelopes: int = _MAX_SEEN_ENVELOPES,
        replay_store: SQLiteReplayLedger | Any | None = None,
    ) -> None:
        self._private_key: Any = None
        self._public_key: Any = None
        self._allow_mock = bool(allow_mock)
        self._max_age_s = float(max_age_s)
        self._max_future_skew_s = float(max_future_skew_s)
        self._max_seen_envelopes = max(1, int(max_seen_envelopes))
        self._replay_store = replay_store
        self._seen_envelopes: dict[str, float] = {}
        self._seen_statuses: dict[str, str] = {}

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
        """Remove strictly expired entries; never evict live unexpired replay tokens."""
        ttl = self._max_age_s + self._max_future_skew_s
        expired = [k for k, ts in self._seen_envelopes.items() if (now - ts) > ttl]
        for k in expired:
            self._seen_envelopes.pop(k, None)
            self._seen_statuses.pop(k, None)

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
        try:
            sig_bytes = base64.b64decode(signature_b64, validate=True)
        except Exception as e:
            logger.warning("Envelope validation failed: malformed signature encoding (%s)", e)
            return False

        sig_valid = False
        try:
            if ed25519 is not None:
                public_bytes = base64.b64decode(sender_public_key_hex, validate=True)
                pub_key = ed25519.Ed25519PublicKey.from_public_bytes(public_bytes)
                pub_key.verify(sig_bytes, serialized)
                sig_valid = True
            elif self._allow_mock:
                expected_hash = hashlib.sha256(serialized)
                expected_hash.update(b"mock_private_key_fallback")
                expected = base64.b64encode(expected_hash.digest()).decode("utf-8")
                sig_valid = hmac.compare_digest(
                    base64.b64encode(sig_bytes).decode("utf-8"), expected
                )
            else:
                return False
        except Exception as e:
            logger.warning("Cryptographic signature validation failed: %s", e)
            return False

        if not sig_valid:
            return False

        if check_replay:
            return self.admit_replay(sender_public_key_hex, payload, sig_bytes, now=now)

        return True

    def _compute_replay_key(
        self,
        sender_public_key_hex: str,
        payload: dict[str, Any],
        signature: str | bytes,
    ) -> str | None:
        if isinstance(signature, bytes):
            sig_bytes = signature
        else:
            try:
                sig_bytes = base64.b64decode(signature, validate=True)
            except Exception:
                return None
        if "nonce" in payload:
            raw_nonce = payload.get("nonce")
            if not isinstance(raw_nonce, str) or not raw_nonce.strip():
                logger.warning("Envelope validation failed: invalid empty replay nonce.")
                return None
            nonce = raw_nonce
        else:
            nonce = ""
        return hashlib.sha256(
            f"{sender_public_key_hex}|{payload.get('recipient', '')}|{nonce}|{sig_bytes.hex()}".encode()
        ).hexdigest()

    def compute_envelope_id(
        self,
        sender_public_key_hex: str,
        payload: dict[str, Any],
        signature: str | bytes,
    ) -> str | None:
        """Return the canonical peer-scoped envelope identity for idempotent downstream handling."""
        return self._compute_replay_key(sender_public_key_hex, payload, signature)

    def mark_replay_status(
        self,
        sender_public_key_hex: str,
        payload: dict[str, Any],
        signature: str | bytes,
        status: str,
    ) -> None:
        """Record admission disposition ('claimed', 'accepted', or 'unknown') for an envelope."""
        if status not in {"claimed", "accepted", "unknown"}:
            raise ValueError(f"Unsupported replay status: {status!r}")
        replay_key = self._compute_replay_key(sender_public_key_hex, payload, signature)
        if replay_key is None:
            return
        if self._replay_store is not None and hasattr(self._replay_store, "mark_status"):
            self._replay_store.mark_status(replay_key, status)
        elif replay_key in self._seen_envelopes:
            self._seen_statuses[replay_key] = status

    def get_replay_status(
        self,
        sender_public_key_hex: str,
        payload: dict[str, Any],
        signature: str | bytes,
    ) -> str | None:
        """Query recorded admission disposition for an envelope."""
        replay_key = self._compute_replay_key(sender_public_key_hex, payload, signature)
        if replay_key is None:
            return None
        if self._replay_store is not None and hasattr(self._replay_store, "get_status"):
            return self._replay_store.get_status(replay_key)
        return self._seen_statuses.get(replay_key)

    def release_replay(
        self,
        sender_public_key_hex: str,
        payload: dict[str, Any],
        signature: str | bytes,
    ) -> None:
        """Release a claimed replay token only when known pre-enqueue rejection occurred."""
        replay_key = self._compute_replay_key(sender_public_key_hex, payload, signature)
        if replay_key is None:
            return
        if self._replay_store is not None and hasattr(self._replay_store, "release"):
            self._replay_store.release(replay_key)
        elif self._seen_statuses.get(replay_key, "claimed") == "claimed":
            self._seen_envelopes.pop(replay_key, None)
            self._seen_statuses.pop(replay_key, None)

    def admit_replay(
        self,
        sender_public_key_hex: str,
        payload: dict[str, Any],
        signature: str | bytes,
        *,
        now: float | None = None,
    ) -> bool:
        """Validate nonce rules and atomically record an envelope's replay token."""
        cur_now = time.time() if now is None else now
        replay_key = self._compute_replay_key(sender_public_key_hex, payload, signature)
        if replay_key is None:
            return False
        ttl = self._max_age_s + self._max_future_skew_s
        if self._replay_store is not None:
            if not self._replay_store.check_and_record(replay_key, cur_now, ttl):
                logger.warning("Envelope validation failed: durable replay detected.")
                return False
        else:
            self._prune_seen(cur_now)
            if replay_key in self._seen_envelopes:
                logger.warning("Envelope validation failed: replay detected.")
                return False
            if len(self._seen_envelopes) >= self._max_seen_envelopes:
                logger.warning(
                    "Envelope replay cache saturated (%d entries); rejecting admission fail-closed.",
                    len(self._seen_envelopes),
                )
                return False
            self._seen_envelopes[replay_key] = cur_now
            self._seen_statuses[replay_key] = "claimed"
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
