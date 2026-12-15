from __future__ import annotations

import base64
import logging
import os
import uuid
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

logger = logging.getLogger(__name__)


def _load_ed25519_key(raw: bytes) -> ed25519.Ed25519PrivateKey:
    """Load an Ed25519 private key in PKCS8 PEM or legacy OpenSSH format; fail closed."""
    key: object
    try:
        key = serialization.load_pem_private_key(raw, password=None)
    except ValueError:
        key = serialization.load_ssh_private_key(raw, password=None)
    if not isinstance(key, ed25519.Ed25519PrivateKey):
        raise ValueError("Key file does not contain an Ed25519 private key")
    return key


class NodeIdentity:
    """
    Manages the Ed25519 identity of an HBLLM node.
    Used for signing and verifying messages across the distributed swarm.
    """

    def __init__(self, private_key: ed25519.Ed25519PrivateKey):
        self._private_key = private_key
        self._public_key = private_key.public_key()

    @classmethod
    def generate(cls) -> NodeIdentity:
        """Create a brand new identity."""
        return cls(ed25519.Ed25519PrivateKey.generate())

    @classmethod
    def load_or_create(cls, key_path: str | Path) -> NodeIdentity:
        """Load identity from disk or atomically create a new PKCS8 identity if missing.

        Supports both PKCS8 PEM and legacy OpenSSH key files on load, and fails
        closed on corrupt or invalid existing files rather than rotating silently.
        """
        p = Path(key_path)
        if p.exists():
            return cls(_load_ed25519_key(p.read_bytes()))

        identity = cls.generate()
        pem_bytes = identity._private_key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.PKCS8,
            encryption_algorithm=serialization.NoEncryption(),
        )
        p.parent.mkdir(parents=True, exist_ok=True)
        temp_path = p.with_name(f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        fd = os.open(str(temp_path), flags, 0o600)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(pem_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.chmod(temp_path, 0o600)
            try:
                os.link(str(temp_path), str(p))
            except FileExistsError:
                # Concurrent initializer published the key first — load and fail closed if invalid.
                return cls(_load_ed25519_key(p.read_bytes()))
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError as cleanup_err:
                logger.debug("Failed to unlink temporary key file %s: %s", temp_path, cleanup_err)
        logger.info("Generated new node identity at %s", key_path)
        return identity

    @property
    def public_key_bytes(self) -> bytes:
        """Public key in Raw format."""
        return self._public_key.public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    @property
    def public_key_b64(self) -> str:
        """Base64 encoded public key for registration."""
        return base64.b64encode(self.public_key_bytes).decode()

    def sign(self, data: bytes) -> str:
        """Sign binary data. Returns Base64 signature."""
        sig = self._private_key.sign(data)
        return base64.b64encode(sig).decode()

    @staticmethod
    def verify(public_key_b64: str, data: bytes, signature_b64: str) -> bool:
        """Verify a signature against a Base64 public key."""
        try:
            pub_bytes = base64.b64decode(public_key_b64)
            sig_bytes = base64.b64decode(signature_b64)
            pub_key = ed25519.Ed25519PublicKey.from_public_bytes(pub_bytes)
            pub_key.verify(sig_bytes, data)
            return True
        except Exception:
            return False
