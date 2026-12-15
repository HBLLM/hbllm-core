from __future__ import annotations

"""Per-tier commit authority (WP6.4).

Grants are opaque kernel-issued capabilities: ``grant_id`` is a random
``secrets.token_hex(16)`` minted only by :class:`CommitAuthorityRegistry`.
A transaction carries the grant id in ``metadata["commit_grant"]``; the
ConstitutionalVerifier asks the registry whether that id authorizes the
workspace's tier. Self-declared author strings are not consulted.
"""

import hashlib
import hmac
import json
import secrets
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from hbllm.hcir.tier_types import WorkspaceTier

if TYPE_CHECKING:
    from hbllm.hcir.context import HCIRExecutionContext
    from hbllm.hcir.kernel.governance.policies.migration_policy import MigrationMode
    from hbllm.hcir.kernel.transaction_envelope import (
        CognitiveAuthorityChain,
        KernelTransactionEnvelope,
    )
    from hbllm.hcir.workspace import BranchMode


@dataclass(frozen=True)
class CommitGrant:
    """Immutable commit capability issued by the authority registry."""

    grant_id: str  # secrets.token_hex(16), issued only by the registry
    holder: str  # stage/subsystem name, for audit
    tiers: frozenset[WorkspaceTier]
    system_scope: bool = False  # authorizes writes to SYSTEM-security nodes/edges


@dataclass
class CommitAuthorityRegistry:
    """Issues, revokes, and adjudicates per-tier commit grants and signed envelopes."""

    _grants: dict[str, CommitGrant] = field(default_factory=dict)
    _hmac_secret: bytes = field(
        default_factory=lambda: secrets.token_bytes(32),
        repr=False,
    )

    def issue(
        self,
        holder: str,
        tiers: Iterable[WorkspaceTier],
        *,
        system_scope: bool = False,
    ) -> CommitGrant:
        grant = CommitGrant(
            grant_id=secrets.token_hex(16),
            holder=holder,
            tiers=frozenset(tiers),
            system_scope=system_scope,
        )
        self._grants[grant.grant_id] = grant
        return grant

    def revoke(self, grant_id: str) -> None:
        self._grants.pop(grant_id, None)

    def authorizes(self, grant_id: str | None, tier: WorkspaceTier) -> bool:
        """WORKING is always open; other tiers require a live grant."""
        if tier == WorkspaceTier.WORKING:
            return True
        if grant_id is None:
            return False
        grant = self._grants.get(grant_id)
        return grant is not None and tier in grant.tiers

    def authorizes_system(self, grant_id: str | None) -> bool:
        """Whether a live grant carries explicit system-scope authority."""
        if grant_id is None:
            return False
        grant = self._grants.get(grant_id)
        return grant is not None and grant.system_scope

    @staticmethod
    def _envelope_signing_bytes(envelope: Any) -> bytes:
        exec_ctx = getattr(envelope, "execution_context", None)
        chain = getattr(envelope, "authority_chain", None)
        tenant_scope = getattr(exec_ctx, "tenant_scope", None)
        meta = getattr(envelope, "metadata", None) or {}
        authority_grant = meta.get("authority_grant") if isinstance(meta, dict) else None
        branch_mode = getattr(envelope, "branch_mode", "")
        migration_mode = getattr(envelope, "migration_mode", "")
        payload = {
            "ctx_tenant": getattr(tenant_scope, "tenant_id", None),
            "principal_id": getattr(exec_ctx, "principal_id", None),
            "requestor": getattr(chain, "requestor", None),
            "chain_tenant": getattr(chain, "tenant", None),
            "executive": getattr(chain, "executive", None),
            "kernel": getattr(chain, "kernel", None),
            "capability": getattr(chain, "capability", None),
            "actuator": getattr(chain, "actuator", None),
            "capability_name": getattr(envelope, "capability_name", None),
            "branch_mode": getattr(branch_mode, "value", branch_mode),
            "migration_mode": getattr(migration_mode, "value", migration_mode),
            "timestamp": round(float(getattr(envelope, "timestamp", 0.0)), 6),
            "authority_grant": authority_grant,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def seal_envelope(self, envelope: KernelTransactionEnvelope) -> KernelTransactionEnvelope:
        """Bind an envelope to this registry using a kernel HMAC-SHA256 authority token."""
        token = hmac.new(
            self._hmac_secret,
            self._envelope_signing_bytes(envelope),
            hashlib.sha256,
        ).hexdigest()
        envelope.authority_token = token
        return envelope

    def issue_envelope(
        self,
        execution_context: HCIRExecutionContext,
        *,
        authority_chain: CognitiveAuthorityChain | None = None,
        capability_name: str = "system.transaction",
        branch_mode: BranchMode | None = None,
        migration_mode: MigrationMode | None = None,
        grant_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KernelTransactionEnvelope:
        """Mint and cryptographically seal a KernelTransactionEnvelope."""
        from hbllm.hcir.kernel.governance.policies.migration_policy import MigrationMode as _MM
        from hbllm.hcir.kernel.transaction_envelope import (
            CognitiveAuthorityChain as _Chain,
        )
        from hbllm.hcir.kernel.transaction_envelope import (
            KernelTransactionEnvelope as _Envelope,
        )
        from hbllm.hcir.workspace import BranchMode as _BM

        meta = dict(metadata or {})
        if grant_id is not None:
            if grant_id not in self._grants:
                raise PermissionError(f"Unknown or revoked authority grant '{grant_id}'")
            meta["authority_grant"] = grant_id
        chain = authority_chain or _Chain(tenant=execution_context.tenant_scope.tenant_id)
        env = _Envelope(
            execution_context=execution_context,
            authority_chain=chain,
            capability_name=capability_name,
            branch_mode=branch_mode if branch_mode is not None else _BM.LIVE,
            migration_mode=migration_mode if migration_mode is not None else _MM.HYBRID,
            metadata=meta,
        )
        return self.seal_envelope(env)

    def verify_envelope(self, envelope: Any) -> bool:
        """Verify that an envelope carries a valid, un-tampered kernel authority token."""
        token = getattr(envelope, "authority_token", None)
        if not isinstance(token, str) or not token:
            return False
        meta = getattr(envelope, "metadata", None)
        if isinstance(meta, dict):
            grant_id = meta.get("authority_grant")
            if grant_id is not None and grant_id not in self._grants:
                return False
        expected = hmac.new(
            self._hmac_secret,
            self._envelope_signing_bytes(envelope),
            hashlib.sha256,
        ).hexdigest()
        return hmac.compare_digest(token, expected)
