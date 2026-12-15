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
import time
from collections.abc import Iterable, Sequence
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


def canonical_transaction_binding(transaction: Any) -> str:
    """Compute canonical SHA-256 digest of a transaction's payload and commit grant."""
    ops_payload: list[dict[str, Any]] = []
    for op in getattr(transaction, "operations", ()) or ():
        raw_op = getattr(op, "op", "")
        ops_payload.append(
            {
                "op": str(getattr(raw_op, "value", raw_op)),
                "node_id": getattr(op, "node_id", None),
                "edge_id": getattr(op, "edge_id", None),
                "node_data": getattr(op, "node_data", None),
                "edge_data": getattr(op, "edge_data", None),
                "changes": getattr(op, "changes", None),
            }
        )
    meta = getattr(transaction, "metadata", None)
    commit_grant = meta.get("commit_grant") if isinstance(meta, dict) else None
    payload = {
        "author": str(getattr(transaction, "author", "")),
        "tenant_id": str(getattr(transaction, "tenant_id", "")),
        "commit_grant": commit_grant,
        "operations": ops_payload,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def workspace_identity(workspace: Any) -> str:
    """Return canonical binding key ``<tenant>:<branch>:<mode>`` for a workspace."""
    tenant = str(getattr(workspace, "tenant_id", "") or "default")
    branch = str(getattr(workspace, "branch_name", "") or "main")
    bmode = getattr(workspace, "branch_mode", "live")
    mode_val = str(getattr(bmode, "value", bmode))
    return f"{tenant}:{branch}:{mode_val}"


@dataclass
class CommitAuthorityRegistry:
    """Issues, revokes, and adjudicates per-tier commit grants and signed envelopes."""

    _grants: dict[str, CommitGrant] = field(default_factory=dict)
    _hmac_secret: bytes = field(
        default_factory=lambda: secrets.token_bytes(32),
        repr=False,
    )
    _used_nonces: dict[str, float] = field(default_factory=dict, repr=False)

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
        exp = getattr(envelope, "expires_at", None)
        payload = {
            "ctx_tenant": getattr(tenant_scope, "tenant_id", None),
            "ctx_user": getattr(tenant_scope, "user_id", None),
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
            "expires_at": None if exp is None else round(float(exp), 6),
            "nonce": str(getattr(envelope, "nonce", "") or ""),
            "workspace_id": str(getattr(envelope, "workspace_id", "") or ""),
            "tx_digest": str(getattr(envelope, "tx_digest", "") or ""),
            "authority_scope": str(getattr(envelope, "authority_scope", "transaction") or ""),
            "authority_grant": authority_grant,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def _prune_nonces(self, now: float) -> None:
        if len(self._used_nonces) > 10_000:
            expired = [k for k, exp in self._used_nonces.items() if exp > 0.0 and exp < now]
            for k in expired:
                self._used_nonces.pop(k, None)
            while len(self._used_nonces) > 10_000:
                oldest_key = next(iter(self._used_nonces))
                self._used_nonces.pop(oldest_key, None)

    def seal_envelope(self, envelope: KernelTransactionEnvelope) -> KernelTransactionEnvelope:
        """Bind an envelope to this registry using a kernel HMAC-SHA256 authority token."""
        if not getattr(envelope, "nonce", ""):
            envelope.nonce = secrets.token_hex(16)
        if getattr(envelope, "expires_at", None) is None:
            envelope.expires_at = float(getattr(envelope, "timestamp", time.time())) + 300.0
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
        transaction: Any | None = None,
        workspace: Any | None = None,
        ttl_seconds: float | None = 300.0,
        authority_scope: str | None = None,
        nonce: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KernelTransactionEnvelope:
        """Mint and cryptographically seal a transaction- or session-scoped KernelTransactionEnvelope."""
        from hbllm.hcir.kernel.governance.policies.migration_policy import MigrationMode as _MM
        from hbllm.hcir.kernel.transaction_envelope import (
            CognitiveAuthorityChain as _Chain,
        )
        from hbllm.hcir.kernel.transaction_envelope import (
            KernelTransactionEnvelope as _Envelope,
        )
        from hbllm.hcir.workspace import BranchMode as _BM

        eff_scope = authority_scope or ("transaction" if transaction is not None else "session")
        if eff_scope not in ("transaction", "session"):
            raise ValueError(f"Unsupported authority_scope: {eff_scope!r}")
        if eff_scope == "transaction" and transaction is None:
            raise ValueError("transaction-scoped envelope requires explicit transaction binding")

        meta = dict(metadata or {})
        tx_meta = getattr(transaction, "metadata", None) if transaction is not None else None
        tx_grant = tx_meta.get("commit_grant") if isinstance(tx_meta, dict) else None
        if grant_id is not None and tx_grant is not None and grant_id != tx_grant:
            raise PermissionError(
                f"Envelope grant_id '{grant_id}' conflicts with transaction commit_grant '{tx_grant}'"
            )
        eff_grant = grant_id if grant_id is not None else tx_grant
        if eff_grant is not None:
            if eff_grant not in self._grants:
                raise PermissionError(f"Unknown or revoked authority grant '{eff_grant}'")
            meta["authority_grant"] = eff_grant

        ws_id = workspace_identity(workspace) if workspace is not None else ""
        ws_bmode = getattr(workspace, "branch_mode", None) if workspace is not None else None
        eff_bmode = branch_mode if branch_mode is not None else (ws_bmode or _BM.LIVE)
        tx_digest = canonical_transaction_binding(transaction) if transaction is not None else ""
        now = time.time()
        expires_at = (now + float(ttl_seconds)) if ttl_seconds is not None else None
        chain = authority_chain or _Chain(tenant=execution_context.tenant_scope.tenant_id)
        env = _Envelope(
            execution_context=execution_context,
            authority_chain=chain,
            capability_name=capability_name,
            branch_mode=eff_bmode,
            migration_mode=migration_mode if migration_mode is not None else _MM.HYBRID,
            timestamp=now,
            metadata=meta,
            workspace_id=ws_id,
            tx_digest=tx_digest,
            nonce=nonce or secrets.token_hex(16),
            expires_at=expires_at,
            authority_scope=eff_scope,
        )
        return self.seal_envelope(env)

    def verify_envelope(
        self,
        envelope: Any,
        *,
        transaction: Any | None = None,
        workspace: Any | None = None,
        consume_nonce: bool = False,
    ) -> bool:
        """Verify HMAC signature, freshness, grant liveness, workspace/tx binding, and replay protection."""
        token = getattr(envelope, "authority_token", None)
        if not isinstance(token, str) or not token:
            return False
        expected = hmac.new(
            self._hmac_secret,
            self._envelope_signing_bytes(envelope),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(token, expected):
            return False

        scope = str(getattr(envelope, "authority_scope", "transaction") or "")
        if scope not in ("transaction", "session"):
            return False

        now = time.time()
        ts = float(getattr(envelope, "timestamp", 0.0) or 0.0)
        if ts > now + 60.0:
            return False
        exp = getattr(envelope, "expires_at", None)
        if exp is None or now > float(exp):
            return False

        meta = getattr(envelope, "metadata", None)
        env_grant = meta.get("authority_grant") if isinstance(meta, dict) else None
        if env_grant is not None and env_grant not in self._grants:
            return False

        if workspace is not None:
            bound_ws = str(getattr(envelope, "workspace_id", "") or "")
            if bound_ws and bound_ws != workspace_identity(workspace):
                return False

        if transaction is not None:
            tx_meta = getattr(transaction, "metadata", None)
            tx_grant = tx_meta.get("commit_grant") if isinstance(tx_meta, dict) else None
            if tx_grant is not None and tx_grant != env_grant:
                return False
            tx_digest = str(getattr(envelope, "tx_digest", "") or "")
            if scope == "transaction" and not tx_digest:
                return False
            if tx_digest and tx_digest != canonical_transaction_binding(transaction):
                return False

        nonce = str(getattr(envelope, "nonce", "") or "")
        if scope == "transaction":
            if not nonce or nonce in self._used_nonces:
                return False
            if consume_nonce:
                self._prune_nonces(now)
                self._used_nonces[nonce] = float(exp)
        return True

    def consume_envelope_nonce(self, envelope: Any) -> bool:
        """Mark a single-use transaction envelope nonce as spent."""
        scope = str(getattr(envelope, "authority_scope", "transaction") or "")
        if scope != "transaction":
            return True
        nonce = str(getattr(envelope, "nonce", "") or "")
        if not nonce or nonce in self._used_nonces:
            return False
        now = time.time()
        self._prune_nonces(now)
        exp = getattr(envelope, "expires_at", None)
        self._used_nonces[nonce] = float(exp) if exp is not None else (now + 300.0)
        return True


def commit_authenticated_operations(
    workspace: Any,
    operations: Sequence[Any],
    *,
    tenant_id: str,
    principal_id: str,
    author: str,
    capability_name: str,
    metadata: dict[str, Any] | None = None,
    grant: CommitGrant | None = None,
    authority_registry: CommitAuthorityRegistry | None = None,
    ttl_seconds: float = 60.0,
) -> Any:
    """Commit external/API operations through an enforced single-use signed transaction envelope."""
    from hbllm.hcir.context import HCIRExecutionContext
    from hbllm.hcir.kernel.transaction_envelope import CognitiveAuthorityChain
    from hbllm.hcir.transactions import HCIRTransaction
    from hbllm.hcir.types import Scope

    clean_tenant = str(tenant_id or "").strip()
    clean_principal = str(principal_id or "").strip()
    if not clean_tenant:
        raise PermissionError("Authenticated commit requires explicit non-empty tenant_id")
    if not clean_principal:
        raise PermissionError("Authenticated commit requires explicit non-empty principal_id")

    tm = getattr(workspace, "transaction_manager", None)
    reg = authority_registry or (
        getattr(tm, "_authority_registry", None) if tm is not None else None
    )
    if reg is None:
        raise PermissionError(
            "Authenticated commit requires a workspace wired with CommitAuthorityRegistry"
        )

    tx_meta = dict(metadata or {})
    if grant is not None:
        tx_meta["commit_grant"] = grant.grant_id
    tx = HCIRTransaction(
        author=author,
        tenant_id=clean_tenant,
        operations=list(operations),
        metadata=tx_meta,
    )
    exec_ctx = HCIRExecutionContext(
        tenant_scope=Scope(tenant_id=clean_tenant, user_id=clean_principal),
        metadata={"principal_id": clean_principal},
    )
    chain = CognitiveAuthorityChain(
        requestor=clean_principal,
        tenant=clean_tenant,
        capability=capability_name,
    )
    envelope = reg.issue_envelope(
        exec_ctx,
        authority_chain=chain,
        capability_name=capability_name,
        grant_id=grant.grant_id if grant is not None else None,
        transaction=tx,
        workspace=workspace,
        ttl_seconds=ttl_seconds,
        authority_scope="transaction",
    )
    strict_tm = (
        tm
        if (
            tm is not None
            and getattr(tm, "_require_context", False)
            and getattr(tm, "_require_envelope", False)
            and getattr(tm, "_authority_registry", None) is reg
        )
        else tm.spawn_for(workspace, require_context=True, require_envelope=True)
    )
    return strict_tm.commit(tx, context=envelope)
