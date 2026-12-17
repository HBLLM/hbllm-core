from __future__ import annotations

"""Per-tier commit authority (WP6.4).

Grants are opaque kernel-issued capabilities: ``grant_id`` is a random
``secrets.token_hex(16)`` minted only by :class:`CommitAuthorityRegistry`.
A transaction carries the grant id in ``metadata["commit_grant"]``; the
ConstitutionalVerifier asks the registry whether that id authorizes the
workspace's tier. Self-declared author strings are not consulted.
"""

import enum
import hashlib
import hmac
import json
import math
import secrets
import threading
import time
from collections.abc import Callable, Iterable, Sequence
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

KERNEL_POST_VERIFICATION_METADATA_KEYS: frozenset[str] = frozenset(
    {"_kernel_verified_at", "_kernel_commit_version"}
)
_PROVENANCE_BINDING_FIELDS: tuple[str, ...] = (
    "created_by",
    "source_node",
    "source_type",
    "reason",
    "simulation_branch",
    "session_id",
    "trace_id",
    "goal_id",
    "parent_goal_id",
)


@dataclass(frozen=True)
class CommitGrant:
    """Immutable commit capability issued by the authority registry."""

    grant_id: str  # secrets.token_hex(16), issued only by the registry
    holder: str  # stage/subsystem name, for audit
    tiers: frozenset[WorkspaceTier]
    system_scope: bool = False  # authorizes writes to SYSTEM-security nodes/edges
    session_scope: bool = False  # authorizes TTL+workspace session envelopes (no per-commit nonce)


def _canonicalize_value(value: Any) -> Any:
    """Encode Python/Pydantic values deterministically without type collapsing (bool vs int)."""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return {"__bool__": value}
    if isinstance(value, int):
        return {"__int__": value}
    if isinstance(value, float):
        if math.isnan(value):
            return {"__float__": "nan"}
        if math.isinf(value):
            return {"__float__": "inf" if value > 0 else "-inf"}
        return {"__float__": repr(float(value))}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"__bytes__": bytes(value).hex()}
    if isinstance(value, enum.Enum):
        return {"__enum__": [type(value).__qualname__, _canonicalize_value(value.value)]}
    if isinstance(value, dict):
        return [
            [str(k), _canonicalize_value(v)]
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
        ]
    if isinstance(value, list):
        return [_canonicalize_value(v) for v in value]
    if isinstance(value, tuple):
        return {"__tuple__": [_canonicalize_value(v) for v in value]}
    if isinstance(value, (set, frozenset)):
        encoded = sorted(
            json.dumps(_canonicalize_value(v), sort_keys=True, separators=(",", ":")) for v in value
        )
        return {"__set__": encoded}
    if hasattr(value, "model_dump"):
        return _canonicalize_value(value.model_dump())
    return {"__repr__": f"{type(value).__qualname__}:{value!s}"}


def canonical_transaction_binding(transaction: Any) -> str:
    """Compute canonical SHA-256 digest of all policy-relevant transaction proposal fields."""
    ops_payload: list[Any] = []
    for op in getattr(transaction, "operations", ()) or ():
        raw_op = getattr(op, "op", "")
        ops_payload.append(
            _canonicalize_value(
                {
                    "op": str(getattr(raw_op, "value", raw_op)),
                    "node_id": getattr(op, "node_id", None),
                    "edge_id": getattr(op, "edge_id", None),
                    "node_data": getattr(op, "node_data", None),
                    "edge_data": getattr(op, "edge_data", None),
                    "changes": getattr(op, "changes", None),
                }
            )
        )
    raw_meta = getattr(transaction, "metadata", None)
    bound_meta = (
        {
            str(k): v
            for k, v in raw_meta.items()
            if str(k) not in KERNEL_POST_VERIFICATION_METADATA_KEYS
        }
        if isinstance(raw_meta, dict)
        else {}
    )
    raw_prov = getattr(transaction, "provenance", None)
    bound_prov: dict[str, Any] = {}
    if raw_prov is not None:
        for fname in _PROVENANCE_BINDING_FIELDS:
            bound_prov[fname] = getattr(raw_prov, fname, None)
    raw_tenant = getattr(transaction, "tenant_id", None)
    payload = {
        "author": str(getattr(transaction, "author", "")),
        "tenant_id": None if raw_tenant is None else str(raw_tenant),
        "parent_snapshot_hash": str(getattr(transaction, "parent_snapshot_hash", "") or ""),
        "metadata": _canonicalize_value(bound_meta),
        "provenance": _canonicalize_value(bound_prov),
        "operations": ops_payload,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def workspace_identity(workspace: Any) -> str:
    """Return canonical binding key ``<tenant>:<tier>:<branch>:<mode>:<instance_id>``."""
    tenant = str(getattr(workspace, "tenant_id", "") or "default")
    raw_tier = getattr(workspace, "tier", WorkspaceTier.WORKING)
    tier_val = str(getattr(raw_tier, "value", raw_tier) or "working")
    branch = str(getattr(workspace, "branch_name", "") or "main")
    bmode = getattr(workspace, "branch_mode", "live")
    mode_val = str(getattr(bmode, "value", bmode) or "live")
    inst = str(getattr(workspace, "instance_id", "") or "") or f"obj_{id(workspace):x}"
    return f"{tenant}:{tier_val}:{branch}:{mode_val}:{inst}"


@dataclass
class CommitAuthorityRegistry:
    """Issues, revokes, and adjudicates per-tier commit grants and signed envelopes."""

    max_used_nonces: int = 10_000
    max_session_ttl_seconds: float = 300.0
    _grants: dict[str, CommitGrant] = field(default_factory=dict)
    _hmac_secret: bytes = field(
        default_factory=lambda: secrets.token_bytes(32),
        repr=False,
    )
    _used_nonces: dict[str, float] = field(default_factory=dict, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def issue(
        self,
        holder: str,
        tiers: Iterable[WorkspaceTier],
        *,
        system_scope: bool = False,
        session_scope: bool = False,
    ) -> CommitGrant:
        grant = CommitGrant(
            grant_id=secrets.token_hex(16),
            holder=holder,
            tiers=frozenset(tiers),
            system_scope=system_scope,
            session_scope=session_scope,
        )
        with self._lock:
            self._grants[grant.grant_id] = grant
        return grant

    def revoke(self, grant_id: str) -> None:
        with self._lock:
            self._grants.pop(grant_id, None)

    def authorizes(self, grant_id: str | None, tier: WorkspaceTier) -> bool:
        """WORKING is always open; other tiers require a live grant."""
        if tier == WorkspaceTier.WORKING:
            return True
        if grant_id is None:
            return False
        with self._lock:
            grant = self._grants.get(grant_id)
            return grant is not None and tier in grant.tiers

    def authorizes_system(self, grant_id: str | None) -> bool:
        """Whether a live grant carries explicit system-scope authority."""
        if grant_id is None:
            return False
        with self._lock:
            grant = self._grants.get(grant_id)
            return grant is not None and grant.system_scope

    def authorizes_session(self, grant_id: str | None) -> bool:
        """Whether a live grant explicitly permits multi-commit session envelopes."""
        if grant_id is None:
            return False
        with self._lock:
            grant = self._grants.get(grant_id)
            return grant is not None and grant.session_scope

    @staticmethod
    def _envelope_signing_bytes(envelope: Any) -> bytes:
        exec_ctx = getattr(envelope, "execution_context", None)
        chain = getattr(envelope, "authority_chain", None)
        tenant_scope = getattr(exec_ctx, "tenant_scope", None)
        ctx_meta = getattr(exec_ctx, "metadata", None)
        meta = getattr(envelope, "metadata", None) or {}
        authority_grant = meta.get("authority_grant") if isinstance(meta, dict) else None
        branch_mode = getattr(envelope, "branch_mode", "")
        migration_mode = getattr(envelope, "migration_mode", "")
        exp = getattr(envelope, "expires_at", None)
        principal = getattr(exec_ctx, "principal_id", None) or (
            ctx_meta.get("principal_id") if isinstance(ctx_meta, dict) else None
        )
        payload = {
            "ctx_tenant": getattr(tenant_scope, "tenant_id", None),
            "ctx_user": getattr(tenant_scope, "user_id", None),
            "principal_id": principal,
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

    def _prune_expired_nonces_unlocked(self, now: float) -> None:
        """Evict only expired nonces; never drop unexpired spent nonces."""
        expired = [k for k, exp in self._used_nonces.items() if exp <= now]
        for k in expired:
            self._used_nonces.pop(k, None)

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
        """Mint and cryptographically seal a transaction- or session-scoped envelope.

        - ``authority_scope="transaction"`` binds a single proposed transaction
          to a workspace and enforces single-use nonce replay protection.
        - ``authority_scope="session"`` authorizes repeated commits within an
          explicit ``session_scope=True`` grant, workspace, and bounded TTL,
          and does NOT provide per-commit single-use nonce replay protection.
        """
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
        if workspace is None:
            raise ValueError("Envelope issuance requires explicit workspace binding")
        if eff_scope == "transaction" and transaction is None:
            raise ValueError("transaction-scoped envelope requires explicit transaction binding")
        if eff_scope == "session" and transaction is not None:
            raise ValueError("session-scoped envelope cannot bind a transaction digest")

        meta = dict(metadata or {})
        tx_meta = getattr(transaction, "metadata", None) if transaction is not None else None
        tx_grant = tx_meta.get("commit_grant") if isinstance(tx_meta, dict) else None
        if grant_id is not None and tx_grant is not None and grant_id != tx_grant:
            raise PermissionError(
                f"Envelope grant_id '{grant_id}' conflicts with transaction commit_grant '{tx_grant}'"
            )
        eff_grant = grant_id if grant_id is not None else tx_grant
        with self._lock:
            grant_obj = self._grants.get(eff_grant) if eff_grant is not None else None
        if eff_grant is not None:
            if grant_obj is None:
                raise PermissionError(f"Unknown or revoked authority grant '{eff_grant}'")
            meta["authority_grant"] = eff_grant
        if eff_scope == "session":
            if grant_obj is None or not grant_obj.session_scope:
                raise PermissionError(
                    "Session-scoped envelope requires an explicit live grant with session_scope=True"
                )
            if (
                ttl_seconds is None
                or float(ttl_seconds) <= 0.0
                or float(ttl_seconds) > self.max_session_ttl_seconds
            ):
                raise ValueError(
                    f"Session-scoped envelope requires 0 < ttl_seconds <= {self.max_session_ttl_seconds}"
                )

        ws_id = workspace_identity(workspace)
        ws_bmode = getattr(workspace, "branch_mode", None)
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

    def verify_envelope_detailed(
        self,
        envelope: Any,
        *,
        transaction: Any | None = None,
        workspace: Any | None = None,
        consume_nonce: bool = False,
    ) -> tuple[bool, str]:
        """Atomically verify HMAC, freshness, grant, workspace/tx binding, and nonce state."""
        token = getattr(envelope, "authority_token", None)
        if not isinstance(token, str) or not token:
            return False, "Envelope missing authority_token"
        expected = hmac.new(
            self._hmac_secret,
            self._envelope_signing_bytes(envelope),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(token, expected):
            return False, "Envelope authority_token verification failed"

        scope = str(getattr(envelope, "authority_scope", "transaction") or "")
        if scope not in ("transaction", "session"):
            return False, f"Unsupported envelope authority_scope '{scope}'"

        now = time.time()
        ts = float(getattr(envelope, "timestamp", 0.0) or 0.0)
        if ts > now + 60.0:
            return False, "Envelope timestamp is too far in the future"
        exp = getattr(envelope, "expires_at", None)
        if exp is None or now > float(exp):
            return False, "Envelope expired"

        bound_ws = str(getattr(envelope, "workspace_id", "") or "")
        if not bound_ws:
            return False, "Envelope missing required workspace_id binding"
        if workspace is not None and bound_ws != workspace_identity(workspace):
            return False, "Envelope workspace_id mismatch"

        if transaction is not None:
            tx_digest = str(getattr(envelope, "tx_digest", "") or "")
            if scope == "transaction" and not tx_digest:
                return False, "Transaction-scoped envelope missing tx_digest"
            if tx_digest and tx_digest != canonical_transaction_binding(transaction):
                return False, "Envelope tx_digest mismatch"

        meta = getattr(envelope, "metadata", None)
        env_grant = meta.get("authority_grant") if isinstance(meta, dict) else None
        if transaction is not None:
            tx_meta = getattr(transaction, "metadata", None)
            tx_grant = tx_meta.get("commit_grant") if isinstance(tx_meta, dict) else None
            if tx_grant is not None and tx_grant != env_grant:
                return False, "Transaction commit_grant mismatches signed envelope authority_grant"

        with self._lock:
            grant_obj = self._grants.get(env_grant) if env_grant is not None else None
            if env_grant is not None and grant_obj is None:
                return False, "Envelope grant is unknown or revoked"
            if scope == "session":
                if grant_obj is None or not grant_obj.session_scope:
                    return (
                        False,
                        "Session-scoped envelope requires an active grant with session_scope=True",
                    )
                if (float(exp) - ts) > self.max_session_ttl_seconds + 1.0:
                    return False, "Session-scoped envelope exceeds maximum TTL policy"
                return True, ""

            nonce = str(getattr(envelope, "nonce", "") or "")
            if not nonce:
                return False, "Transaction-scoped envelope missing nonce"
            self._prune_expired_nonces_unlocked(now)
            if nonce in self._used_nonces:
                return False, "Envelope nonce already consumed (replay rejected)"
            if consume_nonce:
                if len(self._used_nonces) >= self.max_used_nonces:
                    return False, "Envelope nonce replay cache at capacity (fail-closed)"
                self._used_nonces[nonce] = float(exp)
            return True, ""

    def verify_envelope(
        self,
        envelope: Any,
        *,
        transaction: Any | None = None,
        workspace: Any | None = None,
        consume_nonce: bool = False,
    ) -> bool:
        """Verify HMAC signature, freshness, grant liveness, workspace/tx binding, and replay protection."""
        ok, _ = self.verify_envelope_detailed(
            envelope,
            transaction=transaction,
            workspace=workspace,
            consume_nonce=consume_nonce,
        )
        return ok

    def consume_envelope_nonce(self, envelope: Any) -> bool:
        """Atomically mark a single-use transaction envelope nonce as spent."""
        scope = str(getattr(envelope, "authority_scope", "transaction") or "")
        if scope != "transaction":
            return True
        nonce = str(getattr(envelope, "nonce", "") or "")
        if not nonce:
            return False
        now = time.time()
        exp = getattr(envelope, "expires_at", None)
        if exp is None or now > float(exp):
            return False
        with self._lock:
            self._prune_expired_nonces_unlocked(now)
            if nonce in self._used_nonces:
                return False
            if len(self._used_nonces) >= self.max_used_nonces:
                return False
            self._used_nonces[nonce] = float(exp)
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
    storage_precondition: Callable[[], None] | None = None,
) -> Any:
    """Commit external/API operations through the workspace's canonical TransactionManager."""
    from hbllm.hcir.context import HCIRExecutionContext
    from hbllm.hcir.kernel.transaction_envelope import CognitiveAuthorityChain
    from hbllm.hcir.transactions import HCIRTransaction
    from hbllm.hcir.types import Scope

    clean_tenant = str(tenant_id or "").strip()
    clean_principal = str(principal_id or "").strip()
    if not clean_tenant:
        raise PermissionError("Authenticated commit requires explicit non-empty tenant_id")
    if not clean_principal or clean_principal.lower() == "anonymous":
        raise PermissionError("Authenticated commit requires explicit non-anonymous principal_id")

    tm = getattr(workspace, "transaction_manager", None)
    if tm is None or not callable(getattr(tm, "commit", None)):
        raise PermissionError(
            "Authenticated commit requires a workspace with an attached TransactionManager"
        )
    tm_reg = getattr(tm, "_authority_registry", None)
    if tm_reg is None:
        raise PermissionError(
            "Authenticated commit requires a workspace TransactionManager wired with CommitAuthorityRegistry"
        )
    if authority_registry is not None and authority_registry is not tm_reg:
        raise PermissionError(
            "Provided authority_registry does not match workspace TransactionManager authority_registry"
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
    envelope = tm_reg.issue_envelope(
        exec_ctx,
        authority_chain=chain,
        capability_name=capability_name,
        grant_id=grant.grant_id if grant is not None else None,
        transaction=tx,
        workspace=workspace,
        ttl_seconds=ttl_seconds,
        authority_scope="transaction",
    )
    return tm.commit(
        tx,
        context=envelope,
        require_context=True,
        require_envelope=True,
        authority_registry=tm_reg,
        storage_precondition=storage_precondition,
    )
