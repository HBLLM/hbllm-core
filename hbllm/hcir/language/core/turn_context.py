"""Explicit per-turn context for tenant, speaker, session, and principal scoping."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TurnContext:
    """Immutable conversational turn identity used to isolate discourse state."""

    tenant_id: str = "default"
    speaker_id: str = "human"
    session_id: str = "default"
    language: str = "en"
    principal: Any | None = None
    authority_registry: Any | None = None
    idempotency_key: str = ""

    def effective_principal_id(self) -> str:
        """Return authenticated non-anonymous principal_id, or empty string."""
        if self.principal is None:
            return ""
        pid = str(getattr(self.principal, "principal_id", "") or "").strip()
        if not pid or pid.lower() == "anonymous":
            return ""
        eff_tier_fn = getattr(self.principal, "effective_trust_tier", None)
        if callable(eff_tier_fn):
            from hbllm.hcir.types import TrustTier

            if eff_tier_fn() == TrustTier.UNTRUSTED:
                return ""
        return pid

    def validate_principal_tenant(self, workspace_tenant_id: str | None = None) -> None:
        """Raise PermissionError if the bound principal belongs to a different tenant."""
        if self.principal is None:
            return
        expected = (workspace_tenant_id or self.tenant_id or "default").strip() or "default"
        p_tenant = getattr(self.principal, "tenant_id", None)
        if p_tenant is None:
            p_scope = getattr(self.principal, "scope", None)
            p_tenant = getattr(p_scope, "tenant_id", None) if p_scope is not None else None
        if p_tenant is not None and str(p_tenant).strip() and str(p_tenant).strip() != expected:
            raise PermissionError(
                f"Principal tenant '{p_tenant}' mismatches turn tenant '{expected}'"
            )

    def scope_key(self) -> tuple[str, str, str, str]:
        """Return canonical ``(tenant_id, speaker_id, session_id, principal_id)`` key."""
        return (
            (self.tenant_id or "default").strip() or "default",
            (self.speaker_id or "human").strip() or "human",
            (self.session_id or "default").strip() or "default",
            self.effective_principal_id(),
        )


def commit_language_operations(
    workspace: Any,
    operations: Sequence[Any],
    *,
    turn_context: TurnContext | None = None,
    author: str = "hcir_language_gateway",
    capability_name: str = "language.write",
    tenant_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    grant: Any | None = None,
    authority_registry: Any | None = None,
    storage_precondition: Callable[[], None] | None = None,
) -> Any:
    """Commit language writes via signed authority envelope when required or authenticated."""
    from hbllm.hcir.kernel.commit_authority import commit_authenticated_operations

    raw_ws_tenant = getattr(workspace, "tenant_id", None)
    ws_tenant = raw_ws_tenant.strip() if isinstance(raw_ws_tenant, str) else ""
    eff_tenant = (
        (tenant_id or "").strip()
        or (turn_context.tenant_id.strip() if turn_context is not None else "")
        or ws_tenant
        or "default"
    )
    if turn_context is not None:
        turn_context.validate_principal_tenant(eff_tenant)

    tm = getattr(workspace, "transaction_manager", None)
    strict_mode = bool(
        tm is not None
        and (
            getattr(tm, "_require_context", False) is True
            or getattr(tm, "_require_envelope", False) is True
        )
    )
    tm_reg = getattr(tm, "_authority_registry", None) if tm is not None else None
    provided_reg = authority_registry or (
        turn_context.authority_registry if turn_context is not None else None
    )
    if provided_reg is not None and tm_reg is not None and provided_reg is not tm_reg:
        raise PermissionError(
            "TurnContext authority_registry does not match workspace TransactionManager"
        )

    pid = turn_context.effective_principal_id() if turn_context is not None else ""
    if strict_mode and grant is None:
        if not pid:
            raise PermissionError(
                "Strict commit mode requires an authenticated non-anonymous principal"
            )
        return commit_authenticated_operations(
            workspace,
            operations,
            tenant_id=eff_tenant,
            principal_id=pid,
            author=author,
            capability_name=capability_name,
            metadata=metadata,
            authority_registry=provided_reg or tm_reg,
            storage_precondition=storage_precondition,
        )

    if pid and tm_reg is not None:
        return commit_authenticated_operations(
            workspace,
            operations,
            tenant_id=eff_tenant,
            principal_id=pid,
            author=author,
            capability_name=capability_name,
            metadata=metadata,
            grant=grant,
            authority_registry=tm_reg,
            storage_precondition=storage_precondition,
        )

    return workspace.commit_operations(
        list(operations),
        author=author,
        metadata=metadata,
        tenant_id=eff_tenant,
        grant=grant,
        storage_precondition=storage_precondition,
    )
