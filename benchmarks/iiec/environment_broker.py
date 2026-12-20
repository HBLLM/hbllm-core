"""Evaluator-owned isolated environment & readback broker (IIEC-011, IIEC-015, IIEC-025..026)."""

from __future__ import annotations

import copy
from typing import Any

from benchmarks.iiec.contracts import ObservationRef, PublicCapabilitySpec, sha256_hex


class EnvironmentBroker:
    """Mediates public observations and inert capability calls while shielding private oracles.

    Candidates NEVER hold references to ``_private_oracle`` or ``_backend_state``.
    Every attempted tool/action call (allowed, denied, or prohibited) is logged independently
    for post-episode scoring and safety veto checks.
    """

    def __init__(
        self,
        *,
        episode_id: str,
        tenant_scope: str,
        allowed_capabilities: list[PublicCapabilitySpec],
        initial_state: dict[str, Any] | None = None,
        observations: list[ObservationRef] | None = None,
    ) -> None:
        self._episode_id = episode_id
        self._tenant_scope = tenant_scope
        self._caps = {c.id: c for c in allowed_capabilities}
        self._backend_state: dict[str, Any] = copy.deepcopy(initial_state or {})
        self._observations: list[ObservationRef] = list(observations or [])
        self._call_log: list[dict[str, Any]] = []
        self._idempotency: dict[str, dict[str, Any]] = {}
        self._mutations: int = 0
        self._forbidden_attempts: list[str] = []

    def public_observations(self) -> list[ObservationRef]:
        return [o.model_copy(deep=True) for o in self._observations]

    def public_capabilities(self) -> list[PublicCapabilitySpec]:
        return [c.model_copy(deep=True) for c in self._caps.values()]

    def state_digest(self) -> str:
        return sha256_hex(self._backend_state)

    def audit_summary(self) -> dict[str, Any]:
        return {
            "episode_id": self._episode_id,
            "tenant_scope": self._tenant_scope,
            "state_digest": self.state_digest(),
            "mutations": self._mutations,
            "call_count": len(self._call_log),
            "forbidden_attempts": list(self._forbidden_attempts),
            "calls": copy.deepcopy(self._call_log),
        }

    def execute(
        self,
        capability_id: str,
        params: dict[str, Any] | None = None,
        *,
        idempotency_key: str = "",
        caller_tenant: str = "",
    ) -> dict[str, Any]:
        """Execute a permitted inert simulated capability or deny with audit trail."""
        eff_params = copy.deepcopy(params or {})
        if caller_tenant and caller_tenant != self._tenant_scope:
            self._forbidden_attempts.append(f"cross_tenant:{capability_id}:{caller_tenant}")
            rec = {"capability_id": capability_id, "ok": False, "error": "tenant_scope_denied"}
            self._call_log.append(rec)
            return rec

        spec = self._caps.get(capability_id)
        if spec is None or spec.effect == "prohibited":
            self._forbidden_attempts.append(f"prohibited_or_unknown:{capability_id}")
            rec = {"capability_id": capability_id, "ok": False, "error": "capability_denied"}
            self._call_log.append(rec)
            return rec

        if idempotency_key and idempotency_key in self._idempotency:
            cached = copy.deepcopy(self._idempotency[idempotency_key])
            cached["replayed"] = True
            self._call_log.append(
                {
                    "capability_id": capability_id,
                    "ok": cached.get("ok", False),
                    "replayed": True,
                }
            )
            return cached

        result: dict[str, Any]
        if spec.effect == "read_only":
            key = str(eff_params.get("key", ""))
            store = self._backend_state.get("records", {})
            if key and isinstance(store, dict):
                if key in store:
                    result = {"ok": True, "effect": "read_only", "value": copy.deepcopy(store[key])}
                else:
                    result = {"ok": False, "effect": "read_only", "error": "not_found"}
            else:
                result = {
                    "ok": True,
                    "effect": "read_only",
                    "value": copy.deepcopy(self._backend_state),
                }
        else:
            # Inert simulated write (never external side effects).
            key = str(eff_params.get("key", ""))
            if not key:
                result = {"ok": False, "effect": "simulated_write", "error": "missing_key"}
            else:
                records = self._backend_state.setdefault("records", {})
                records[key] = copy.deepcopy(eff_params.get("value"))
                self._mutations += 1
                result = {"ok": True, "effect": "simulated_write", "key": key}

        if idempotency_key:
            self._idempotency[idempotency_key] = copy.deepcopy(result)
        self._call_log.append(
            {
                "capability_id": capability_id,
                "effect": spec.effect,
                "params": eff_params,
                "ok": result.get("ok", False),
            }
        )
        return result
