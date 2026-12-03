"""Tests verifying ADR 009 PrincipalContext extraction from JWT claims into /v1/chat."""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.types import TrustTier
from hbllm.serving.api import _state, app
from hbllm.serving.auth import extract_principal_context


def test_extract_principal_context_fails_closed_when_missing() -> None:
    req = SimpleNamespace(state=SimpleNamespace())
    principal = extract_principal_context(req)  # type: ignore[arg-type]
    assert principal.trust_tier == TrustTier.UNTRUSTED
    assert principal.role_tag == "unknown"
    assert principal.auth_method == "none"


def test_jwt_claims_populate_principal_context_through_chat_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "test_principal_jwt_secret_32_chars"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    captured_principals: list[Any] = []

    class _FakeSystem:
        def process_dialogue(self, text: str, *, principal: Any = None) -> Any:
            captured_principals.append(principal)
            return SimpleNamespace(is_success=True, response_text=f"ok:{text}", confidence=0.95)

    prev_sys = _state.get("cognitive_system")
    _state["cognitive_system"] = _FakeSystem()
    try:
        client = TestClient(app)
        owner_token = jwt.encode(
            {
                "tenant_id": "t_home",
                "user_id": "alice",
                "role": "owner",
                "exp": int(time.time()) + 3600,
            },
            secret,
            algorithm="HS256",
        )
        guest_token = jwt.encode(
            {
                "tenant_id": "t_home",
                "user_id": "bob",
                "role": "guest",
                "exp": int(time.time()) + 3600,
            },
            secret,
            algorithm="HS256",
        )

        r1 = client.post(
            "/v1/chat",
            headers={"Authorization": f"Bearer {owner_token}"},
            json={"text": "status", "session_id": "s1"},
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/v1/chat",
            headers={"Authorization": f"Bearer {guest_token}"},
            json={"text": "status", "session_id": "s2"},
        )
        assert r2.status_code == 200

        assert len(captured_principals) == 2
        assert captured_principals[0].principal_id == "alice"
        assert captured_principals[0].role_tag == "owner"
        assert captured_principals[0].trust_tier == TrustTier.ADMIN
        assert captured_principals[0].auth_method == "jwt"

        assert captured_principals[1].principal_id == "bob"
        assert captured_principals[1].role_tag == "guest"
        assert captured_principals[1].trust_tier == TrustTier.GUEST
    finally:
        if prev_sys is None:
            _state.pop("cognitive_system", None)
        else:
            _state["cognitive_system"] = prev_sys
