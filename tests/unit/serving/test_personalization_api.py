"""Serving API tests for /v1/personalization/profile and Studio /api/persona/profile HCIR overlay."""

from __future__ import annotations

import time
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.serving.api import app
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.state import _state


def _jwt_headers(
    secret: str,
    tenant_id: str,
    *,
    user_id: str,
    role: str = "member",
    device_id: str = "default",
) -> dict[str, str]:
    token = jwt.encode(
        {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "role": role,
            "device_id": device_id,
            "exp": int(time.time()) + 3600,
        },
        secret,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


def test_personalization_profile_api_and_studio_integration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end HTTP test for GET/PATCH/DELETE /v1/personalization/profile and privacy isolation."""
    secret = "personalization_api_secret_32bytes"
    monkeypatch.setenv("HBLLM_JWT_SECRET", secret)
    monkeypatch.setenv("HBLLM_ENV", "production")
    monkeypatch.delenv("HBLLM_UNSAFE_DEV_AUTH", raising=False)

    registry = CognitiveSystemRegistry(base_memory_dir=tmp_path / "tenants", enable_grounding=False)
    prev_reg = _state.get("cognitive_registry")
    prev_sys = _state.pop("cognitive_system", None)
    prev_brain = _state.pop("brain", None)
    _state["cognitive_registry"] = registry

    try:
        client = TestClient(app)
        tenant = "tenant_pers_api"
        hdr_owner = _jwt_headers(secret, tenant, user_id="owner_1", role="admin")
        hdr_alice = _jwt_headers(secret, tenant, user_id="alice", role="member", device_id="ios_1")
        hdr_bob = _jwt_headers(secret, tenant, user_id="bob", role="member", device_id="web_1")

        # 1. Member cannot write tenant-wide defaults (403)
        denied_tenant = client.patch(
            "/v1/personalization/profile",
            headers=hdr_alice,
            json={"scope": "tenant", "preferences": {"verbosity": 0.2}},
        )
        assert denied_tenant.status_code == 403

        # 2. Owner sets tenant-wide defaults
        ok_tenant = client.patch(
            "/v1/personalization/profile",
            headers=hdr_owner,
            json={
                "scope": "tenant",
                "preferences": {"verbosity": 0.75},
                "preferred_language": "en",
            },
        )
        assert ok_tenant.status_code == 200

        # 3. Alice sets her own USER preference + fuzzy threshold; Bob does NOT see Alice's USER override
        ok_alice = client.patch(
            "/v1/personalization/profile",
            headers=hdr_alice,
            json={
                "scope": "user",
                "preferences": {"verbosity": 0.2},
                "preferred_language": "si",
                "fuzzy_thresholds": [{"target_id": "light.brightness:level", "value": 30}],
            },
        )
        assert ok_alice.status_code == 200
        alice_prof = ok_alice.json()["profile"]
        assert alice_prof["verbosity"] == 0.2
        assert alice_prof["preferred_language"] == "si"
        assert "light.brightness:level:default" in alice_prof["fuzzy_thresholds"]

        bob_get = client.get("/v1/personalization/profile", headers=hdr_bob)
        assert bob_get.status_code == 200
        bob_prof = bob_get.json()
        assert bob_prof["verbosity"] == 0.75
        assert bob_prof["preferred_language"] == "en"
        assert bob_prof["fuzzy_thresholds"] == {}

        # 4. Studio /api/persona/profile, override & reset use Pure-HCIR (no identity.db)
        studio_alice = client.get("/api/persona/profile", headers=hdr_alice)
        assert studio_alice.status_code == 200
        assert studio_alice.json()["source"] == "hcir"
        assert studio_alice.json()["verbosity"] == "concise"

        studio_ov = client.put(
            "/api/persona/override",
            headers=hdr_alice,
            json={"verbosity": "detailed", "tone": "friendly"},
        )
        assert studio_ov.status_code == 200
        assert studio_ov.json()["source"] == "hcir"
        studio_after = client.get("/api/persona/profile", headers=hdr_alice)
        assert studio_after.status_code == 200
        assert studio_after.json()["verbosity"] == "detailed"
        assert studio_after.json()["tone"] == "friendly"

        studio_rst = client.post("/api/persona/reset", headers=hdr_alice)
        assert studio_rst.status_code == 200
        assert studio_rst.json()["source"] == "hcir"
        assert studio_rst.json()["removed_count"] >= 2
        assert not any(tmp_path.rglob("identity.db"))

        # 5. /v1/feedback accepts fuzzy_target & scope_level
        fb_fuzzy = client.post(
            "/v1/feedback",
            headers=hdr_alice,
            json={
                "tenant_id": tenant,
                "message_id": "msg_p1",
                "rating": 1,
                "feedback_type": "preference",
                "fuzzy_target": {"target_id": "light.brightness:level", "value": 40},
            },
        )
        assert fb_fuzzy.status_code == 200
        assert fb_fuzzy.json()["created_fuzzy_id"] is not None

        # 6. DELETE /v1/personalization/profile resets Alice's user overrides back to tenant defaults
        rst = client.delete("/v1/personalization/profile?scope=user", headers=hdr_alice)
        assert rst.status_code == 200
        assert rst.json()["removed_count"] >= 1
        assert rst.json()["profile"]["verbosity"] == 0.75
        assert rst.json()["profile"]["fuzzy_thresholds"] == {}
    finally:
        registry.close_all()
        if prev_reg is not None:
            _state["cognitive_registry"] = prev_reg
        else:
            _state.pop("cognitive_registry", None)
        if prev_sys is not None:
            _state["cognitive_system"] = prev_sys
        if prev_brain is not None:
            _state["brain"] = prev_brain
