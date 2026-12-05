"""Serving API tests for HITL interventions (/v1/interventions/*) and closed-loop /v1/feedback."""

from __future__ import annotations

import time
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.kernel.interventions import InterventionKind
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.nodes import ConstraintNode, SkillNode, ValueNode
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import NormativeTier, Scope, TrustTier
from hbllm.serving.api import app
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.notifications import NotificationCategory, NotificationGateway
from hbllm.serving.state import _state


def _jwt_headers(
    secret: str,
    tenant_id: str,
    *,
    user_id: str = "u_1",
    role: str = "member",
) -> dict[str, str]:
    token = jwt.encode(
        {
            "tenant_id": tenant_id,
            "user_id": user_id,
            "role": role,
            "exp": int(time.time()) + 3600,
        },
        secret,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


def test_hitl_interventions_and_feedback_api_endpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end HTTP test for /v1/interventions/* and upgraded /v1/feedback with JWT auth."""
    secret = "hitl_feedback_serving_secret_32b"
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
        tenant_a = "tenant_hitl_a"
        tenant_b = "tenant_hitl_b"
        hdr_a_admin = _jwt_headers(secret, tenant_a, user_id="owner_a", role="admin")
        hdr_a_member = _jwt_headers(secret, tenant_a, user_id="member_a", role="member")
        hdr_a_guest = _jwt_headers(secret, tenant_a, user_id="guest_a", role="guest")
        hdr_b_admin = _jwt_headers(secret, tenant_b, user_id="owner_b", role="admin")

        # Seed a pending intervention + a SkillNode on tenant_a (via tenant worker thread)
        gateway = NotificationGateway()
        skill = SkillNode(
            id="skill_api_1",
            skill_name="api_skill",
            scope=Scope(tenant_id=tenant_a),
        )

        def _seed_tenant_a(sys_a: object) -> object:
            gateway.attach_kernel_event_bus(sys_a.services.event_bus)  # type: ignore[attr-defined]
            sys_a.tiered_workspace.persistent.commit_operations(  # type: ignore[attr-defined]
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=skill.id,
                        node_data=skill.model_dump(mode="json"),
                    )
                ],
                author="test_seed",
                grant=sys_a.tiered_workspace.system_grant,  # type: ignore[attr-defined]
                tenant_id=tenant_a,
            )
            return sys_a.services.intervention_service.request_intervention(  # type: ignore[attr-defined]
                kind=InterventionKind.AUTHORITY_ESCALATION,
                tenant_id=tenant_a,
                capability="motor.activate",
                target="garage_door",
                params={"target": "garage_door"},
                reason="Member requires owner approval for motor.activate",
                required_trust_tier=TrustTier.ADMIN,
                principal=PrincipalContext(
                    principal_id="member_a",
                    role_tag="member",
                    trust_tier=TrustTier.MEMBER,
                    auth_method="jwt",
                    auth_confidence=1.0,
                ),
                checkpoint_payload={"verb": "activate"},
            )

        intv = registry._submit(tenant_a, _seed_tenant_a).result()

        # NotificationGateway should have received the INTERVENTION notification
        unread = gateway.get_unread(tenant_a, category=NotificationCategory.INTERVENTION)
        assert len(unread) == 1
        assert unread[0].metadata["intervention_id"] == intv.intervention_id

        # 1. List pending interventions (tenant_a sees 1, tenant_b sees 0)
        list_a = client.get("/v1/interventions", headers=hdr_a_admin)
        assert list_a.status_code == 200
        assert list_a.json()["pending_count"] == 1
        assert list_a.json()["interventions"][0]["intervention_id"] == intv.intervention_id

        list_b = client.get("/v1/interventions", headers=hdr_b_admin)
        assert list_b.status_code == 200
        assert list_b.json()["pending_count"] == 0

        # Cross-tenant fetch returns 404; unrelated GUEST in same tenant gets 403
        get_b = client.get(f"/v1/interventions/{intv.intervention_id}", headers=hdr_b_admin)
        assert get_b.status_code == 404
        get_guest = client.get(f"/v1/interventions/{intv.intervention_id}", headers=hdr_a_guest)
        assert get_guest.status_code == 403

        # Member cannot approve ADMIN-gated intervention (403)
        res_mem = client.post(
            f"/v1/interventions/{intv.intervention_id}/resolve",
            headers=hdr_a_member,
            json={"decision": "approve"},
        )
        assert res_mem.status_code == 403

        # Admin approves with a 300s DelegationGrant; checkpointed motor.activate executes
        res_adm = client.post(
            f"/v1/interventions/{intv.intervention_id}/resolve",
            headers=hdr_a_admin,
            json={
                "decision": "approve",
                "comment": "Owner approved",
                "grant_ttl_seconds": 300.0,
            },
        )
        assert res_adm.status_code == 200
        body = res_adm.json()
        assert body["status"] == "resolved"
        assert body["intervention"]["status"] == "approved"
        assert body["delegation_grant_id"] is not None
        assert body["execution_receipt"]["success"] is True

        # Active delegations endpoint exposes the minted grant to owner & grantee, not guest
        del_resp = client.get("/v1/interventions/delegations", headers=hdr_a_admin)
        assert del_resp.status_code == 200
        assert len(del_resp.json()["delegations"]) == 1
        grant_id = del_resp.json()["delegations"][0]["grant_id"]

        del_mem = client.get("/v1/interventions/delegations", headers=hdr_a_member)
        assert del_mem.status_code == 200
        assert len(del_mem.json()["delegations"]) == 1

        del_guest = client.get("/v1/interventions/delegations", headers=hdr_a_guest)
        assert del_guest.status_code == 200
        assert del_guest.json()["delegations"] == []

        # Member cannot revoke grant (403); Admin revokes grant (200)
        rev_mem = client.delete(f"/v1/interventions/delegations/{grant_id}", headers=hdr_a_member)
        assert rev_mem.status_code == 403
        rev_adm = client.delete(f"/v1/interventions/delegations/{grant_id}", headers=hdr_a_admin)
        assert rev_adm.status_code == 200
        assert rev_adm.json()["status"] == "revoked"
        assert (
            client.get("/v1/interventions/delegations", headers=hdr_a_admin).json()["delegations"]
            == []
        )

        # 2. Upgraded /v1/feedback closes the loop on SkillNode, Correction, Preference & Policy
        fb_reward = client.post(
            "/v1/feedback",
            headers=hdr_a_member,
            json={
                "tenant_id": tenant_a,
                "message_id": "msg_api_1",
                "rating": 1,
                "skill_id": skill.id,
            },
        )
        assert fb_reward.status_code == 200
        assert skill.id in fb_reward.json()["updated_node_ids"]

        fb_corr = client.post(
            "/v1/feedback",
            headers=hdr_a_member,
            json={
                "tenant_id": tenant_a,
                "message_id": "msg_api_2",
                "rating": 1,
                "feedback_type": "correction",
                "corrected_action": {"capability": "motor.interact", "target": "eco_switch"},
            },
        )
        assert fb_corr.status_code == 200
        assert fb_corr.json()["created_skill_id"] is not None

        # Guest soft preference succeeds
        fb_guest = client.post(
            "/v1/feedback",
            headers=hdr_a_guest,
            json={
                "tenant_id": tenant_a,
                "message_id": "msg_api_3",
                "rating": 1,
                "feedback_type": "preference",
                "preference_dimension": "conciseness",
                "preference_weight": 0.9,
            },
        )
        assert fb_guest.status_code == 200
        assert fb_guest.json()["created_value_id"] is not None

        # Admin hard policy commits Tier-2 ConstraintNode
        fb_policy = client.post(
            "/v1/feedback",
            headers=hdr_a_admin,
            json={
                "tenant_id": tenant_a,
                "message_id": "msg_api_4",
                "rating": 1,
                "feedback_type": "preference",
                "hard_policy": {
                    "id": "c_api_quiet",
                    "normative_tier": int(NormativeTier.LOCAL_OWNER_POLICY),
                    "capability_patterns": ["speaker.*"],
                    "min_trust_tier": int(TrustTier.ADMIN),
                },
            },
        )
        assert fb_policy.status_code == 200
        assert fb_policy.json()["created_constraint_id"] == "c_api_quiet"

        def _check_persisted(sys_a: object) -> tuple[object, object]:
            return (
                sys_a.tiered_workspace.persistent.graph.get_node(  # type: ignore[attr-defined]
                    fb_guest.json()["created_value_id"]
                ),
                sys_a.tiered_workspace.persistent.graph.get_node("c_api_quiet"),  # type: ignore[attr-defined]
            )

        persisted_val, persisted_constraint = registry._submit(tenant_a, _check_persisted).result()
        assert isinstance(persisted_val, ValueNode)
        assert isinstance(persisted_constraint, ConstraintNode)

        # 3. /v1/chat surfaces structured intervention_id + pending_intervention on CONFIRM_WITH_HIGHER_ROLE
        def _seed_math_confirm(sys_a: object) -> None:
            cnode = ConstraintNode(
                id="c_chat_confirm_math",
                name="confirm_math_eval",
                enforcement="HARD",
                scope=Scope(tenant_id=tenant_a),
                properties={
                    "normative_tier": int(NormativeTier.LOCAL_OWNER_POLICY),
                    "capability_patterns": ["math.eval"],
                    "min_trust_tier": int(TrustTier.GUEST),
                    "confirm_below_tier": int(TrustTier.ADMIN),
                    "confirm_role": "ADMIN",
                },
            )
            sys_a.tiered_workspace.persistent.commit_operations(  # type: ignore[attr-defined]
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=cnode.id,
                        node_data=cnode.model_dump(mode="json"),
                    )
                ],
                author="test_seed",
                grant=sys_a.tiered_workspace.system_grant,  # type: ignore[attr-defined]
                tenant_id=tenant_a,
                metadata={"principal_trust_tier": int(TrustTier.SYSTEM)},
            )

        registry._submit(tenant_a, _seed_math_confirm).result()
        chat_resp = client.post(
            "/v1/chat",
            headers=hdr_a_member,
            json={
                "tenant_id": tenant_a,
                "session_id": "s_hitl",
                "text": "Calculate 2 + 2.",
            },
        )
        assert chat_resp.status_code == 200
        chat_body = chat_resp.json()
        assert chat_body["pending_intervention"] is True
        assert chat_body["intervention_id"] is not None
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
