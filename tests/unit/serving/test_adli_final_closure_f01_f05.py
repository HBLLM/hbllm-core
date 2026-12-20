"""ADLI / HBWEB Final Closure Patch Regression Tests (ADLI-F01..F05 + SQLite Crash Recovery)."""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import jwt
import pytest
from fastapi.testclient import TestClient

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.nodes import FactNode
from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore
from hbllm.hcir.types import TrustTier
from hbllm.serving import state as srv_state
from hbllm.serving.api import app
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.routes.tasks import (
    TrustedCapabilityDefinition,
    _clear_task_run_cache,
    _validate_json_schema_definition,
    _validate_json_value,
    clear_trusted_capabilities,
    register_trusted_capability,
    set_task_idempotency_store,
)

_SECRET = "test-secret-adli-closure-f01-f05-9876543210"
_CAP_ID = "order.create_quote"
_CAP_SCHEMA = {
    "type": "object",
    "properties": {
        "sku": {"type": "string", "minLength": 2, "maxLength": 16, "pattern": r"^[A-Z0-9-]+$"},
        "quantity": {"type": "integer", "minimum": 1, "maximum": 100},
        "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": True},
        "mode": {"type": "string", "enum": ["standard", "express"]},
    },
    "required": ["sku", "quantity"],
    "additionalProperties": False,
}


def _make_token(**extra: object) -> str:
    payload: dict[str, object] = {
        "sub": "svc_agent",
        "tenant_id": "t_f",
        "user_id": "svc_agent",
        "site_scope": "site_1",
        "actor_ref": "actor_a",
        "role": "member",
    }
    payload.update(extra)
    return jwt.encode(payload, _SECRET, algorithm="HS256")


def _fact(fact_id: str, field: str, value: object, **kw: object) -> dict[str, object]:
    now_iso = datetime.now(timezone.utc).isoformat()
    base: dict[str, object] = {
        "fact_id": fact_id,
        "entity_id": "ent_1",
        "field": field,
        "value": value,
        "unit": "",
        "source_ref": "src:erp",
        "revision": "rev1",
        "observed_at": now_iso,
        "expires_at": (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat(),
        "visibility": "buyer_visible",
    }
    base.update(kw)
    return base


def _base_req(run_id: str = "r1", **kw: object) -> dict[str, object]:
    data: dict[str, object] = {
        "contract_version": "1.0",
        "run_id": run_id,
        "agent_id": "agt_1",
        "conversation_id": "conv_1",
        "site_scope": "site_1",
        "actor_ref": "actor_a",
        "mode": "proposal_only",
        "provider": "pure-hcir",
        "goal": "create_quote",
        "message": "create quote for sku",
        "snapshot": {
            "mapping_version": "m1",
            "policy_version": "p1",
            "workflow_version": "w1",
            "facts": [
                _fact("f_sku", "sku", "AB-12"),
                _fact("f_qty", "quantity", 5),
            ],
        },
        "allowed_capabilities": [
            {
                "id": _CAP_ID,
                "version": "1",
                "goal_tags": ["create_quote"],
                "input_schema": _CAP_SCHEMA,
            }
        ],
    }
    data.update(kw)
    return data


@pytest.fixture
def closure_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    store = TaskIdempotencyStore(tmp_path / "closure_idem.db")
    set_task_idempotency_store(store)
    _clear_task_run_cache()
    clear_trusted_capabilities()
    register_trusted_capability(
        TrustedCapabilityDefinition(
            capability_id=_CAP_ID,
            version="1",
            input_schema=_CAP_SCHEMA,
            goal_tags=("create_quote",),
            tenant_scope="t_f",
        )
    )
    monkeypatch.setenv("HBLLM_ENV", "development")
    monkeypatch.setenv("HBLLM_JWT_SECRET", _SECRET)

    class _GoodRegistry:
        async def process_dialogue(
            self,
            tenant_id: str,
            text: str,
            *,
            session_id: str = "default",
            principal=None,
            read_only: bool = False,
            deadline_mono: float | None = None,
            max_steps: int | None = None,
            cancel_event=None,
        ):
            assert read_only is True
            return SimpleNamespace(
                is_success=True,
                confidence=0.9,
                pending_intervention=False,
                steps_executed=2,
                turn_status="read_only",
            )

    monkeypatch.setitem(srv_state._state, "cognitive_registry", _GoodRegistry())
    try:
        yield TestClient(app), store
    finally:
        clear_trusted_capabilities()
        set_task_idempotency_store(None)


def test_f01_unsupported_registry_without_read_only_fails_closed(
    closure_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _ = closure_env
    unrestricted_called = False

    class _LegacyRegistry:
        async def process_dialogue(
            self, tenant_id: str, text: str, *, session_id: str = "", principal=None
        ):
            nonlocal unrestricted_called
            unrestricted_called = True
            return SimpleNamespace(is_success=True, confidence=0.99)

    monkeypatch.setitem(srv_state._state, "cognitive_registry", _LegacyRegistry())
    resp = client.post(
        "/v1/tasks/propose",
        json=_base_req("f01_legacy"),
        headers={"Authorization": f"Bearer {_make_token()}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "unsupported"
    assert body["proposal"] is None
    assert "read_only_pathway_unavailable" in body["reason_codes"]
    assert unrestricted_called is False


@pytest.mark.asyncio
async def test_f01_registry_detects_working_graph_mutation_and_exception() -> None:
    reg = CognitiveSystemRegistry(base_memory_dir=None)
    working_g = CognitiveGraph()
    brain_g = CognitiveGraph()
    persist_g = CognitiveGraph()

    class _MutatingSystem:
        tiered_workspace = SimpleNamespace(
            working_state=SimpleNamespace(graph=working_g),
            brain=SimpleNamespace(graph=brain_g),
            persistent=SimpleNamespace(graph=persist_g),
        )
        services = SimpleNamespace(capability_resolver=SimpleNamespace(execution_count=0))
        engine = None

        def process_dialogue(
            self,
            text: str,
            *,
            speaker_id: str = "human",
            session_id: str = "s",
            principal=None,
            read_only: bool = False,
        ):
            # Simulate illicit mutation before raising an exception!
            working_g.add_node(FactNode(id="illicit_node", claim="leak"))
            raise ValueError("boom_after_mutation")

        def close(self) -> None:
            pass

    reg._build = lambda _tid, _prev: _MutatingSystem()  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="read_only_violation:graph:working_state"):
            await reg.process_dialogue(
                "t_mut",
                "hello",
                principal=PrincipalContext(principal_id="u1", trust_tier=TrustTier.MEMBER),
                read_only=True,
            )
        assert reg.get_session_turns("t_mut", "default_session") == []
    finally:
        reg.close_all()


@pytest.mark.asyncio
async def test_f01_real_system_read_only_isolation_and_cancel() -> None:
    from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system

    sys_inst = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="test_f01_ro",
            memory_dir=None,
            tenant_id="t_ro",
            enable_logging=False,
            enable_brain_llm=False,
        )
    )
    try:
        before = (
            sys_inst.tiered_workspace.working_state.graph.content_hash(),
            sys_inst.tiered_workspace.brain.graph.content_hash(),
            sys_inst.tiered_workspace.persistent.graph.content_hash(),
        )
        res = sys_inst.process_dialogue(
            "Remember that the secret vault is in room 99.",
            speaker_id="buyer",
            session_id="s_ro",
            principal=PrincipalContext(principal_id="buyer", trust_tier=TrustTier.MEMBER),
            read_only=True,
            max_steps=50,
        )
        after = (
            sys_inst.tiered_workspace.working_state.graph.content_hash(),
            sys_inst.tiered_workspace.brain.graph.content_hash(),
            sys_inst.tiered_workspace.persistent.graph.content_hash(),
        )
        assert after == before
        assert res.memory_commit_status == "skipped_read_only"
        assert res.steps_executed >= 2

        ev = threading.Event()
        ev.set()
        cancelled = sys_inst.process_dialogue(
            "Hello world",
            read_only=True,
            cancel_event=ev,
        )
        assert cancelled.turn_status == "cancelled"
        assert sys_inst.tiered_workspace.working_state.graph.content_hash() == before[0]
    finally:
        sys_inst.close()


def test_f02_authenticated_scope_delegation_and_cache_isolation(closure_env) -> None:
    client, _ = closure_env

    # Missing Authorization header -> 401
    assert client.post("/v1/tasks/propose", json=_base_req("f02_noauth")).status_code == 401

    # Missing authenticated site_scope claim -> 403
    no_site_tok = jwt.encode(
        {"tenant_id": "t_f", "user_id": "svc_agent", "actor_ref": "actor_a", "role": "member"},
        _SECRET,
        algorithm="HS256",
    )
    r_nosite = client.post(
        "/v1/tasks/propose",
        json=_base_req("f02_nosite"),
        headers={"Authorization": f"Bearer {no_site_tok}"},
    )
    assert r_nosite.status_code == 403
    assert r_nosite.json()["detail"] == "missing_authenticated_site_scope"

    # Cross-site access -> 403
    r_xsite = client.post(
        "/v1/tasks/propose",
        json=_base_req("f02_xsite", site_scope="site_other"),
        headers={"Authorization": f"Bearer {_make_token()}"},
    )
    assert r_xsite.status_code == 403

    # Acting as another actor WITHOUT delegation -> 403
    r_nodeleg = client.post(
        "/v1/tasks/propose",
        json=_base_req("f02_nodeleg", actor_ref="actor_victim"),
        headers={"Authorization": f"Bearer {_make_token()}"},
    )
    assert r_nodeleg.status_code == 403
    assert r_nodeleg.json()["detail"] == "actor_delegation_required"

    # Acting as another actor WITH verified delegation -> 200
    deleg_tok = _make_token(delegated_actor_refs=["actor_victim"])
    r_deleg = client.post(
        "/v1/tasks/propose",
        json=_base_req("f02_deleg", conversation_id="conv_victim", actor_ref="actor_victim"),
        headers={"Authorization": f"Bearer {deleg_tok}"},
    )
    assert r_deleg.status_code == 200
    assert r_deleg.json()["status"] == "proposed"

    # Cached response isolation: different principal with same run_id in same (tenant, site) -> 403
    other_principal_tok = _make_token(user_id="svc_other", delegated_actor_refs=["actor_victim"])
    r_cache_leak = client.post(
        "/v1/tasks/propose",
        json=_base_req("f02_deleg", conversation_id="conv_victim", actor_ref="actor_victim"),
        headers={"Authorization": f"Bearer {other_principal_tok}"},
    )
    assert r_cache_leak.status_code == 403
    assert r_cache_leak.json()["detail"] == "idempotency_scope_mismatch"


def test_f03_trusted_capability_and_strict_json_schema_validation(closure_env) -> None:
    client, _ = closure_env
    hdr = {"Authorization": f"Bearer {_make_token()}"}

    # Direct validator checks for supported keywords and rejected unsupported/malformed schemas
    assert _validate_json_schema_definition(_CAP_SCHEMA) == (True, "ok")
    assert _validate_json_schema_definition({"$ref": "#/defs/x"}) == (
        False,
        "unsupported_schema_constraint",
    )
    assert _validate_json_schema_definition({"oneOf": [{"type": "string"}]}) == (
        False,
        "unsupported_schema_constraint",
    )
    assert _validate_json_schema_definition({"type": "integer", "minimum": 10, "maximum": 5}) == (
        False,
        "malformed_capability_schema",
    )
    assert _validate_json_schema_definition({"type": "string", "pattern": "[unclosed"}) == (
        False,
        "malformed_capability_schema",
    )
    ok, errs = _validate_json_value(
        {"sku": "bad sku!", "quantity": 0, "tags": ["a", "a"], "mode": "warp"},
        _CAP_SCHEMA,
    )
    assert ok is False
    assert set(errs) == {"$.sku", "$.quantity", "$.tags", "$.mode"}

    # Untrusted version -> unsupported
    r_untrusted = client.post(
        "/v1/tasks/propose",
        json=_base_req(
            "f03_ver",
            allowed_capabilities=[
                {"id": _CAP_ID, "version": "99", "goal_tags": ["create_quote"]},
            ],
        ),
        headers=hdr,
    )
    assert r_untrusted.status_code == 200
    assert r_untrusted.json()["status"] == "unsupported"
    assert "untrusted_capability_definition" in r_untrusted.json()["reason_codes"]

    # Caller schema tampering != trusted registered schema -> unsupported
    r_tamper = client.post(
        "/v1/tasks/propose",
        json=_base_req(
            "f03_tamper",
            allowed_capabilities=[
                {
                    "id": _CAP_ID,
                    "version": "1",
                    "goal_tags": ["create_quote"],
                    "input_schema": {"type": "object"},
                },
            ],
        ),
        headers=hdr,
    )
    assert r_tamper.status_code == 200
    assert r_tamper.json()["status"] == "unsupported"
    assert "capability_schema_mismatch" in r_tamper.json()["reason_codes"]

    # Value violates minimum/pattern -> clarify, never proposed
    r_invalid = client.post(
        "/v1/tasks/propose",
        json=_base_req(
            "f03_invalid",
            snapshot={
                "facts": [
                    _fact("f_sku", "sku", "lowercase!"),
                    _fact("f_qty", "quantity", 0),
                ]
            },
        ),
        headers=hdr,
    )
    assert r_invalid.status_code == 200
    assert r_invalid.json()["status"] == "clarify"
    assert r_invalid.json()["proposal"] is None
    assert "argument_schema_validation_failed" in r_invalid.json()["reason_codes"]


def test_f04_output_budget_on_cached_replay_and_cancellation_release(
    closure_env, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, store = closure_env
    hdr = {"Authorization": f"Bearer {_make_token()}"}

    # First call succeeds and caches full response under max_output_bytes=8192.
    r1 = client.post("/v1/tasks/propose", json=_base_req("f04_replay"), headers=hdr)
    assert r1.status_code == 200
    assert r1.json()["status"] == "proposed"
    assert r1.json()["usage"]["native_memory_enforced"] is False

    # Below minimum valid envelope size (512 bytes) -> 422
    r_tiny = client.post(
        "/v1/tasks/propose",
        json=_base_req("f04_tiny", budget={"max_output_bytes": 256}),
        headers=hdr,
    )
    assert r_tiny.status_code == 422

    # Valid small max_output_bytes enforces byte ceiling even when proposal overflows.
    r2 = client.post(
        "/v1/tasks/propose",
        json=_base_req("f04_small", budget={"max_output_bytes": 512}),
        headers=hdr,
    )
    assert r2.status_code == 200
    assert r2.json()["status"] == "budget_exceeded"
    assert len(r2.content) <= 512

    # Direct handler invocation verifies CancelledError sets cancel_event & releases reservation
    # (Starlette BaseHTTPMiddleware converts CancelledError to RuntimeError at HTTP boundary).
    import asyncio as _asyncio

    from hbllm.serving.routes.tasks import TaskProposalRequest, propose_task

    seen_cancel: list[threading.Event] = []

    class _CancellingRegistry:
        async def process_dialogue(
            self,
            tenant_id: str,
            text: str,
            *,
            session_id: str = "",
            principal=None,
            read_only: bool = False,
            cancel_event=None,
        ):
            if cancel_event is not None:
                seen_cancel.append(cancel_event)
            raise _asyncio.CancelledError()

    monkeypatch.setitem(srv_state._state, "cognitive_registry", _CancellingRegistry())
    fake_api_req = SimpleNamespace(
        state=SimpleNamespace(
            tenant_id="t_f",
            site_scope="site_1",
            actor_ref="actor_a",
            principal=PrincipalContext(
                principal_id="svc_agent",
                role_tag="member",
                trust_tier=TrustTier.MEMBER,
                auth_method="jwt",
                auth_confidence=1.0,
            ),
        )
    )
    with pytest.raises(_asyncio.CancelledError):
        _asyncio.run(
            propose_task(fake_api_req, TaskProposalRequest.model_validate(_base_req("f04_cancel")))  # type: ignore[arg-type]
        )
    assert len(seen_cancel) == 1
    assert seen_cancel[0].is_set() is True

    # Reservation was released so store allows a fresh retry immediately!
    state, _ = store.reserve_or_get(
        tenant_id="t_f",
        site_scope="site_1",
        run_id="f04_cancel",
        payload_digest="retry_digest",
        principal_id="svc_agent",
        actor_ref="actor_a",
    )
    assert state == "reserved"


def test_f05_order_independent_evidence_conflict_and_provenance(closure_env) -> None:
    client, _ = closure_env
    hdr = {"Authorization": f"Bearer {_make_token()}"}

    # Conflicting facts for same field -> needs_review REGARDLESS of ordering
    f_sku = _fact("f_sku", "sku", "AB-12")
    f_q1 = _fact("f_q1", "quantity", 5)
    f_q2 = _fact("f_q2", "quantity", 9)

    r_ord1 = client.post(
        "/v1/tasks/propose",
        json=_base_req("f05_ord1", snapshot={"facts": [f_sku, f_q1, f_q2]}),
        headers=hdr,
    )
    r_ord2 = client.post(
        "/v1/tasks/propose",
        json=_base_req("f05_ord2", snapshot={"facts": [f_q2, f_sku, f_q1]}),
        headers=hdr,
    )
    assert r_ord1.json()["status"] == "needs_review"
    assert r_ord2.json()["status"] == "needs_review"
    assert r_ord1.json()["proposal"] is None
    assert r_ord2.json()["proposal"] is None
    assert r_ord1.json()["reason_codes"] == r_ord2.json()["reason_codes"]
    assert r_ord1.json()["evidence_refs"] == ["f_q1", "f_q2"]
    assert r_ord2.json()["evidence_refs"] == ["f_q1", "f_q2"]

    # Duplicate fact_id with conflicting payload -> needs_review
    r_dup = client.post(
        "/v1/tasks/propose",
        json=_base_req(
            "f05_dup",
            snapshot={"facts": [f_sku, f_q1, _fact("f_q1", "quantity", 99)]},
        ),
        headers=hdr,
    )
    assert r_dup.json()["status"] == "needs_review"
    assert "duplicate_fact_id_conflict" in r_dup.json()["reason_codes"]

    # Missing provenance -> needs_review
    bad_prov = {**f_q1, "source_ref": ""}
    r_prov = client.post(
        "/v1/tasks/propose",
        json=_base_req("f05_prov", snapshot={"facts": [f_sku, bad_prov]}),
        headers=hdr,
    )
    assert r_prov.json()["status"] == "needs_review"
    assert "invalid_fact_provenance" in r_prov.json()["reason_codes"]

    # Cross-site fact scope mismatch -> needs_review
    xsite_fact = {**f_q1, "site_scope": "site_other"}
    r_scope = client.post(
        "/v1/tasks/propose",
        json=_base_req("f05_xsite", snapshot={"facts": [f_sku, xsite_fact]}),
        headers=hdr,
    )
    assert r_scope.json()["status"] == "needs_review"
    assert "fact_scope_mismatch" in r_scope.json()["reason_codes"]


def test_sqlite_idempotency_concurrency_and_terminated_process_recovery(tmp_path: Path) -> None:
    db_path = tmp_path / "crash_idem.db"
    TaskIdempotencyStore(db_path)

    # 1. Multi-thread concurrent reserve_or_get: exactly ONE winner gets "reserved".
    def _race(_i: int) -> str:
        s = TaskIdempotencyStore(db_path)
        st, _ = s.reserve_or_get(
            tenant_id="t1",
            site_scope="s1",
            run_id="race_run",
            payload_digest="d1",
            principal_id="p1",
            actor_ref="a1",
        )
        return st

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_race, range(8)))
    assert results.count("reserved") == 1
    assert all(r in ("reserved", "in_progress") for r in results)

    # 2. Subprocess reserves a run and gets SIGKILLed before completing (simulates crash).
    code = (
        "import time, sys\n"
        "from hbllm.hcir.stores.task_idempotency_store import TaskIdempotencyStore\n"
        f"s = TaskIdempotencyStore({str(db_path)!r})\n"
        "st, _ = s.reserve_or_get(tenant_id='t1', site_scope='s1', run_id='crash_run', "
        "payload_digest='dc', principal_id='p1', actor_ref='a1')\n"
        "print(st, flush=True)\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": os.getcwd()},
    )
    assert proc.stdout is not None
    assert proc.stdout.readline().strip() == "reserved"
    proc.kill()
    proc.wait(timeout=5)

    # Fresh store instance after crash observes durable in_progress state (never double-executes!).
    reloaded = TaskIdempotencyStore(db_path)
    st_after_crash, _ = reloaded.reserve_or_get(
        tenant_id="t1",
        site_scope="s1",
        run_id="crash_run",
        payload_digest="dc",
        principal_id="p1",
        actor_ref="a1",
    )
    assert st_after_crash == "in_progress"

    # Explicit recovery releases incomplete reservation cleanly, then retry succeeds.
    reloaded.release_incomplete(
        tenant_id="t1",
        site_scope="s1",
        run_id="crash_run",
        payload_digest="dc",
        principal_id="p1",
        actor_ref="a1",
    )
    st_retry, _ = reloaded.reserve_or_get(
        tenant_id="t1",
        site_scope="s1",
        run_id="crash_run",
        payload_digest="dc",
        principal_id="p1",
        actor_ref="a1",
    )
    assert st_retry == "reserved"
    time.sleep(0.01)
