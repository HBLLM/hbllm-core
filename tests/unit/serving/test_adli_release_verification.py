"""ADLI Final Release Verification Tests (#4 Production Capability Manifest & #5 Concurrent Real Runtime)."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path

import pytest

from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.types import TrustTier
from hbllm.serving.api import app, lifespan
from hbllm.serving.cognitive_registry import CognitiveSystemRegistry
from hbllm.serving.routes.tasks import (
    TrustedCapabilityDefinition,
    clear_trusted_capabilities,
    load_trusted_capabilities_from_file,
    register_trusted_capability,
    resolve_trusted_capability,
)


def test_production_trusted_capability_manifest_loader_and_atomic_rejection(
    tmp_path: Path,
) -> None:
    clear_trusted_capabilities()
    try:
        good_path = tmp_path / "trusted_caps.json"
        good_path.write_text(
            json.dumps(
                {
                    "capabilities": [
                        {
                            "capability_id": "catalog.lookup",
                            "version": "1",
                            "tenant_scope": "t_prod",
                            "description": "lookup item details",
                            "goal_tags": ["lookup"],
                            "input_schema": {
                                "type": "object",
                                "properties": {"sku": {"type": "string", "minLength": 2}},
                                "required": ["sku"],
                                "additionalProperties": False,
                            },
                        }
                    ]
                }
            ),
            encoding="utf-8",
        )
        assert load_trusted_capabilities_from_file(good_path) == 1
        resolved = resolve_trusted_capability("t_prod", "catalog.lookup", "1")
        assert resolved is not None
        assert resolved.capability_id == "catalog.lookup"
        assert resolve_trusted_capability("t_other", "catalog.lookup", "1") is None
        assert resolve_trusted_capability("t_prod", "catalog.lookup", "2") is None

        # Atomic rejection: second entry uses unsupported "$ref"; first entry MUST NOT register.
        bad_path = tmp_path / "bad_caps.json"
        bad_path.write_text(
            json.dumps(
                [
                    {
                        "capability_id": "should.not.register",
                        "version": "1",
                        "input_schema": {"type": "object"},
                    },
                    {
                        "capability_id": "unsupported.ref",
                        "version": "1",
                        "input_schema": {"$ref": "#/defs/foo"},
                    },
                ]
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="unsupported_schema_constraint"):
            load_trusted_capabilities_from_file(bad_path)
        assert resolve_trusted_capability("*", "should.not.register", "1") is None

        # Direct registration also rejects malformed/unsupported schemas.
        with pytest.raises(ValueError, match="unsupported_schema_constraint"):
            register_trusted_capability(
                TrustedCapabilityDefinition(
                    capability_id="bad.direct",
                    version="1",
                    input_schema={"oneOf": [{"type": "string"}]},
                )
            )
    finally:
        clear_trusted_capabilities()


@pytest.mark.asyncio
async def test_lifespan_loads_trusted_capabilities_from_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    clear_trusted_capabilities()
    manifest = tmp_path / "lifespan_caps.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "capability_id": "lifespan.echo",
                    "version": "1",
                    "tenant_scope": "*",
                    "input_schema": {"type": "object", "properties": {"msg": {"type": "string"}}},
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("HBLLM_ENV", "development")
    monkeypatch.setenv("HBLLM_TRUSTED_CAPABILITIES_PATH", str(manifest))
    try:
        async with lifespan(app):
            resolved = resolve_trusted_capability("any_tenant", "lifespan.echo", "1")
            assert resolved is not None
            assert resolved.capability_id == "lifespan.echo"
    finally:
        clear_trusted_capabilities()


@pytest.mark.asyncio
async def test_real_registry_concurrent_readonly_cancel_and_budgets() -> None:
    reg = CognitiveSystemRegistry(base_memory_dir=None, enable_grounding=False)
    try:
        sys_a = reg.get_or_create("tenant_a")
        sys_b = reg.get_or_create("tenant_b")

        def _digests(sys_inst) -> tuple[str, str, str]:
            return (
                sys_inst.tiered_workspace.working_state.graph.content_hash(),
                sys_inst.tiered_workspace.brain.graph.content_hash(),
                sys_inst.tiered_workspace.persistent.graph.content_hash(),
            )

        before_a = _digests(sys_a)
        before_b = _digests(sys_b)

        p_a = PrincipalContext(
            principal_id="user_a", role_tag="member", trust_tier=TrustTier.MEMBER
        )
        p_b = PrincipalContext(
            principal_id="user_b", role_tag="member", trust_tier=TrustTier.MEMBER
        )

        now = time.monotonic()
        cancel_ev = threading.Event()
        cancel_ev.set()

        # Fire concurrent read-only turns across same & separate tenants plus budget/cancel probes.
        results = await asyncio.gather(
            reg.process_dialogue(
                "tenant_a",
                "Remember that secret X equals 42.",
                session_id="s1",
                principal=p_a,
                read_only=True,
                deadline_mono=now + 5.0,
                max_steps=50,
            ),
            reg.process_dialogue(
                "tenant_a",
                "Store policy Y in long term memory.",
                session_id="s2",
                principal=p_a,
                read_only=True,
                deadline_mono=now + 5.0,
                max_steps=50,
            ),
            reg.process_dialogue(
                "tenant_b",
                "What is the status of project Z?",
                session_id="s1",
                principal=p_b,
                read_only=True,
                deadline_mono=now + 5.0,
                max_steps=50,
            ),
            reg.process_dialogue(
                "tenant_a",
                "This must abort due to step cap.",
                session_id="s3",
                principal=p_a,
                read_only=True,
                deadline_mono=now + 5.0,
                max_steps=1,
            ),
            reg.process_dialogue(
                "tenant_b",
                "This must abort due to expired deadline.",
                session_id="s2",
                principal=p_b,
                read_only=True,
                deadline_mono=now - 1.0,
                max_steps=50,
            ),
            reg.process_dialogue(
                "tenant_a",
                "This must abort due to cancellation.",
                session_id="s4",
                principal=p_a,
                read_only=True,
                cancel_event=cancel_ev,
            ),
            return_exceptions=True,
        )

        # Normal concurrent read-only turns succeeded with zero mutations.
        for idx in (0, 1, 2):
            res = results[idx]
            assert not isinstance(res, BaseException), f"unexpected exception at {idx}: {res}"
            assert res.memory_commit_status == "skipped_read_only"
            assert res.steps_executed >= 2

        # Step budget exhausted cleanly with zero mutations.
        step_res = results[3]
        assert not isinstance(step_res, BaseException)
        assert step_res.turn_status == "budget_exceeded"
        assert step_res.memory_commit_status == "skipped_read_only"

        # Expired deadline aborted cleanly with zero mutations.
        dl_res = results[4]
        assert not isinstance(dl_res, BaseException)
        assert dl_res.turn_status == "budget_exceeded"
        assert dl_res.memory_commit_status == "skipped_read_only"

        # Pre-set cancellation aborted before execution without mutating state.
        assert isinstance(results[5], RuntimeError)
        assert "cancelled" in str(results[5])

        assert _digests(sys_a) == before_a
        assert _digests(sys_b) == before_b
        assert reg.get_session_turns("tenant_a", "s1") == []
        assert reg.get_session_turns("tenant_a", "s2") == []
        assert reg.get_session_turns("tenant_b", "s1") == []
    finally:
        reg.close_all()
