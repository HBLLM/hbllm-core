"""End-to-end tests for Home Assistant bridge, MQTT/sensor grounding, governance & casual chat."""

from __future__ import annotations

import ast
import asyncio
from pathlib import Path
from typing import Any

import pytest

from hbllm.hcir.graph import HCIRNodeType, SkillNode
from hbllm.hcir.kernel.normative import PrincipalContext
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.types import AuthorityDecision, EpistemicModality, Provenance, TrustTier
from hbllm.network.bus import InProcessBus
from hbllm.network.messages import Message, MessageType
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_home_assistant import (
    HomeAssistantBridge,
    HomeAssistantConfig,
    HomeAssistantPlugin,
    HomeConversationPlugin,
    bootstrap_home_assistant,
    learn_home_routine,
)
from plugins.hbllm_role_trainer import RoleObservationEpisode
from plugins.llm_scaffold.transducer_provider import BoundedLLMTransducerProvider


def _make_home_system(tenant_id: str, world_id: str) -> Any:
    return build_cognitive_system(
        CognitiveSystemConfig(
            world_id=world_id,
            tenant_id=tenant_id,
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )


def test_bootstrap_and_tenant_isolation() -> None:
    sys_a = _make_home_system("home_a", "w_home_a")
    sys_b = _make_home_system("home_b", "w_home_b")
    try:
        res_a = bootstrap_home_assistant(
            sys_a, tenant_id="home_a", owner_id="alice", jurisdiction="LK"
        )
        assert len(res_a.constraint_ids) == 8
        assert len(res_a.resident_skill_ids) == 4
        assert len(res_a.admin_skill_ids) == 4
        assert res_a.hydrated_constructions_count > 0

        # Tenant B has zero constructions or skills from Tenant A
        conv_b = HomeConversationPlugin(sys_b, tenant_id="home_b")
        abstain_b = conv_b.reply("hello")
        assert abstain_b.mode == "hcir_abstain" and abstain_b.used_outer_llm is False
        assert sys_a.tiered_workspace.brain.graph.nodes_by_type(HCIRNodeType.CONSTRUCTION)
        assert not [
            n
            for n in sys_b.tiered_workspace.brain.graph.nodes_by_type(HCIRNodeType.CONSTRUCTION)
            if n.scope.tenant_id == "home_b"
        ]
    finally:
        sys_a.close()
        sys_b.close()


def test_home_authority_quiet_hours_and_taint_firewall() -> None:
    tenant = "home_sec"
    sys_obj = _make_home_system(tenant, "w_home_sec")
    try:
        bootstrap_home_assistant(sys_obj, tenant_id=tenant, owner_id="alice", jurisdiction="LK")
        calls: list[tuple[str, str, dict[str, Any] | None]] = []

        def fake_http(
            method: str,
            url: str,
            body: dict[str, Any] | None,
            _headers: dict[str, str],
            _timeout: float,
        ) -> dict[str, Any]:
            calls.append((method, url, body))
            return {"ok": True}

        bridge = HomeAssistantBridge(
            HomeAssistantConfig("http://ha.local:8123", "tok", tenant, "alice", "LK"),
            sys_obj,
            transport=fake_http,
        )

        admin = PrincipalContext("alice", "owner", TrustTier.ADMIN, "biometric", 0.99)
        family = PrincipalContext("bob", "family", TrustTier.MEMBER, "token", 0.95)
        guest = PrincipalContext("eva", "visitor", TrustTier.GUEST, "badge", 0.90)
        intruder = PrincipalContext("x", "intruder", TrustTier.UNTRUSTED, "none", 0.0)

        deny_values = (
            AuthorityDecision.DENY.value,
            AuthorityDecision.DENY_AND_ALERT.value,
        )

        # Intruder blocked from lights
        out_int = bridge.execute_device_action(
            domain="light", service="turn_on", entity_id="light.hall", principal=intruder
        )
        assert out_int.allowed is False
        assert out_int.decision in deny_values
        assert len(calls) == 0

        # Guest allowed to toggle shared lights
        out_guest = bridge.execute_device_action(
            domain="light", service="turn_on", entity_id="light.hall", principal=guest
        )
        assert out_guest.allowed is True
        assert calls[-1][1].endswith("/api/services/light/turn_on")

        # Family blocked from locks
        out_lock_fam = bridge.execute_device_action(
            domain="lock", service="unlock", entity_id="lock.front_door", principal=family
        )
        assert out_lock_fam.allowed is False
        assert out_lock_fam.decision in deny_values

        # Family camera access triggers CONFIRM_WITH_HIGHER_ROLE without HTTP dispatch
        out_cam_fam = bridge.execute_device_action(
            domain="camera", service="snapshot", entity_id="camera.living_room", principal=family
        )
        assert out_cam_fam.allowed is False
        assert out_cam_fam.decision == AuthorityDecision.CONFIRM_WITH_HIGHER_ROLE.value

        # Quiet hours (hour=23) blocks loud media for non-admin
        out_quiet = bridge.execute_device_action(
            domain="media_player",
            service="play",
            entity_id="media_player.living_room",
            principal=family,
            runtime_context={"hour": 23},
            loud=True,
        )
        assert out_quiet.allowed is False
        assert out_quiet.decision in deny_values

        # Epistemic taint firewall blocks non-executable FICTIONAL provenance even for owner
        fictional_prov = Provenance(
            created_by="story_text",
            epistemic_modality=EpistemicModality.FICTIONAL,
            non_executable=True,
        )
        out_tainted = bridge.execute_device_action(
            domain="light",
            service="turn_on",
            entity_id="light.hall",
            principal=admin,
            source_provenance=fictional_prov,
        )
        assert out_tainted.allowed is False
        assert out_tainted.decision in deny_values

        # Verified ADMIN unlocks front door cleanly
        out_admin = bridge.execute_device_action(
            domain="lock", service="unlock", entity_id="lock.front_door", principal=admin
        )
        assert out_admin.allowed is True
        assert out_admin.audit_node_id is not None
        assert len(calls) == 2
    finally:
        sys_obj.close()


def test_ha_state_sync_mqtt_and_manual_contradiction_verification() -> None:
    tenant = "home_sens"
    sys_obj = _make_home_system(tenant, "w_home_sens")
    try:
        ReadingCurriculumIngestor().ingest_book(
            "Solar inverter battery temperature must stay below 45 degrees.",
            sys_obj.workspace,
            source_name="solar_manual.md",
        )
        fake_states = [
            {
                "entity_id": "sensor.solar_inverter_battery_temperature",
                "state": "58.5",
                "attributes": {"unit_of_measurement": "C"},
            },
            {
                "entity_id": "binary_sensor.front_door",
                "state": "on",
                "attributes": {},
            },
        ]

        def fake_http(
            _method: str,
            _url: str,
            _body: dict[str, Any] | None,
            _headers: dict[str, str],
            _timeout: float,
        ) -> list[dict[str, Any]]:
            return fake_states

        bridge = HomeAssistantBridge(
            HomeAssistantConfig("http://ha.local:8123", "tok", tenant, "alice"),
            sys_obj,
            transport=fake_http,
        )
        sync = bridge.sync_states_to_workspace(verify_against_manuals=True)
        assert sync.numeric_channels == 1
        assert sync.discrete_events == 1
        assert sync.committed_ops > 0
        assert len(sync.contradictions) >= 1
        assert sync.contradictions[0]["verdict"] == "contradicts"

        # MQTT JSON ingestion also commits cleanly without errors
        mqtt_sync = bridge.ingest_mqtt_payload(
            topic="zigbee2mqtt/hall/climate",
            payload='{"humidity": 72.0, "unit": "%"}',
            verify_against_manuals=False,
        )
        assert mqtt_sync.numeric_channels == 1
        assert mqtt_sync.committed_ops > 0
    finally:
        sys_obj.close()


def test_learn_home_routine_consolidates_executable_skill() -> None:
    tenant = "home_skill"
    sys_obj = _make_home_system(tenant, "w_home_skill")
    try:
        bootstrap_home_assistant(sys_obj, tenant_id=tenant, owner_id="alice")
        ep1 = RoleObservationEpisode(
            steps=(
                (
                    "toggle_light",
                    {"target": "light.living", "governance_capability": "home.lights.turn_off"},
                ),
                ("lock_door", {"target": "lock.front", "governance_capability": "home.lock.lock"}),
            ),
            success=True,
        )
        ep2 = RoleObservationEpisode(
            steps=(
                (
                    "toggle_light",
                    {"target": "light.hall", "governance_capability": "home.lights.turn_off"},
                ),
                ("lock_door", {"target": "lock.back", "governance_capability": "home.lock.lock"}),
            ),
            success=True,
        )
        report = learn_home_routine(sys_obj, [ep1, ep2], tenant_id=tenant, domain="smart_home")
        assert isinstance(report, dict)
        assert report.get("promoted_count", 0) >= 1

        skills = [
            n
            for n in sys_obj.tiered_workspace.persistent.graph.nodes_by_type(HCIRNodeType.SKILL)
            if isinstance(n, SkillNode) and n.scope.tenant_id == tenant
        ]
        assert len(skills) >= 9
        assert all(bool(s.bytecode_stream) for s in skills)
    finally:
        sys_obj.close()


@pytest.mark.asyncio
async def test_home_assistant_plugin_message_bus_subscriptions() -> None:
    tenant = "home_bus"
    sys_obj = _make_home_system(tenant, "w_home_bus")
    bus = InProcessBus()
    await bus.start()
    try:
        bootstrap_home_assistant(sys_obj, tenant_id=tenant, owner_id="alice")
        calls: list[str] = []

        def fake_http(
            method: str,
            url: str,
            _body: dict[str, Any] | None,
            _headers: dict[str, str],
            _timeout: float,
        ) -> dict[str, Any]:
            calls.append(f"{method} {url}")
            return {"ok": True}

        bridge = HomeAssistantBridge(
            HomeAssistantConfig("http://ha.local:8123", "tok", tenant, "alice"),
            sys_obj,
            transport=fake_http,
        )
        plugin = HomeAssistantPlugin(
            bridge,
            trusted_command_sources=frozenset({"flutter_app"}),
            trusted_sensor_sources=frozenset({"mqtt_bridge"}),
            principal_resolver=lambda m: PrincipalContext(
                principal_id=str(m.user_id),
                role_tag="visitor",
                trust_tier=TrustTier.GUEST,
                auth_method="jwt",
                auth_confidence=0.92,
            ),
        )
        await plugin.start(bus)

        cmd_results: list[Message] = []
        mqtt_results: list[Message] = []
        await bus.subscribe("home.command.result", lambda m: _collect(cmd_results, m))
        await bus.subscribe("home.sensor.synced", lambda m: _collect(mqtt_results, m))

        cmd_msg = Message(
            type=MessageType.COMMAND,
            source_node_id="flutter_app",
            tenant_id=tenant,
            user_id="guest_eva",
            is_security_cleared=True,
            topic="home.command",
            payload={
                "domain": "light",
                "service": "toggle",
                "entity_id": "light.kitchen",
                "principal_id": "guest_eva",
                "role_tag": "visitor",
                "trust_tier": int(TrustTier.GUEST),
                "auth_method": "jwt",
                "auth_confidence": 0.92,
            },
        )
        await bus.publish("home.command", cmd_msg)
        await bus.publish(
            "home.mqtt.message",
            Message(
                type=MessageType.EVENT,
                source_node_id="mqtt_bridge",
                tenant_id=tenant,
                topic="home.mqtt.message",
                payload={"mqtt_topic": "home/tank/level", "mqtt_payload": "88.0"},
            ),
        )
        await asyncio.sleep(0.1)

        assert len(cmd_results) == 1
        assert cmd_results[0].payload["allowed"] is True
        assert calls == ["POST http://ha.local:8123/api/services/light/toggle"]
        assert len(mqtt_results) == 1
        assert mqtt_results[0].payload["numeric_channels"] == 1
        await plugin.stop()
    finally:
        await bus.stop()
        sys_obj.close()


async def _collect(bucket: list[Message], msg: Message) -> None:
    bucket.append(msg)


def test_two_tier_casual_conversation_en_si_ta_and_readonly_outer_llm() -> None:
    tenant = "home_chat"
    sys_obj = _make_home_system(tenant, "w_home_chat")
    try:
        bootstrap_home_assistant(sys_obj, tenant_id=tenant, owner_id="alice")
        ha_calls: list[str] = []

        def fake_http(
            method: str,
            url: str,
            _body: dict[str, Any] | None,
            _headers: dict[str, str],
            _timeout: float,
        ) -> dict[str, Any]:
            ha_calls.append(f"{method} {url}")
            return {}

        bridge = HomeAssistantBridge(
            HomeAssistantConfig("http://ha.local:8123", "tok", tenant, "alice"),
            sys_obj,
            transport=fake_http,
        )
        bridge.ingest_ha_states(
            [
                {
                    "entity_id": "sensor.living_room_temperature",
                    "state": "27.4",
                    "attributes": {"unit_of_measurement": "C"},
                }
            ],
            verify_against_manuals=False,
        )

        # Tier A: Core Pure-HCIR en / si / ta casual chat, speaker slots & bottom-up phrase induction
        pure_conv = HomeConversationPlugin(sys_obj, tenant_id=tenant, bridge=bridge)
        r_en = pure_conv.reply("Hello!", speaker_id="alice_home", language="en")
        r_si = pure_conv.reply("ආයුබෝවන්!", speaker_id="alice_si", language="si")
        r_ta = pure_conv.reply("வணக்கம்!", speaker_id="alice_ta", language="ta")
        r_intro = pure_conv.reply("My name is Alice.", speaker_id="alice_home", language="en")
        assert r_en.mode == "hcir_social" and r_en.used_outer_llm is False
        assert r_si.mode == "hcir_social" and r_si.language == "si"
        assert r_ta.mode == "hcir_social" and r_ta.language == "ta"
        assert r_intro.mode == "hcir_social" and "Alice" in r_intro.text

        # Structured sensor state snapshot without hardcoded prose
        snap = pure_conv.home_status_snapshot()
        assert snap["living_room_temperature"]["value"] == pytest.approx(27.4)

        # Teach generalized household exchange bottom-up via Rust anti_unify_surface_pairs
        induced = pure_conv.teach_examples(
            [
                ("movie night in lounge?", "Dimming lounge lights for movie night!"),
                ("movie night in den?", "Dimming den lights for movie night!"),
            ],
            language="en",
            pragmatic_act="home_scene_chat",
            min_support=2,
        )
        assert any(c.syntactic_template == "movie night in {slot_0}" for c, _ in induced)
        r_custom = pure_conv.reply(
            "movie night in bedroom?", speaker_id="alice_home", language="en"
        )
        assert r_custom.mode == "hcir_social" and "bedroom" in r_custom.text.lower()

        r_abstain = pure_conv.reply("zorp blim?", speaker_id="alice_home", language="en")
        assert r_abstain.mode == "hcir_abstain" and r_abstain.used_outer_llm is False

        # Tier B: Optional outer LLM casual banter commits zero skills/beliefs/constructions or HA calls
        persistent_before = len(
            [
                n
                for n in sys_obj.tiered_workspace.persistent.graph.all_nodes()
                if n.node_type != HCIRNodeType.EPISODE
            ]
        )
        outer_provider = BoundedLLMTransducerProvider(
            transport_fn=lambda _msgs, _max_tok, _temp: (
                "Rainy evenings are cozy indoors — enjoy the cool breeze!"
            )
        )
        banter_conv = HomeConversationPlugin(
            sys_obj,
            tenant_id=tenant,
            bridge=bridge,
            casual_llm_provider=outer_provider,
        )
        r_banter = banter_conv.reply("zorp blim?", speaker_id="alice_home", language="en")
        assert r_banter.mode == "outer_llm_casual"
        assert r_banter.used_outer_llm is True
        assert r_banter.epistemic_modality == "fictional"
        assert ha_calls == []
        persistent_after = len(
            [
                n
                for n in sys_obj.tiered_workspace.persistent.graph.all_nodes()
                if n.node_type != HCIRNodeType.EPISODE
            ]
        )
        assert persistent_after == persistent_before
    finally:
        sys_obj.close()


def test_home_assistant_conversation_has_zero_hardcoded_texts() -> None:
    """Verify conversation.py stays completely free of hardcoded natural-language texts."""
    conv_path = Path(__file__).resolve().parents[1] / "conversation.py"
    source = conv_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(conv_path))
    forbidden = (
        "hello",
        "good morning",
        "good night",
        "thank you",
        "how are you",
        "doing well",
        "ආයුබෝවන්",
        "ස්තුතියි",
        "வணக்கம்",
        "நன்றி",
    )
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.strip().lower()
            for lit in forbidden:
                assert lit not in low, f"Hardcoded lexical string {lit!r} in conversation.py"
