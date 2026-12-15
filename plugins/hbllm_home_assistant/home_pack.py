"""Home Assistant governance, role-seed bootstrap, and bottom-up routine learning."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.seed.loader import hydrate_constructions
from plugins.hbllm_governance_packs import (
    install_home_authority_pack,
    install_jurisdiction_law_pack,
    install_universal_safety_pack,
)
from plugins.hbllm_role_trainer import (
    RoleAffordance,
    RoleObservationEpisode,
    RolePluginTrainer,
    RoleSeedPack,
)

HOME_DOMAIN_CAPABILITY_MAP: dict[str, str] = {
    "lock": "home.lock",
    "alarm_control_panel": "security.alarm",
    "light": "home.lights",
    "climate": "home.climate",
    "switch": "home.switch",
    "media_player": "home.audio",
    "camera": "home.camera",
    "cover": "home.door",
    "sensor": "home.sensor",
    "binary_sensor": "home.sensor",
}


def capability_for_ha_service(
    domain: str,
    service: str,
    *,
    loud: bool = False,
    service_data: Mapping[str, Any] | None = None,
) -> str:
    """Map a Home Assistant `(domain, service)` pair onto ADR 009 capability syntax."""
    dom = domain.strip().lower()
    svc = service.strip().lower()
    if svc == "emergency_open" or (dom == "cover" and "emergency" in svc):
        return "home.door.egress"
    effective_loud = bool(loud)
    if dom == "media_player" and not effective_loud:
        if svc in ("volume_up", "set_volume"):
            effective_loud = True
        if isinstance(service_data, Mapping):
            raw_vol = service_data.get("volume_level")
            if (
                isinstance(raw_vol, (int, float))
                and not isinstance(raw_vol, bool)
                and float(raw_vol) >= 0.7
            ):
                effective_loud = True
            sound_mode = str(service_data.get("sound_mode", "") or "").lower()
            if any(tok in sound_mode for tok in ("loud", "party", "max")):
                effective_loud = True
    prefix = HOME_DOMAIN_CAPABILITY_MAP.get(dom, f"home.{dom}")
    if dom == "media_player" and effective_loud:
        return f"{prefix}.loud_{svc}"
    return f"{prefix}.{svc}"


def resident_role_seed_pack() -> RoleSeedPack:
    """Minimal declarative affordances for everyday household residents/guests."""
    return RoleSeedPack(
        role_name="home_resident",
        domain="smart_home",
        affordances=(
            RoleAffordance(
                action_id="toggle_light",
                capability="motor.interact",
                description="Toggle room lighting state via Home Assistant",
                params_template={
                    "entity_id": "?entity_id",
                    "governance_capability": "home.lights.toggle",
                },
            ),
            RoleAffordance(
                action_id="set_climate",
                capability="motor.interact",
                description="Adjust HVAC or thermostat target temperature",
                params_template={
                    "entity_id": "?entity_id",
                    "temperature": "?temperature",
                    "governance_capability": "home.climate.set_temperature",
                },
            ),
            RoleAffordance(
                action_id="check_sensor",
                capability="sensor.read",
                description="Inspect grounded home telemetry sensor state",
                params_template={
                    "entity_id": "?entity_id",
                    "governance_capability": "home.sensor.read",
                },
            ),
            RoleAffordance(
                action_id="play_media",
                capability="motor.interact",
                description="Play media or voice chime on a room speaker",
                params_template={
                    "entity_id": "?entity_id",
                    "governance_capability": "home.audio.play",
                },
            ),
        ),
        seed_facts=(
            ("smart_home", "has_device", "light"),
            ("smart_home", "has_device", "climate"),
            ("smart_home", "has_device", "sensor"),
            ("smart_home", "has_device", "media_player"),
        ),
    )


def admin_role_seed_pack() -> RoleSeedPack:
    """Minimal declarative affordances for verified homeowners/admins."""
    return RoleSeedPack(
        role_name="home_admin",
        domain="smart_home",
        affordances=(
            RoleAffordance(
                action_id="lock_door",
                capability="motor.interact",
                description="Lock or secure an entryway smart lock",
                params_template={
                    "entity_id": "?entity_id",
                    "governance_capability": "home.lock.lock",
                },
            ),
            RoleAffordance(
                action_id="arm_security",
                capability="motor.interact",
                description="Arm home security alarm panel",
                params_template={
                    "entity_id": "?entity_id",
                    "governance_capability": "security.alarm.arm",
                },
            ),
            RoleAffordance(
                action_id="inspect_camera",
                capability="sensor.read",
                description="Capture a snapshot from an interior/exterior camera",
                params_template={
                    "entity_id": "?entity_id",
                    "governance_capability": "home.camera.snapshot",
                },
            ),
            RoleAffordance(
                action_id="emergency_egress",
                capability="motor.interact",
                description="Trigger Tier-0 emergency egress door/cover release",
                params_template={
                    "entity_id": "?entity_id",
                    "governance_capability": "home.door.egress",
                },
            ),
        ),
        seed_facts=(
            ("smart_home", "has_device", "lock"),
            ("smart_home", "has_device", "alarm_control_panel"),
            ("smart_home", "has_device", "camera"),
            ("smart_home", "has_device", "cover"),
        ),
    )


@dataclass(frozen=True)
class HomeBootstrapResult:
    """IDs and counts committed during smart-home initialization."""

    constraint_ids: tuple[str, ...]
    resident_skill_ids: tuple[str, ...]
    admin_skill_ids: tuple[str, ...]
    hydrated_constructions_count: int


def bootstrap_home_assistant(
    system: Any,
    *,
    tenant_id: str,
    owner_id: str,
    jurisdiction: str = "LK",
    hydrate_seed_constructions: bool = True,
) -> HomeBootstrapResult:
    """Install Tier 0-2 home governance packs, minimal role seeds, and core `.hcir` constructions."""
    t0_ids = install_universal_safety_pack(system, tenant_id=tenant_id)
    t1_ids = install_jurisdiction_law_pack(system, jurisdiction=jurisdiction, tenant_id=tenant_id)
    t2_ids = install_home_authority_pack(system, owner_id=owner_id, tenant_id=tenant_id)

    trainer = RolePluginTrainer()
    resident_ids = trainer.bootstrap_minimal_seed(
        system, resident_role_seed_pack(), tenant_id=tenant_id
    )
    admin_ids = trainer.bootstrap_minimal_seed(system, admin_role_seed_pack(), tenant_id=tenant_id)

    hydrated_count = 0
    if hydrate_seed_constructions:
        hydrated_count = hydrate_constructions(
            system.tiered_workspace,
            grant=system.tiered_workspace.system_grant,
            tenant_id=tenant_id,
        )

    return HomeBootstrapResult(
        constraint_ids=tuple((*t0_ids, *t1_ids, *t2_ids)),
        resident_skill_ids=tuple(resident_ids),
        admin_skill_ids=tuple(admin_ids),
        hydrated_constructions_count=hydrated_count,
    )


def learn_home_routine(
    system: Any,
    episodes: Sequence[RoleObservationEpisode],
    *,
    tenant_id: str,
    domain: str = "smart_home",
) -> dict[str, Any]:
    """Consolidate repeated smart-home action demonstrations bottom-up into ISA v2 SkillNodes."""
    return RolePluginTrainer().observe_and_learn(
        system,
        episodes,
        tenant_id=tenant_id,
        domain=domain,
    )
