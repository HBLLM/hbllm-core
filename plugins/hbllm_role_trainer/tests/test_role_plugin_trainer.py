"""End-to-end tests for minimal role seeds and plugin-driven bottom-up training."""

from __future__ import annotations

from hbllm.hcir.graph import SkillNode
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.hbllm_role_trainer import (
    RoleAffordance,
    RoleObservationEpisode,
    RolePluginTrainer,
    RoleSeedPack,
)


def test_washing_machine_user_vs_technician_roles_learn_bottom_up() -> None:
    """Same core learns distinct workflows per role from minimal seeds + observed episodes."""
    trainer = RolePluginTrainer()

    # Role 1: Everyday User (only basic button affordances -> learns when/how to run cycles)
    user_tenant = "wm_user"
    user_sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="wm_user_world",
            tenant_id=user_tenant,
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        user_seed = RoleSeedPack(
            role_name="operator",
            domain="appliance_washing_machine",
            affordances=(
                RoleAffordance(
                    action_id="select_cycle",
                    description="Turn cycle dial to choose wash mode",
                    params_template={"target": "?mode"},
                ),
                RoleAffordance(
                    action_id="start_wash",
                    description="Press start button",
                    params_template={"target": "?drum"},
                ),
            ),
        )
        seed_ids = trainer.bootstrap_minimal_seed(user_sys, user_seed, tenant_id=user_tenant)
        assert len(seed_ids) == 2

        user_res = trainer.observe_and_learn(
            user_sys,
            [
                RoleObservationEpisode(
                    steps=(
                        ("select_cycle", {"target": "delicate_cycle"}),
                        ("start_wash", {"target": "drum_main"}),
                    )
                ),
                RoleObservationEpisode(
                    steps=(
                        ("select_cycle", {"target": "heavy_cycle"}),
                        ("start_wash", {"target": "drum_unit"}),
                    )
                ),
            ],
            tenant_id=user_tenant,
            domain="appliance_washing_machine",
        )
        assert user_res["promoted_count"] >= 1
        assert user_res["max_hierarchy_level"] >= 2

        user_skills = [
            n
            for n in user_sys.tiered_workspace.persistent.graph.nodes_by_type(HCIRNodeType.SKILL)
            if isinstance(n, SkillNode) and int((n.properties or {}).get("hierarchy_level", 1)) >= 2
        ]
        assert user_skills
        assert set(seed_ids) <= set((user_skills[0].properties or {}).get("callee_skills", []))
    finally:
        user_sys.close()

    # Role 2: Technician (diagnostic & repair affordances -> learns fault-to-fix workflows)
    tech_tenant = "wm_technician"
    tech_sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="wm_tech_world",
            tenant_id=tech_tenant,
            memory_dir=None,
            enable_grounding=False,
            enable_brain_llm=False,
            load_core_priors=False,
        )
    )
    try:
        tech_seed = RoleSeedPack(
            role_name="technician",
            domain="appliance_washing_machine_service",
            affordances=(
                RoleAffordance(
                    action_id="read_error_code",
                    description="Inspect controller error register",
                    params_template={"target": "?panel"},
                ),
                RoleAffordance(
                    action_id="inspect_drain_pump",
                    description="Check drain pump impeller and filter",
                    params_template={"target": "?pump"},
                ),
                RoleAffordance(
                    action_id="replace_pump",
                    description="Swap defective drain pump assembly",
                    params_template={"target": "?pump"},
                ),
            ),
            seed_facts=(("error_e24", "indicates", "blocked_drain_pump"),),
        )
        tech_seed_ids = trainer.bootstrap_minimal_seed(tech_sys, tech_seed, tenant_id=tech_tenant)
        assert len(tech_seed_ids) == 3

        tech_res = trainer.observe_and_learn(
            tech_sys,
            [
                RoleObservationEpisode(
                    steps=(
                        ("read_error_code", {"target": "panel_a"}),
                        ("inspect_drain_pump", {"target": "pump_a"}),
                        ("replace_pump", {"target": "pump_a"}),
                    )
                ),
                RoleObservationEpisode(
                    steps=(
                        ("read_error_code", {"target": "panel_b"}),
                        ("inspect_drain_pump", {"target": "pump_b"}),
                        ("replace_pump", {"target": "pump_b"}),
                    )
                ),
            ],
            tenant_id=tech_tenant,
            domain="appliance_washing_machine_service",
        )
        assert tech_res["promoted_count"] >= 1
        assert tech_res["max_hierarchy_level"] >= 2

        tech_skills = [
            n
            for n in tech_sys.tiered_workspace.persistent.graph.nodes_by_type(HCIRNodeType.SKILL)
            if isinstance(n, SkillNode) and int((n.properties or {}).get("hierarchy_level", 1)) >= 2
        ]
        assert tech_skills
        assert set(tech_seed_ids) <= set((tech_skills[0].properties or {}).get("callee_skills", []))
        assert all(n.scope.tenant_id == tech_tenant for n in tech_skills)
    finally:
        tech_sys.close()
