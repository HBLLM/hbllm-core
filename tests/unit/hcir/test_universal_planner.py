"""Tests for Domain-Blind Universal Planning Core, Symbolic Seeds, and Bottom-Up Skills."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from hbllm.hcir.graph import HCIRNodeType
from hbllm.hcir.planning.universal import (
    ActionSchema,
    GoalSpec,
    SymbolicObservation,
    UniversalSymbolicPlanner,
    canonical_state_signature,
)
from hbllm.hcir.skills.induction import SkillInductionEngine
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.percept import EpisodeBoundary, EpisodeBoundaryKind
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def test_seed_actions_skills_knowledge_memories_from_hcir_yaml(tmp_path: Path) -> None:
    """Seed actions, skills, knowledge, memories, and goals cleanly from a `.hcir.yaml` file."""
    seed_file = tmp_path / "workflow_seed.hcir.yaml"
    seed_file.write_text(
        """
version: "2.0.0"
actions:
  - id: act_login
    action_id: login
    intent: authenticate_session
    action_type: api_call
    parameters:
      token_type: bearer
    tags: [auth]
  - id: act_deploy
    action_id: deploy
    intent: release_artifact
    action_type: api_call
knowledge:
  - id: know_auth_before_deploy
    label: auth_required
    definition: Session must be authenticated before deploying artifacts.
    domain: workflow
memories:
  - id: mem_default_env
    claim: Production deployments require verified build status.
    confidence: 0.95
goals:
  - id: goal_deployed
    description: Reach deployed=True
    properties:
      target_facts:
        deployed: true
skills:
  - id: seed_skill_probe_session
    skill_name: probe_session
    description: Initial seeded session inspection skill
    parameters:
      - name: "?params"
        type: dict
    bytecode_stream:
      author: workflow_seed
      description: Probe workflow state
      instructions:
        - opcode: EXECUTE
          params:
            capability: motor.interact
            params:
              action_id: login
            bind: "$r0"
        - opcode: RETURN
          params:
            yield: ["$r0"]
""",
        encoding="utf-8",
    )

    system = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="workflow_seed_test",
            memory_dir=None,
            enable_grounding=False,
            plugin_seed_paths=(seed_file,),
        )
    )
    brain = system.tiered_workspace.brain
    assert brain.graph.get_node("act_login") is not None
    assert brain.graph.get_node("know_auth_before_deploy") is not None
    assert brain.graph.get_node("mem_default_env") is not None
    assert brain.graph.get_node("goal_deployed") is not None
    assert brain.graph.get_node("seed_skill_probe_session") is not None

    planner: UniversalSymbolicPlanner = system.engine.planner
    assert "login" in planner.action_schemas
    assert "deploy" in planner.action_schemas
    assert "goal_deployed" in planner.goals
    assert "mem_default_env" in planner.seeded_memories
    assert "seed_skill_probe_session" in planner.consolidated_skills


def test_bottom_up_prerequisite_skill_and_multi_step_workflow_plan() -> None:
    """Verify domain-blind API/UI task builds L1 rules -> L2 prerequisite SkillNode -> VM plan."""
    system = build_cognitive_system(
        CognitiveSystemConfig(world_id="api_workflow", memory_dir=None, enable_grounding=False)
    )
    engine: AutonomousEpistemicEngine = system.engine
    planner = engine.planner

    s0 = {"authenticated": False, "built": False, "deployed": False}
    s1 = {"authenticated": True, "built": False, "deployed": False}
    s2 = {"authenticated": True, "built": True, "deployed": False}
    s3 = {"authenticated": True, "built": True, "deployed": True}
    goal = GoalSpec(goal_id="ship_release", target_facts={"deployed": True})
    actions = ("login", "build", "deploy")

    # Step 1: deploy fails/no-ops before login+build
    planner.record_transition(
        prev_facts=s0,
        action_id="deploy",
        params=None,
        curr_facts=dict(s0),
        goals=(goal,),
        workspace=system.tiered_workspace,
    )
    # Step 2: login mutates state -> authenticated=True
    planner.record_transition(
        prev_facts=s0,
        action_id="login",
        params=None,
        curr_facts=s1,
        goals=(goal,),
        workspace=system.tiered_workspace,
    )
    # Step 3: build mutates state -> built=True
    planner.record_transition(
        prev_facts=s1,
        action_id="build",
        params=None,
        curr_facts=s2,
        goals=(goal,),
        workspace=system.tiered_workspace,
    )
    # Step 4: deploy now succeeds -> deployed=True!
    planner.record_transition(
        prev_facts=s2,
        action_id="deploy",
        params=None,
        curr_facts=s3,
        goals=(goal,),
        is_success=True,
        workspace=system.tiered_workspace,
    )

    assert len(planner.rules) >= 3
    assert any(
        sid.startswith(("skill_chain_", "skill_win_macro_")) for sid in planner.consolidated_skills
    )
    assert len(system.tiered_workspace.brain.graph.nodes_by_type(HCIRNodeType.SKILL)) >= 1

    # Fresh attempt from s0 plans multi-step execution purely over symbolic state & skills
    planner.reset_episode(retain_knowledge=True)
    obs0 = SymbolicObservation(
        facts=dict(s0),
        available_actions=tuple(ActionSchema(action_id=a) for a in actions),
        goals=(goal,),
    )
    plan_exec = planner.plan(
        obs0, workspace=system.workspace, services=system.services, execute_in_vm=True
    )
    assert plan_exec is not None
    assert plan_exec.steps
    assert plan_exec.instruction_stream is not None
    assert plan_exec.steps[0].action_id == "login"


def test_cross_attempt_failed_prefix_pruning_and_frontier_discovery() -> None:
    """Retries prune fatal/dead-end multi-step paths and explore alternative branches."""
    planner = UniversalSymbolicPlanner()
    s0 = {"screen": "home", "mode": "init"}
    s1 = {"screen": "settings", "mode": "open"}
    s_err = {"screen": "crash", "mode": "fatal"}

    # Attempt 1: home -(open_settings)-> settings -(reset_all)-> crash (fatal)
    planner.record_transition(prev_facts=s0, action_id="open_settings", params=None, curr_facts=s1)
    planner.record_transition(
        prev_facts=s1, action_id="reset_all", params=None, curr_facts=s_err, is_failure=True
    )

    sig1 = canonical_state_signature(s1)
    assert planner.is_dead_end(sig1, "reset_all", None)
    assert planner.failed_prefixes

    # Attempt 2: at settings, reset_all is pruned so planner picks untried save_profile
    planner.reset_episode(retain_knowledge=True)
    obs1 = SymbolicObservation(facts=s1, available_actions=("reset_all", "save_profile"))
    exec1 = planner.plan(obs1, execute_in_vm=False)
    assert exec1 is not None
    assert exec1.steps[0].action_id == "save_profile"

    # Also induce a generic symbolic skill directly via SkillInductionEngine
    skill = SkillInductionEngine().induce_from_symbolic_steps(
        [("open_settings", None), ("save_profile", {"profile": "prod"})],
        goal_id="configure_ui",
        skill_name="ui_config_flow",
    )
    assert skill.bytecode_stream is not None
    assert len(skill.properties["sequence"]) == 2


def test_autonomous_engine_handles_symbolic_and_boundary_lifecycle() -> None:
    """Engine connects seamlessly to non-grid observations and retains learned skills on retry."""
    system = build_cognitive_system(
        CognitiveSystemConfig(world_id="ui_agent", memory_dir=None, enable_grounding=False)
    )
    engine = system.engine

    state: dict[str, Any] = {"step": "start", "authenticated": False, "done": False}
    goal = GoalSpec(goal_id="finish", target_facts={"done": True})

    obs0 = SymbolicObservation(
        facts=dict(state),
        available_actions=("auth", "submit"),
        candidate_bindings=(("auth", {"method": "oauth"}), ("submit", {"target": "form"})),
        goals=(goal,),
    )
    act0, meta0 = engine.step(obs0)
    assert act0 in ("auth", "submit")
    assert "instruction_stream" in meta0

    # Simulate boundary reset retaining knowledge
    engine.on_boundary(EpisodeBoundary(kind=EpisodeBoundaryKind.DEATH, retain_dynamics=True))
    assert engine.prev_facts is None


def test_dynamic_replanning_and_surprise_on_contradiction() -> None:
    """Unexpected state outcomes increment rule contradictions, record surprise, and flush plans."""
    engine = AutonomousEpistemicEngine(world_id="surprise_test", enable_logging=False)
    planner = engine.planner

    s0 = {"token": False, "ready": False, "committed": False}
    s1 = {"token": True, "ready": True, "committed": False}
    s2 = {"token": True, "ready": True, "committed": True}
    goal = GoalSpec(goal_id="commit_ok", target_facts={"committed": True})

    planner.record_transition(
        prev_facts=s0, action_id="prep", params=None, curr_facts=s1, goals=(goal,)
    )
    planner.record_transition(
        prev_facts=s1,
        action_id="commit",
        params=None,
        curr_facts=s2,
        goals=(goal,),
        is_success=True,
    )
    planner.reset_episode(retain_knowledge=True)
    planner.consolidated_skills.clear()  # Exercise rule-based multi-step queue directly

    obs0 = SymbolicObservation(
        facts=dict(s0), available_actions=("prep", "commit", "recover"), goals=(goal,)
    )
    act0, _ = engine.step(obs0)
    assert act0 == "prep"
    assert len(planner.active_plan_queue) == 1

    # Unexpected divergence: token stayed False even though prep predicted token=True
    diverged = SymbolicObservation(
        facts={"token": False, "ready": False, "committed": False},
        available_actions=("prep", "commit", "recover"),
        goals=(goal,),
    )
    engine.step(diverged)
    assert engine.last_surprise is not None and engine.last_surprise.is_surprising
    assert planner.replan_count >= 1
    assert any(r.contradictions >= 1 for r in planner.rules.values() if r.action_id == "prep")


def test_subgoal_stack_backchaining_and_pop() -> None:
    """Unmet rule preconditions are pushed onto subgoal_stack and popped once satisfied."""
    planner = UniversalSymbolicPlanner()
    goal = GoalSpec(goal_id="ship", target_facts={"shipped": True})

    # Teach deploy rule requiring verified=True, and separate verify rule requiring auth=True
    planner.record_transition(
        prev_facts={"verified": True, "shipped": False},
        action_id="ship_pkg",
        params=None,
        curr_facts={"verified": True, "shipped": True},
        goals=(goal,),
    )
    obs = SymbolicObservation(
        facts={"verified": False, "shipped": False},
        available_actions=("ship_pkg", "verify_pkg"),
        goals=(goal,),
    )
    # Forward search cannot fire ship_pkg yet; subgoal_stack backchains unmet prerequisite verified=True
    planner.plan(obs, execute_in_vm=False)
    assert len(planner.subgoal_stack) == 1
    assert planner.subgoal_stack[-1].target_facts == {"verified": True}

    # Once verified=True becomes true, subgoal automatically pops
    planner.record_transition(
        prev_facts={"verified": False, "shipped": False},
        action_id="verify_pkg",
        params=None,
        curr_facts={"verified": True, "shipped": False},
        goals=(goal,),
    )
    assert len(planner.subgoal_stack) == 0


def test_conflict_escalation_and_information_gain_ranking() -> None:
    """Conflict level rises on repeated stagnation/failures and EES IG prioritizes ambiguous actions."""
    planner = UniversalSymbolicPlanner()
    s0 = {"mode": "idle"}
    s_trap = {"mode": "trap"}
    for _ in range(3):
        planner.record_transition(
            prev_facts=s0, action_id="greedy_bad", params=None, curr_facts=s_trap, is_failure=True
        )
    assert planner.conflict_level >= 0.5

    # Two competing rules for probe_x vs 0 uncertainty on probe_y -> probe_x has higher IG score
    from hbllm.hcir.planning.universal import SymbolicTransitionRule

    planner.rules["h1"] = SymbolicTransitionRule(
        rule_id="h1",
        action_id="probe_x",
        preconditions={"mode": "idle"},
        effects={"result": "alpha"},
        occurrences=3,
    )
    planner.rules["h2"] = SymbolicTransitionRule(
        rule_id="h2",
        action_id="probe_x",
        preconditions={"mode": "idle"},
        effects={"result": "beta"},
        occurrences=3,
    )
    obs = SymbolicObservation(facts={"mode": "idle"}, available_actions=("probe_y", "probe_x"))
    score_x = planner._score_candidate_exploration(obs, "probe_x", None)
    score_y = planner._score_candidate_exploration(obs, "probe_y", None)
    assert score_x > score_y


def test_generalize_rules_and_library_learner_consolidation() -> None:
    """Rules across distinct constants generalize via ?var and LibraryLearner consolidates wake traces."""
    system = build_cognitive_system(
        CognitiveSystemConfig(world_id="cross_context", memory_dir=None, enable_grounding=False)
    )
    engine = system.engine
    goal = GoalSpec(goal_id="done", target_facts={"deployed": True})

    # Context A (env=staging) and Context B (env=prod)
    for env_name in ("staging", "prod"):
        engine.step(
            SymbolicObservation(
                facts={"env": env_name, "deployed": False},
                available_actions=("deploy_svc",),
                goals=(goal,),
            )
        )
        engine.assimilate_feedback(
            SymbolicObservation(
                facts={"env": env_name, "deployed": True},
                available_actions=("deploy_svc",),
                goals=(goal,),
            ),
            is_success=True,
        )
        engine.on_boundary(
            EpisodeBoundary(kind=EpisodeBoundaryKind.LEVEL_COMPLETE, retain_dynamics=True)
        )

    # Generalized ?env_0 rule now matches unseen env="qa"
    assert any(rid.startswith("gen_") for rid in engine.planner.rules)
    unseen_obs = SymbolicObservation(
        facts={"env": "qa", "deployed": False},
        available_actions=("deploy_svc",),
        goals=(goal,),
    )
    plan_exec = engine.planner.plan(unseen_obs, execute_in_vm=False)
    assert plan_exec is not None
    assert plan_exec.steps[0].action_id == "deploy_svc"


def test_lifelong_failure_and_transition_memory_survives_restart(tmp_path: Path) -> None:
    """Failed prefixes, ExperienceRecords, and transition edges persist & rehydrate via SQLite."""
    mem_dir = tmp_path / "lifelong_mem"
    cfg = CognitiveSystemConfig(world_id="restart_mem", memory_dir=mem_dir, enable_grounding=False)
    sys1 = build_cognitive_system(cfg)
    s0 = {"stage": "init", "safe": True}
    s_err = {"stage": "crashed", "safe": False}
    s1 = {"stage": "ok", "safe": True}

    sys1.engine.planner.record_transition(
        prev_facts=s0,
        action_id="unsafe_op",
        params=None,
        curr_facts=s_err,
        is_failure=True,
        workspace=sys1.tiered_workspace,
    )
    sys1.engine.planner.record_transition(
        prev_facts=s0,
        action_id="safe_op",
        params=None,
        curr_facts=s1,
        workspace=sys1.tiered_workspace,
    )
    sys1.engine.persist_to_workspace()
    sys1.tiered_workspace.promote_batch(
        [n.id for n in sys1.tiered_workspace.brain.graph.all_nodes()],
        sys1.tiered_workspace.brain.tier,
        sys1.tiered_workspace.persistent.tier,
    )

    # Boot completely fresh instance from SQLite persistent store
    sys2 = build_cognitive_system(cfg)
    p2 = sys2.engine.planner
    sig0 = canonical_state_signature(s0)
    assert p2.is_dead_end(sig0, "unsafe_op", None)
    assert len(p2.failed_prefixes) >= 1
    assert sig0 in p2.transition_graph

    plan_exec = p2.plan(
        SymbolicObservation(facts=s0, available_actions=("unsafe_op", "explore_op")),
        execute_in_vm=False,
    )
    assert plan_exec is not None
    assert plan_exec.steps[0].action_id == "explore_op"


def test_seeded_belief_and_constraint_memory_guides_initial_plan(tmp_path: Path) -> None:
    """Structured BeliefNode memories & ConstraintNodes directly shape first-step planning."""
    seed_file = tmp_path / "memory_seed.hcir.yaml"
    seed_file.write_text(
        """
version: "2.0.0"
actions:
  - id: act_alpha
    action_id: alpha
    intent: try_alpha
  - id: act_beta
    action_id: beta
    intent: try_beta
  - id: act_gamma
    action_id: gamma
    intent: try_gamma
memories:
  - id: mem_avoid_alpha
    claim: Avoid alpha when mode is strict
    belief_type: warning
    confidence: 0.95
    properties:
      action_id: alpha
      preconditions:
        mode: strict
      bias: -0.9
  - id: mem_prefer_gamma
    claim: Prefer gamma when mode is strict
    belief_type: strategic
    confidence: 0.95
    properties:
      action_id: gamma
      preconditions:
        mode: strict
      bias: 0.8
""",
        encoding="utf-8",
    )

    system = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="memory_guided",
            memory_dir=None,
            enable_grounding=False,
            plugin_seed_paths=(seed_file,),
        )
    )
    obs = SymbolicObservation(
        facts={"mode": "strict"},
        available_actions=("alpha", "beta", "gamma"),
    )
    plan_exec = system.engine.planner.plan(obs, execute_in_vm=False)
    assert plan_exec is not None
    assert plan_exec.steps[0].action_id == "gamma"
