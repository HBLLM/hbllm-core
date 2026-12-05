"""Unit tests for HierarchicalGoalDecomposer in core HCIR."""

from __future__ import annotations

from hbllm.hcir.graph import GoalNode, HCIREdgeType
from hbllm.hcir.subgoal_decomposer import HierarchicalGoalDecomposer
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.workspace import HCIRWorkspaceState


def test_decomposer_unobstructed_returns_primary_goal() -> None:
    """Verify decomposer returns primary goal when unobstructed."""
    ws = HCIRWorkspaceState()
    decomposer = HierarchicalGoalDecomposer()

    primary_goal = GoalNode(
        id="g_exit",
        description="Reach the exit zone",
        properties={"target_position": (1, 4)},
    )
    ws.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary_goal)])

    active_goal = decomposer.decompose_goal(
        workspace=ws,
        primary_goal=primary_goal,
        avatar_pos=(4, 4),
        blocked_nodes=set(),
        grid_shape=(8, 8),
        candidate_subgoals=[{"id": "switch_1", "position": (4, 2)}],
    )

    assert active_goal.id == "g_exit"


def test_decomposer_obstructed_synthesizes_reachable_subgoal() -> None:
    """Verify decomposer generates a prerequisite subgoal when primary goal is blocked."""
    ws = HCIRWorkspaceState()
    decomposer = HierarchicalGoalDecomposer()

    primary_goal = GoalNode(
        id="g_exit",
        description="Reach the exit zone",
        properties={"target_position": (1, 4)},
    )
    ws.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary_goal)])

    # Wall completely blocking access to row 1
    blocked_nodes = {(2, c) for c in range(8)}

    active_goal = decomposer.decompose_goal(
        workspace=ws,
        primary_goal=primary_goal,
        avatar_pos=(4, 4),
        blocked_nodes=blocked_nodes,
        grid_shape=(8, 8),
        candidate_subgoals=[
            {"id": "switch_yellow", "position": (4, 2), "description": "Step on yellow switch"}
        ],
    )

    assert active_goal.id != "g_exit"
    assert active_goal.id.startswith("subgoal_")
    assert active_goal.properties["target_position"] == (4, 2)

    # Verify DEPENDS_ON edge in workspace graph
    edges = ws.graph.edges_from(primary_goal.id)
    depends_edges = [e for e in edges if e.edge_type == HCIREdgeType.DEPENDS_ON]
    assert len(depends_edges) == 1
    assert active_goal.id in depends_edges[0].targets


def test_decomposer_resolving_subgoal_advances_to_primary_goal() -> None:
    """Verify that resolving the prerequisite allows progression to the primary goal."""
    ws = HCIRWorkspaceState()
    decomposer = HierarchicalGoalDecomposer()

    primary_goal = GoalNode(
        id="g_exit",
        description="Reach the exit zone",
        properties={"target_position": (1, 4)},
    )
    ws.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary_goal)])

    # 1. Obstructed -> returns subgoal
    blocked_nodes = {(2, c) for c in range(8)}
    subgoal = decomposer.decompose_goal(
        workspace=ws,
        primary_goal=primary_goal,
        avatar_pos=(4, 4),
        blocked_nodes=blocked_nodes,
        grid_shape=(8, 8),
        candidate_subgoals=[{"id": "key_blue", "position": (4, 2)}],
    )
    assert subgoal.id.startswith("subgoal_")

    # 2. Resolve the subgoal and open the door (clear barrier)
    decomposer.resolve_subgoal(ws, subgoal.id)
    cleared_blocked: set[tuple[int, int]] = set()  # Door opens!

    # 3. Next decomposition step returns the primary goal!
    next_goal = decomposer.decompose_goal(
        workspace=ws,
        primary_goal=primary_goal,
        avatar_pos=(4, 2),
        blocked_nodes=cleared_blocked,
        grid_shape=(8, 8),
    )
    assert next_goal.id == "g_exit"


def test_decomposer_with_skills() -> None:
    """Verify that decompose_with_skills synthesizes dependent subgoals from learned skills."""
    from hbllm.hcir.subgoal_decomposer import HCIRSkill

    ws = HCIRWorkspaceState()
    primary_goal = GoalNode(
        id="g_main",
        description="Solve overarching puzzle",
        priority=1.0,
    )
    ws.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary_goal)])

    skills = [
        HCIRSkill(
            skill_id="pickup_key",
            action_sequence=[1, 5],
            expected_effect={"has_key": True},
            confidence=0.9,
        ),
        HCIRSkill(
            skill_id="unlock_gate",
            preconditions={"has_key": True},
            action_sequence=[4, 4, 5],
            expected_effect={"gate_open": True},
            confidence=0.85,
        ),
    ]

    current_state = {"has_key": False, "gate_open": False}
    subgoals = HierarchicalGoalDecomposer.decompose_with_skills(
        workspace=ws,
        primary_goal=primary_goal,
        skills=skills,
        current_state=current_state,
    )

    assert len(subgoals) == 2
    assert subgoals[0].id == "subgoal_skill_pickup_key"
    assert subgoals[1].id == "subgoal_skill_unlock_gate"
    assert subgoals[0].properties["action_sequence"] == [1, 5]
    edges = ws.graph.edges_from(subgoals[1].id)
    dep_edges = [e for e in edges if e.edge_type == HCIREdgeType.DEPENDS_ON]
    assert len(dep_edges) == 1
    assert subgoals[0].id in dep_edges[0].targets


def test_decompose_obstructed_goal_synthesizes_barrier_clearance() -> None:
    """Verify that HierarchicalGoalDecomposer synthesizes an obstacle clearance subgoal when path is blocked."""
    decomposer = HierarchicalGoalDecomposer()
    ws = HCIRWorkspaceState()

    primary_goal = GoalNode(
        id="goal_reach_chest",
        description="Reach the treasure chest",
        priority=1.0,
        resolved=False,
        properties={"target_position": (0, 4)},
    )
    ws.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary_goal)])

    # Path from (0, 0) to (0, 4) is blocked by a wall of barriers dividing column 2
    blocked_nodes = {(r, 2) for r in range(5)}
    grid_shape = (5, 5)

    subgoal = decomposer.decompose_goal(
        workspace=ws,
        primary_goal=primary_goal,
        avatar_pos=(0, 0),
        blocked_nodes=blocked_nodes,
        grid_shape=grid_shape,
        step_size=1,
    )

    assert subgoal.id == "clear_barrier_0_2"
    assert subgoal.properties["interaction_target"] == (0, 2)
    assert subgoal.properties["target_position"] == (0, 1)  # Stance cell adjacent to barrier
    # Verify primary goal now depends on the clearance subgoal
    edges = ws.graph.edges_from(primary_goal.id)
    dep_edges = [e for e in edges if e.edge_type == HCIREdgeType.DEPENDS_ON]
    assert len(dep_edges) == 1
    assert "clear_barrier_0_2" in dep_edges[0].targets


def test_induce_macro_actions_and_waypoints() -> None:
    """Verify macro action induction compresses straight corridors and extracts corners."""
    # Path: straight right 4 steps, down 3 steps
    path = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4)]
    runs = HierarchicalGoalDecomposer.induce_macro_actions(path)
    assert len(runs) == 2
    assert runs[0] == ((0, 1), 4)  # 4 steps right
    assert runs[1] == ((1, 0), 3)  # 3 steps down

    waypoints = HierarchicalGoalDecomposer.extract_corridor_waypoints(path)
    assert waypoints == [(0, 0), (0, 4), (3, 4)]  # Start, Corner, End


def test_decompose_obstacle_clearance_avoids_hardcoded_action_and_uses_learned_kb() -> None:
    """Verify obstacle clearance has no hardcoded action 6, uses fuzzy cut-set weights, and resolves KB action."""
    from hbllm.hcir.graph import LearnedRuleNode
    from hbllm.hcir.world.causal.transition_kb import TransitionKnowledgeBase, TransitionOutcome

    decomposer = HierarchicalGoalDecomposer()
    ws = HCIRWorkspaceState()
    primary_goal = GoalNode(
        id="goal_reach",
        description="Reach goal",
        priority=1.0,
        properties={"target_position": (0, 4)},
    )
    ws.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary_goal)])
    blocked = {(r, 2) for r in range(5)}

    # 1. Without any learned rule or KB action, no hardcoded action integer should be injected,
    #    and fuzzy passability should prefer (3, 2) over closer (0, 2).
    subgoal = decomposer.decompose_goal(
        workspace=ws,
        primary_goal=primary_goal,
        avatar_pos=(0, 0),
        blocked_nodes=blocked,
        grid_shape=(5, 5),
        passability_degrees={(3, 2): 0.9},
    )
    assert subgoal.id == "clear_barrier_3_2"
    assert subgoal.properties["interaction_target"] == (3, 2)
    assert subgoal.properties["target_position"] == (3, 1)
    assert "action" not in subgoal.properties

    # 2. With TransitionKB state-mutating action evidence, that learned action is resolved
    kb = TransitionKnowledgeBase()
    kb.record_action_outcome((3, 1), 9, TransitionOutcome.MUTATED_STATE, evidence="learned_open")
    decomposer2 = HierarchicalGoalDecomposer()
    ws2 = HCIRWorkspaceState()
    ws2.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary_goal)])
    subgoal2 = decomposer2.decompose_goal(
        workspace=ws2,
        primary_goal=primary_goal,
        avatar_pos=(0, 0),
        blocked_nodes=blocked,
        grid_shape=(5, 5),
        transition_kb=kb,
    )
    assert subgoal2.properties.get("action") == 9

    # 3. With a workspace LearnedRuleNode encoding interaction action, resolve it too
    decomposer3 = HierarchicalGoalDecomposer()
    ws3 = HCIRWorkspaceState()
    ws3.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary_goal)])
    rule_node = LearnedRuleNode(
        id="rule_interact_11",
        condition="adjacent_to_gate",
        prediction="gate_opens",
        properties={"action_id": 11},
    )
    ws3.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=rule_node)])
    subgoal3 = decomposer3.decompose_goal(
        workspace=ws3,
        primary_goal=primary_goal,
        avatar_pos=(0, 0),
        blocked_nodes=blocked,
        grid_shape=(5, 5),
    )
    assert subgoal3.properties.get("action") == 11


def test_hcir_skill_homoiconic_bytecode_and_decompose_with_skill_node() -> None:
    """Verify HCIRSkill compiles ISA v2 bytecode, round-trips via SkillNode, and binds in decompose_with_skills."""
    from hbllm.hcir.graph import SkillNode
    from hbllm.hcir.subgoal_decomposer import HCIRSkill

    skill = HCIRSkill(
        skill_id="open_gate_skill",
        preconditions={"has_key": True},
        action_sequence=[4, 7],
        action_data_sequence=[None, {"target": "gate"}],
        expected_effect={"gate_open": True},
        confidence=0.92,
    )
    opcodes = [ins["opcode"] for ins in skill.bytecode_stream["instructions"]]
    assert opcodes == ["UNIFY", "EXECUTE", "EXECUTE", "ASSERT", "RETURN"]

    node = skill.to_skill_node(tenant_id="t_test")
    assert isinstance(node, SkillNode)
    assert node.scope.tenant_id == "t_test"
    assert node.bytecode_stream == skill.bytecode_stream
    restored = HCIRSkill.from_skill_node(node)
    assert restored.skill_id == "open_gate_skill"
    assert restored.action_sequence == [4, 7]
    assert restored.expected_effect == {"gate_open": True}

    ws = HCIRWorkspaceState()
    primary = GoalNode(id="g_main", description="Finish", priority=1.0)
    ws.commit_operations([TransactionOperation(op=TransactionOp.UPSERT_NODE, node=primary)])
    ws_node = skill.to_skill_node()
    subgoals = HierarchicalGoalDecomposer.decompose_with_skills(
        workspace=ws,
        primary_goal=primary,
        skills=[ws_node],
        current_state={"gate_open": False},
    )
    assert len(subgoals) == 1
    assert subgoals[0].properties["skill_node_id"] == "open_gate_skill"
    assert isinstance(ws.graph.get_node("open_gate_skill"), SkillNode)
    derived = [
        e for e in ws.graph.edges_from(subgoals[0].id) if e.edge_type == HCIREdgeType.DERIVED_FROM
    ]
    assert len(derived) == 1
    assert "open_gate_skill" in derived[0].targets
