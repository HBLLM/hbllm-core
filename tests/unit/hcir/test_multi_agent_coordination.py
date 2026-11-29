"""Tests for peer & cooperative multi-agent coordination in HierarchicalPlannerCoordinator."""

from __future__ import annotations

import math
from typing import Any

from hbllm.hcir.graph import CognitiveGraph
from hbllm.hcir.planning.multi_agent import (
    MultiAgentBlackboard,
    MultiAgentCoordinator,
    PeerIntentState,
)
from hbllm.hcir.planning.universal import ActionSchema, GoalSpec, SymbolicObservation
from hbllm.hcir.world.autonomous_epistemic_engine import AutonomousEpistemicEngine
from hbllm.hcir.world.percept import ActuatorSchema
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system


def test_narrow_doorway_corridor_deconfliction_and_yielding() -> None:
    """Lower-priority peer yields out of a narrow doorway corridor so higher-priority passes, then crosses."""
    bb = MultiAgentBlackboard()
    e_alpha = AutonomousEpistemicEngine(enable_logging=False, seed=0)
    e_beta = AutonomousEpistemicEngine(enable_logging=False, seed=1)
    e_alpha.planner.set_multi_agent_blackboard(bb)
    e_beta.planner.set_multi_agent_blackboard(bb)

    bounds = {"vx": (-1.0, 1.0), "vy": (-1.0, 1.0)}
    act_move = ActionSchema(
        action_id="move", action_type="continuous", params_schema={"bounds": bounds}
    )
    act_sch = (ActuatorSchema(actuator_id="move", kind="continuous", bounds=bounds),)

    # Walls form a narrow central horizontal corridor near y in [6.8, 9.2], x in [6.0, 10.0],
    # while leaving open staging space on both sides (x < 6.0 and x > 10.0) and a side pocket around (7.5, 5.4)
    boxes = [
        (6.0, 9.3, 10.0, 15.8),
        (6.0, 0.2, 6.8, 6.7),
        (8.8, 0.2, 10.0, 6.7),
    ]
    ax, ay = 3.5, 8.0
    bx, by = 10.8, 8.0
    goal_a = (13.0, 8.0)
    goal_b = (3.5, 8.0)

    def _free(px: float, py: float) -> bool:
        if not (0.5 <= px <= 15.5 and 0.5 <= py <= 15.5):
            return False
        return not any(bx0 <= px <= bx1 and by0 <= py <= by1 for bx0, by0, bx1, by1 in boxes)

    min_sep = float("inf")
    beta_branches: set[str] = set()
    lp_a: dict[str, Any] | None = None
    lp_b: dict[str, Any] | None = None

    for step in range(95):
        obs_a = SymbolicObservation(
            facts={"agent_x": round(ax, 4), "agent_y": round(ay, 4), "speed": 0.5, "step": step},
            available_actions=(act_move,),
            actuators=act_sch,
            goals=(
                GoalSpec(goal_id="ga", target_facts={"agent_x": goal_a[0], "agent_y": goal_a[1]}),
            ),
            context_id="agent_alpha",
            metadata={
                "ego_unit_id": "agent_alpha",
                "agent_priority": 0,
                "step": step,
                "continuous_obstacles": {"boxes": boxes, "spheres": [], "clearance": 0.3},
                "perceptual_graph": {
                    "shape": (16, 16),
                    "ego": (7, 3),
                    "barriers": [],
                    "continuous": True,
                },
            },
        )
        e_alpha.last_action_params = lp_a
        act_a, meta_a = e_alpha.step(obs_a)
        prm_a = dict(meta_a.get("params") or {}) if meta_a.get("params") else None
        lp_a = prm_a

        obs_b = SymbolicObservation(
            facts={"agent_x": round(bx, 4), "agent_y": round(by, 4), "speed": 0.5, "step": step},
            available_actions=(act_move,),
            actuators=act_sch,
            goals=(
                GoalSpec(goal_id="gb", target_facts={"agent_x": goal_b[0], "agent_y": goal_b[1]}),
            ),
            context_id="agent_beta",
            metadata={
                "ego_unit_id": "agent_beta",
                "agent_priority": 1,
                "step": step,
                "continuous_obstacles": {"boxes": boxes, "spheres": [], "clearance": 0.3},
                "perceptual_graph": {
                    "shape": (16, 16),
                    "ego": (7, 10),
                    "barriers": [],
                    "continuous": True,
                },
            },
        )
        e_beta.last_action_params = lp_b
        act_b, meta_b = e_beta.step(obs_b)
        prm_b = dict(meta_b.get("params") or {}) if meta_b.get("params") else None
        lp_b = prm_b
        beta_branches.add(str(meta_b.get("branch")))

        if (
            act_a == "move"
            and prm_a is not None
            and math.hypot(goal_a[0] - ax, goal_a[1] - ay) > 1.0
        ):
            nax = ax + 0.8 * max(-1.0, min(1.0, float(prm_a.get("vx", 0.0))))
            nay = ay + 0.8 * max(-1.0, min(1.0, float(prm_a.get("vy", 0.0))))
            if _free(nax, nay):
                ax, ay = nax, nay

        if (
            act_b == "move"
            and prm_b is not None
            and math.hypot(goal_b[0] - bx, goal_b[1] - by) > 1.0
        ):
            nbx = bx + 0.8 * max(-1.0, min(1.0, float(prm_b.get("vx", 0.0))))
            nby = by + 0.8 * max(-1.0, min(1.0, float(prm_b.get("vy", 0.0))))
            if _free(nbx, nby):
                bx, by = nbx, nby

        min_sep = min(min_sep, math.hypot(ax - bx, ay - by))
        if (
            math.hypot(goal_a[0] - ax, goal_a[1] - ay) <= 1.3
            and math.hypot(goal_b[0] - bx, goal_b[1] - by) <= 1.3
        ):
            break

    assert min_sep >= 0.7
    assert math.hypot(goal_a[0] - ax, goal_a[1] - ay) <= 1.6
    assert math.hypot(goal_b[0] - bx, goal_b[1] - by) <= 1.6

    # Verify true single-lane bottleneck triggers explicit pocket/hold yield for lower-priority peer
    narrow_boxes = [
        (6.0, 8.7, 10.0, 15.8),
        (6.0, 0.2, 6.8, 7.3),
        (8.8, 0.2, 10.0, 7.3),
    ]
    from hbllm.hcir.planning.tamp_rrt import BilevelTAMPPlanner, ContinuousWorkspaceGeometry

    coord = MultiAgentCoordinator()
    tamp = BilevelTAMPPlanner()
    geom_n = ContinuousWorkspaceGeometry(
        bounds_xy=(0.0, 0.0, 16.0, 16.0), boxes=tuple(narrow_boxes), clearance=0.3
    )
    peer_alpha = PeerIntentState(
        agent_id="agent_alpha",
        pos=(6.5, 8.0),
        vel=(0.8, 0.0),
        priority=0,
        radius=0.75,
        waypoints=((6.5, 8.0), (8.5, 8.0), (11.5, 8.0)),
    )
    res_yield = coord.deconflict_corridor(
        ego_id="agent_beta",
        ego_priority=1,
        ego_pos=(8.0, 8.0),
        ego_goal_xy=(3.5, 8.0),
        ego_waypoints=((8.0, 8.0), (3.5, 8.0)),
        geom=geom_n,
        base_threats=(),
        peers=[peer_alpha],
        tamp_planner=tamp,
    )
    assert res_yield.yielding is True
    assert res_yield.goal_override is not None or res_yield.speed_limit == 0.0


def test_peer_role_split_and_cooperative_frontier_deconfliction() -> None:
    """Two cooperative engines split distinct exclusive operators and unvisited frontiers."""
    coord = MultiAgentCoordinator()
    ops = [
        {
            "op_id": "op_left",
            "action_id": "act_left",
            "anchor_xy": [2.0, 10.0],
            "preconditions": {"done_a": False},
            "effects": {"done_a": True},
        },
        {
            "op_id": "op_right",
            "action_id": "act_right",
            "anchor_xy": [12.0, 3.0],
            "preconditions": {"done_b": False},
            "effects": {"done_b": True},
        },
    ]
    facts = {"done_a": False, "done_b": False}
    peer_b = PeerIntentState(
        agent_id="u_b", pos=(11.5, 3.2), priority=1, assigned_frontier=(12.0, 3.0)
    )
    peer_a = PeerIntentState(
        agent_id="u_a", pos=(2.5, 9.8), priority=0, assigned_frontier=(2.0, 10.0)
    )

    f_a, cid_a, _ = coord.assign_roles_and_filter_ops(
        ego_id="u_a", ego_pos=(2.5, 9.8), ego_priority=0, raw_ops=ops, facts=facts, peers=[peer_b]
    )
    f_b, cid_b, _ = coord.assign_roles_and_filter_ops(
        ego_id="u_b", ego_pos=(11.5, 3.2), ego_priority=1, raw_ops=ops, facts=facts, peers=[peer_a]
    )
    assert cid_a == "op_left"
    assert cid_b == "op_right"
    assert [op["op_id"] for op in f_a] == ["op_left"]
    assert [op["op_id"] for op in f_b] == ["op_right"]

    # Peer frontier ordering sends lower-priority u_b away from u_a's claimed frontier (2.0, 10.0)
    ordered_b = coord.select_peer_deconflicted_frontier(
        ego_id="u_b",
        ego_pos=(3.0, 8.0),
        ego_priority=1,
        frontiers=[(2.0, 10.0), (11.0, 9.0)],
        peers=[peer_a],
    )
    assert ordered_b[0] == (11.0, 9.0)


def test_transactional_workspace_peer_intent_commit() -> None:
    """MultiAgentCoordinator publishes peer intents transactionally through CognitiveSystem."""
    sys = build_cognitive_system(
        CognitiveSystemConfig(
            world_id="multi_agent_test", seed=0, enable_logging=False, memory_dir=None
        )
    )
    graph = CognitiveGraph()
    # Commit via workspace.commit_operations if available on booted TieredWorkspace
    coord = MultiAgentCoordinator()
    bb = MultiAgentBlackboard()
    intent = PeerIntentState(
        agent_id="unit_1",
        step=3,
        pos=(4.0, 5.0),
        vel=(0.5, 0.0),
        priority=0,
        waypoints=((4.0, 5.0), (6.0, 5.0)),
        claimed_op_id="op_fetch",
    )
    coord.publish_intent(intent=intent, shared_blackboard=bb, workspace=sys.workspace)
    peers = bb.peers_for("unit_2", current_step=3)
    assert len(peers) == 1
    assert peers[0].claimed_op_id == "op_fetch"
    assert isinstance(graph, CognitiveGraph)
    nid = "peer_intent_unit_1"
    stored = sys.workspace.get_node(nid)
    assert stored is not None
    assert stored.properties.get("claimed_op_id") == "op_fetch"
