"""Mode B Experience-First Chess Environment & Cognitive Agent (Plugin Layer Only).

Strict Mode B Contract:
- Core receives ONLY opaque integer board tokens (+1..+6 vs -1..-6), step outcome
  feedback, and `available_actions=("move",)`.
- Core does NOT receive legal move lists, piece rules, piece values, or chess
  names. Rejected illegal moves return `actuation_rejected=True` with unchanged board.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hbllm.hcir.planning.universal import GoalSpec, SymbolicObservation
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.percept import TerminalSignal
from hbllm.runtime.bootstrap import CognitiveSystemConfig, build_cognitive_system
from plugins.chess_adapter.engine import QUEEN, START_FEN, ChessBoard, ChessMove, TacticalChessAI


@dataclass
class ChessStepResult:
    """Outcome from one attempted move in `ModeBChessEnv`."""

    observation: SymbolicObservation
    accepted: bool
    reward: float
    status: str  # "ongoing", "white_win", "black_win", "draw"
    agent_move: ChessMove | None = None
    opponent_move: ChessMove | None = None


class ModeBChessEnv:
    """Turn-based chess environment exposing zero rules to Core."""

    def __init__(
        self,
        *,
        opponent_depth: int = 2,
        opponent_time_ms: float = 80.0,
        search_depth: int = 3,
        search_budget_ms: float = 100.0,
    ) -> None:
        self.opponent = TacticalChessAI(max_depth=opponent_depth, time_limit_ms=opponent_time_ms)
        self.search_depth = int(search_depth)
        self.search_budget_ms = float(search_budget_ms)
        self.board: ChessBoard = ChessBoard.from_start()
        self.turns_played: int = 0
        self.accepted_moves: int = 0
        self.rejected_moves: int = 0

    def reset(self, fen: str = START_FEN) -> SymbolicObservation:
        self.board = ChessBoard.from_fen(fen)
        self.turns_played = 0
        self.accepted_moves = 0
        self.rejected_moves = 0
        return self._make_observation()

    def _make_observation(
        self,
        *,
        actuation_rejected: bool = False,
        mid_lattice: np.ndarray | None = None,
        status: str = "ongoing",
    ) -> SymbolicObservation:
        arr = self.board.to_array()
        # Opaque grid facts only (zero chess labels)
        facts: dict[str, Any] = {
            "turn": int(self.board.turn),
            "fullmove": int(self.board.fullmove),
            "pos_count": int(np.sum(arr > 0)),
            "neg_count": int(np.sum(arr < 0)),
            "grid_bytes": arr.tobytes().hex()[:24],
        }
        terminal: TerminalSignal | None = None
        if status == "white_win":
            terminal = TerminalSignal.SUCCESS
            facts["outcome"] = 1
        elif status == "black_win":
            terminal = TerminalSignal.FAILURE
            facts["outcome"] = -1
        elif status == "draw":
            terminal = TerminalSignal.TIMEOUT
            facts["outcome"] = 0

        meta: dict[str, Any] = {
            "turn_based_grid": True,
            "turn_grid": arr,
            "search_depth": self.search_depth,
            "search_budget_ms": self.search_budget_ms,
        }
        if actuation_rejected:
            meta["actuation_rejected"] = True
        if mid_lattice is not None:
            meta["mid_lattice"] = mid_lattice
        if terminal is not None:
            meta["terminal"] = terminal

        goals = (GoalSpec(goal_id="win_turn_game", target_facts={"outcome": 1}),)
        obs = SymbolicObservation(
            facts=facts,
            available_actions=("move",),
            goals=goals,
            context_id="chess_mode_b",
            metadata=meta,
        )
        if terminal is not None:
            obs.terminal = terminal  # type: ignore[attr-defined]
        return obs

    def step(self, action_params: Mapping[str, Any] | None) -> ChessStepResult:
        if not action_params or not all(k in action_params for k in ("fr", "fc", "tr", "tc")):
            self.rejected_moves += 1
            return ChessStepResult(
                observation=self._make_observation(actuation_rejected=True),
                accepted=False,
                reward=-0.05,
                status="ongoing",
            )
        fr = int(action_params["fr"])
        fc = int(action_params["fc"])
        tr = int(action_params["tr"])
        tc = int(action_params["tc"])
        promo_req = int(action_params.get("promo", 0))

        legal = self.board.legal_moves()
        matched: ChessMove | None = None
        for mv in legal:
            if mv.fr == fr and mv.fc == fc and mv.tr == tr and mv.tc == tc:
                if (
                    mv.promo == 0
                    or (promo_req and mv.promo == promo_req)
                    or (not promo_req and mv.promo == QUEEN)
                ):
                    matched = mv
                    break
        if matched is None:
            self.rejected_moves += 1
            return ChessStepResult(
                observation=self._make_observation(actuation_rejected=True),
                accepted=False,
                reward=-0.05,
                status="ongoing",
            )

        self.accepted_moves += 1
        self.turns_played += 1
        after_agent = self.board.apply_move(matched)
        mid_lattice = after_agent.to_array()
        status_mid = after_agent.game_status()
        if status_mid != "ongoing":
            self.board = after_agent
            rew = 1.0 if status_mid == "white_win" else 0.0
            return ChessStepResult(
                observation=self._make_observation(mid_lattice=mid_lattice, status=status_mid),
                accepted=True,
                reward=rew,
                status=status_mid,
                agent_move=matched,
            )

        opp_mv = self.opponent.choose_move(after_agent)
        if opp_mv is None:
            self.board = after_agent
            status_mid = after_agent.game_status()
            return ChessStepResult(
                observation=self._make_observation(mid_lattice=mid_lattice, status=status_mid),
                accepted=True,
                reward=1.0 if status_mid == "white_win" else 0.0,
                status=status_mid,
                agent_move=matched,
            )

        after_opp = after_agent.apply_move(opp_mv)
        self.board = after_opp
        status_end = after_opp.game_status()
        rew_end = -1.0 if status_end == "black_win" else 0.0
        return ChessStepResult(
            observation=self._make_observation(mid_lattice=mid_lattice, status=status_end),
            accepted=True,
            reward=rew_end,
            status=status_end,
            agent_move=matched,
            opponent_move=opp_mv,
        )


class ModeBChessAgent:
    """Drives HBLLM Core through `ModeBChessEnv` episodes retaining learned rules/values."""

    def __init__(
        self,
        *,
        seed: int = 0,
        memory_dir: str | Path | None = None,
        tenant_id: str = "default",
    ) -> None:
        self.memory_dir = memory_dir
        self.tenant_id = tenant_id
        self.system = build_cognitive_system(
            CognitiveSystemConfig(
                world_id="chess_mode_b",
                memory_dir=memory_dir,
                tenant_id=tenant_id,
                seed=seed,
                enable_grounding=False,
                enable_logging=False,
                load_core_priors=False,
                exploration_budget=250,
            )
        )
        self.engine = self.system.engine

    def save_knowledge(self) -> int:
        """Persist learned turn-based kinematics atomically into HCIR persistent tier."""
        count = int(self.engine.persist_to_workspace())
        tw = self.system.tiered_workspace
        if tw is None:
            return count
        node = tw.brain.get_node("mem_turn_kinematics")
        if node is None:
            return count
        node_data = node.model_copy(deep=True).model_dump()
        scope_d = node_data.get("scope")
        if not isinstance(scope_d, dict):
            scope_d = {}
            node_data["scope"] = scope_d
        scope_d["tenant_id"] = self.tenant_id
        res = tw.persistent.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=node.id,
                    node_data=node_data,
                )
            ],
            author="mode_b_chess_persister",
            grant=tw.system_grant,
            tenant_id=self.tenant_id,
        )
        return count + (1 if res.is_committed else 0)

    def play_episode(
        self,
        env: ModeBChessEnv,
        *,
        fen: str = START_FEN,
        max_moves: int = 80,
        max_rejections_per_move: int = 64,
        retain_knowledge: bool = True,
    ) -> dict[str, Any]:
        """Play one complete Mode B episode from `fen`."""
        self.engine.reset_episode(retain_knowledge=retain_knowledge)
        obs = env.reset(fen)
        total_reward = 0.0
        status = "ongoing"

        while env.accepted_moves < max_moves and status == "ongoing":
            turn_rejects = 0
            while turn_rejects < max_rejections_per_move and status == "ongoing":
                _, meta = self.engine.step(obs)
                params = meta.get("params")
                res = env.step(params)
                obs = res.observation
                total_reward += res.reward
                status = res.status
                if res.accepted:
                    break
                turn_rejects += 1
            if turn_rejects >= max_rejections_per_move:
                # Feed final observation so planner assimilates failure cleanly
                self.engine.assimilate_feedback(obs, is_failure=True)
                return {
                    "status": "aborted_illegal_loop",
                    "reward": total_reward,
                    "accepted_moves": env.accepted_moves,
                    "rejected_moves": env.rejected_moves,
                    "final_fen": env.board.to_fen(),
                }

        if status != "ongoing":
            self.engine.assimilate_feedback(
                obs,
                is_success=(status == "white_win"),
                is_failure=(status == "black_win"),
            )
        if retain_knowledge and self.memory_dir is not None and status != "aborted_illegal_loop":
            self.save_knowledge()

        return {
            "status": status,
            "reward": total_reward,
            "accepted_moves": env.accepted_moves,
            "rejected_moves": env.rejected_moves,
            "final_fen": env.board.to_fen(),
        }
