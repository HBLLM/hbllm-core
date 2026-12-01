"""Benchmark runner for Mode B (experience-first, rule-blind) chess vs TacticalChessAI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

from plugins.chess_adapter.engine import START_FEN
from plugins.chess_adapter.environment import ModeBChessAgent, ModeBChessEnv


@dataclass(frozen=True)
class TacticalCase:
    """Single tactical or conversion evaluation scenario."""

    name: str
    fen: str
    max_moves: int
    material_win_ok: bool = False


TACTICAL_SUITE: tuple[TacticalCase, ...] = (
    TacticalCase("mate_in_1_queen", "6k1/5ppp/8/8/8/5Q2/5PPP/6K1 w - - 0 1", 4),
    TacticalCase("mate_in_2_ladder", "6k1/8/8/8/8/8/1RR5/6K1 w - - 0 1", 8),
    TacticalCase("back_rank_mate", "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 6),
    TacticalCase("win_hanging_queen", "4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1", 45),
    TacticalCase("pin_win_queen", "4k3/4q3/8/2B5/8/8/4R3/4K3 w - - 0 1", 45),
    TacticalCase("royal_fork_win_rook", "4k3/8/r7/1N6/8/8/8/4K3 w - - 0 1", 6, True),
    TacticalCase("royal_fork_queen_win", "4k3/8/q7/1N6/8/8/4P3/4K3 w - - 0 1", 45),
    TacticalCase("pawn_promotion_win", "8/3P4/8/8/8/8/6k1/4K3 w - - 0 1", 35),
    TacticalCase("up_queen_conversion", "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1", 35),
    TacticalCase("up_rook_and_queen", "4k3/8/8/8/8/8/3Q1R2/4K3 w - - 0 1", 25),
    TacticalCase(
        "up_knight_middlegame",
        "r1bqkb1r/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 0 1",
        80,
    ),
)


def _material_advantage(board_cells: list[int]) -> int:
    pos = sum(abs(p) for p in board_cells if p > 0)
    neg = sum(abs(p) for p in board_cells if p < 0)
    return pos - neg


def run_benchmark(
    *,
    sparring_episodes: int = 3,
    opponent_depth: int = 2,
    search_depth: int = 4,
    opponent_time_ms: float = 80.0,
    search_budget_ms: float = 110.0,
    seed: int = 0,
    memory_dir: str | None = None,
    include_depth3_game: bool = False,
    include_depth4_game: bool = False,
) -> dict[str, Any]:
    """Run Mode B rule discovery sparring followed by tactical & endgame evaluation."""
    env = ModeBChessEnv(
        opponent_depth=opponent_depth,
        opponent_time_ms=opponent_time_ms,
        search_depth=search_depth,
        search_budget_ms=search_budget_ms,
    )
    agent = ModeBChessAgent(seed=seed, memory_dir=memory_dir)

    sparring_results: list[dict[str, Any]] = []
    for ep in range(sparring_episodes):
        res = agent.play_episode(
            env,
            fen=START_FEN,
            max_moves=65,
            max_rejections_per_move=120,
            retain_knowledge=True,
        )
        res["episode"] = ep
        sparring_results.append(res)

    model = agent.engine.planner._turn_kinematics
    critical = sorted(k for k in model.critical_scores if model.is_critical_class(k))
    learned_values = {
        cid: round(model.estimated_class_value(cid), 2) for cid in sorted(model.classes)
    }

    suite_results: list[dict[str, Any]] = []
    wins = 0
    for case in TACTICAL_SUITE:
        res = agent.play_episode(
            env,
            fen=case.fen,
            max_moves=case.max_moves,
            max_rejections_per_move=32,
            retain_knowledge=True,
        )
        passed = res["status"] == "white_win"
        if case.material_win_ok:
            passed = passed or (_material_advantage(env.board.board) > 1)
        if passed:
            wins += 1
        suite_results.append({"name": case.name, "passed": passed, **res})

    d3_result: dict[str, Any] | None = None
    if include_depth3_game:
        d3_env = ModeBChessEnv(
            opponent_depth=3,
            opponent_time_ms=140.0,
            search_depth=max(4, search_depth),
            search_budget_ms=max(160.0, search_budget_ms),
        )
        d3_result = agent.play_episode(
            d3_env,
            fen=START_FEN,
            max_moves=70,
            max_rejections_per_move=32,
            retain_knowledge=True,
        )

    d4_result: dict[str, Any] | None = None
    if include_depth4_game:
        d4_env = ModeBChessEnv(
            opponent_depth=4,
            opponent_time_ms=250.0,
            search_depth=max(4, search_depth),
            search_budget_ms=max(200.0, search_budget_ms),
        )
        d4_result = agent.play_episode(
            d4_env,
            fen=START_FEN,
            max_moves=70,
            max_rejections_per_move=32,
            retain_knowledge=True,
        )

    return {
        "sparring": sparring_results,
        "critical_classes": critical,
        "learned_values": learned_values,
        "suite_passed": wins,
        "suite_total": len(TACTICAL_SUITE),
        "suite": suite_results,
        "depth3_game": d3_result,
        "depth4_game": d4_result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mode B Chess vs TacticalChessAI Benchmark")
    parser.add_argument("--sparring", type=int, default=3)
    parser.add_argument("--opp-depth", type=int, default=2)
    parser.add_argument("--search-depth", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--memory-dir", type=str, default=None)
    parser.add_argument("--with-depth3", action="store_true")
    parser.add_argument("--with-depth4", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(
        sparring_episodes=args.sparring,
        opponent_depth=args.opp_depth,
        search_depth=args.search_depth,
        seed=args.seed,
        memory_dir=args.memory_dir,
        include_depth3_game=args.with_depth3,
        include_depth4_game=args.with_depth4,
    )
    print("Sparring:")
    for item in report["sparring"]:
        print(
            f"  ep={item['episode']} status={item['status']} "
            f"acc={item['accepted_moves']} rej={item['rejected_moves']}"
        )
    print(f"Critical classes: {report['critical_classes']}")
    print(f"Learned class values: {report['learned_values']}")
    print(f"Tactical suite: {report['suite_passed']}/{report['suite_total']}")
    for row in report["suite"]:
        print(
            f"  {row['name']}: status={row['status']} acc={row['accepted_moves']} "
            f"rej={row['rejected_moves']} passed={row['passed']}"
        )
    if report["depth3_game"] is not None:
        print(f"Depth-3 game: {report['depth3_game']}")
    if report["depth4_game"] is not None:
        print(f"Depth-4 game: {report['depth4_game']}")
    return 0 if report["suite_passed"] >= report["suite_total"] - 1 else 1


if __name__ == "__main__":
    raise SystemExit(main())
