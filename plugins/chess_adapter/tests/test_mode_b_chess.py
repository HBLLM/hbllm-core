"""Integration tests for Mode B chess (zero chess priors in HBLLM Core)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from plugins.chess_adapter.benchmark import run_benchmark
from plugins.chess_adapter.engine import START_FEN, ChessBoard
from plugins.chess_adapter.environment import ModeBChessAgent, ModeBChessEnv
from plugins.chess_adapter.play import _parse_human_move, render_board


def test_mode_b_observation_is_strictly_opaque() -> None:
    """Mode B exposes only an 8x8 integer lattice and a generic 'move' action."""
    env = ModeBChessEnv(opponent_depth=1, opponent_time_ms=20.0)
    obs = env.reset()
    assert obs.available_actions == ("move",)
    assert isinstance(obs.metadata, dict)
    assert obs.metadata["turn_based_grid"] is True
    assert "legal_moves" not in obs.metadata
    grid = np.asarray(obs.metadata["turn_grid"], dtype=np.int16)
    assert grid.shape == (8, 8)
    assert set(np.unique(grid).tolist()).issubset({-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6})


def test_mode_b_illegal_move_rejected_without_state_change() -> None:
    """Submitting an illegal displacement returns rejected=True and keeps board intact."""
    env = ModeBChessEnv(opponent_depth=1, opponent_time_ms=20.0)
    obs0 = env.reset()
    res = env.step({"fr": 7, "fc": 0, "tr": 5, "tc": 0})  # Rook blocked by own pawn at a2
    assert res.accepted is False
    assert res.status == "ongoing"
    assert res.observation.metadata is not None
    assert res.observation.metadata["actuation_rejected"] is True
    assert np.array_equal(
        np.asarray(res.observation.metadata["turn_grid"], dtype=np.int16),
        np.asarray(obs0.metadata["turn_grid"], dtype=np.int16),  # type: ignore[index]
    )


@pytest.mark.slow
def test_mode_b_discovers_rules_values_and_beats_tactical_suite() -> None:
    """From zero chess rules, HBLLM discovers piece values/critical unit and passes tactical suite."""
    report = run_benchmark(
        sparring_episodes=3,
        opponent_depth=2,
        search_depth=3,
        opponent_time_ms=80.0,
        search_budget_ms=110.0,
        seed=0,
    )
    vals = report["learned_values"]
    assert set(vals.keys()) == {1, 2, 3, 4, 5, 6}
    assert 6 in report["critical_classes"]
    # Learned empirical material hierarchy matches reach/mobility: foot < minor < rook < queen < crit
    assert vals[1] < vals[2] <= vals[3] < vals[4] < vals[5] < vals[6]
    # Post-sparring rejection count drops sharply relative to episode 0 discovery
    sp = report["sparring"]
    assert sp[-1]["rejected_moves"] < sp[0]["rejected_moves"]
    assert report["suite_passed"] >= report["suite_total"] - 1


def test_play_cli_board_render_and_move_parse() -> None:
    """Visual CLI renders Unicode coordinates and resolves legal UCI moves."""
    board = ChessBoard.from_start()
    ascii_view = render_board(board)
    assert "a b c d e f g h" in ascii_view
    assert "8 | ♜ ♞ ♝ ♛ ♚ ♝ ♞ ♜ |" in ascii_view
    assert _parse_human_move("e2e4", board.legal_moves()) is not None
    assert _parse_human_move("e2e5", board.legal_moves()) is None


@pytest.mark.slow
def test_mode_b_persists_across_restarts_without_re_sparring(tmp_path: Path) -> None:
    """Persisted HCIR memory lets a freshly booted ModeBChessAgent win puzzles with 0 sparring."""
    env = ModeBChessEnv(
        opponent_depth=2,
        opponent_time_ms=80.0,
        search_depth=4,
        search_budget_ms=110.0,
    )
    trainer = ModeBChessAgent(seed=0, memory_dir=tmp_path)
    for _ in range(3):
        trainer.play_episode(
            env, fen=START_FEN, max_moves=60, max_rejections_per_move=120, retain_knowledge=True
        )
    saved = trainer.save_knowledge()
    assert saved >= 1

    # Fresh agent booted from disk with ZERO sparring episodes
    reopened = ModeBChessAgent(seed=1, memory_dir=tmp_path)
    reopened_vals = {
        c: reopened.engine.planner._turn_kinematics.estimated_class_value(c)
        for c in reopened.engine.planner._turn_kinematics.classes
    }
    assert set(reopened_vals.keys()) == {1, 2, 3, 4, 5, 6}
    assert reopened_vals[5] > reopened_vals[4] > reopened_vals[1]

    for fen, mx in (
        ("6k1/5ppp/8/8/8/5Q2/5PPP/6K1 w - - 0 1", 4),
        ("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 6),
        ("4k3/4q3/8/2B5/8/8/4R3/4K3 w - - 0 1", 40),
    ):
        res = reopened.play_episode(
            env, fen=fen, max_moves=mx, max_rejections_per_move=16, retain_knowledge=True
        )
        assert res["status"] == "white_win"
        assert res["rejected_moves"] == 0
