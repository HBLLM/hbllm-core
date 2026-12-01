"""Interactive and live-board CLI to watch or play against Mode B HBLLM Chess."""

from __future__ import annotations

import argparse
import time

from plugins.chess_adapter.engine import START_FEN, ChessBoard, ChessMove
from plugins.chess_adapter.environment import ModeBChessAgent, ModeBChessEnv

_UNICODE_PIECES: dict[int, str] = {
    0: "·",
    1: "♙",
    2: "♘",
    3: "♗",
    4: "♖",
    5: "♕",
    6: "♔",
    -1: "♟",
    -2: "♞",
    -3: "♝",
    -4: "♜",
    -5: "♛",
    -6: "♚",
}


def render_board(board: ChessBoard) -> str:
    """Render an 8x8 board with algebraic coordinates."""
    lines = ["  +-----------------+"]
    for r in range(8):
        rank_label = 8 - r
        row_cells = " ".join(_UNICODE_PIECES[board.board[r * 8 + c]] for c in range(8))
        lines.append(f"{rank_label} | {row_cells} |")
    lines.append("  +-----------------+")
    lines.append("    a b c d e f g h")
    return "\n".join(lines)


def _agent_pick_legal_move(
    agent: ModeBChessAgent,
    board: ChessBoard,
    *,
    search_depth: int = 3,
    search_budget_ms: float = 100.0,
    max_rejections: int = 64,
) -> tuple[ChessMove | None, int, int]:
    """Let HBLLM pick a move on `board` via strict Mode B opaque lattice feedback."""
    helper_env = ModeBChessEnv(
        opponent_depth=1,
        opponent_time_ms=10.0,
        search_depth=search_depth,
        search_budget_ms=search_budget_ms,
    )
    helper_env.board = board.copy()
    obs = helper_env._make_observation()
    legal = board.legal_moves()
    rejects = 0

    for _ in range(max_rejections):
        _, meta = agent.engine.step(obs)
        params = meta.get("params") or {}
        if all(k in params for k in ("fr", "fc", "tr", "tc")):
            fr, fc, tr, tc = (
                int(params["fr"]),
                int(params["fc"]),
                int(params["tr"]),
                int(params["tc"]),
            )
            matched = next(
                (
                    mv
                    for mv in legal
                    if mv.fr == fr
                    and mv.fc == fc
                    and mv.tr == tr
                    and mv.tc == tc
                    and (mv.promo == 0 or mv.promo == 5)
                ),
                None,
            )
            if matched is not None:
                return matched, rejects, len(legal)
        rejects += 1
        obs = helper_env._make_observation(actuation_rejected=True)
    return None, rejects, len(legal)


def _parse_human_move(raw: str, legal: list[ChessMove]) -> ChessMove | None:
    text = raw.strip().lower()
    for mv in legal:
        if mv.uci().lower() == text:
            return mv
    return None


def play_cli(
    *,
    human: bool = False,
    warmup: int = 2,
    fen: str = START_FEN,
    opp_depth: int = 2,
    search_depth: int = 4,
    max_moves: int = 80,
    delay: float = 0.0,
    seed: int = 0,
    memory_dir: str | None = None,
) -> str:
    """Run an interactive human-vs-HBLLM or live HBLLM-vs-TacticalChessAI match."""
    agent = ModeBChessAgent(seed=seed, memory_dir=memory_dir)
    env = ModeBChessEnv(
        opponent_depth=opp_depth,
        opponent_time_ms=80.0,
        search_depth=search_depth,
        search_budget_ms=110.0,
    )

    if warmup > 0:
        print(f"Warming up HBLLM Mode B from ZERO priors ({warmup} sparring games)...")
        for ep in range(warmup):
            res = agent.play_episode(
                env, fen=START_FEN, max_moves=60, max_rejections_per_move=120, retain_knowledge=True
            )
            print(
                f"  sparring {ep + 1}/{warmup}: {res['status']} "
                f"(acc={res['accepted_moves']}, rej={res['rejected_moves']})"
            )
        model = agent.engine.planner._turn_kinematics
        vals = {cid: round(model.estimated_class_value(cid), 2) for cid in sorted(model.classes)}
        print(f"Learned class values (zero priors): {vals}\n")

    agent.engine.reset_episode(retain_knowledge=True)
    obs = env.reset(fen)
    print("=== Match Start ===")
    print(f"White: HBLLM Mode B (search_depth={search_depth})")
    print(f"Black: {'Human (you)' if human else f'TacticalChessAI (depth={opp_depth})'}")
    print(render_board(env.board))

    move_num = 1
    while env.accepted_moves < max_moves:
        status = env.board.game_status()
        if status != "ongoing":
            print(f"\nGame over: {status} | FEN: {env.board.to_fen()}")
            return status

        if not human:
            rej_before = env.rejected_moves
            turn_rej = 0
            last_agent_mv = None
            last_opp_mv = None
            while turn_rej < 64:
                _, meta = agent.engine.step(obs)
                step_res = env.step(meta.get("params"))
                obs = step_res.observation
                if step_res.accepted:
                    last_agent_mv = step_res.agent_move
                    last_opp_mv = step_res.opponent_move
                    status = step_res.status
                    break
                turn_rej += 1
            else:
                print("\nStopped: agent exhausted illegal-move retries.")
                return "aborted_illegal_loop"

            rej_delta = env.rejected_moves - rej_before
            w_str = last_agent_mv.uci() if last_agent_mv else "-"
            b_str = last_opp_mv.uci() if last_opp_mv else ""
            rej_note = f" [probed {rej_delta} illegal]" if rej_delta else ""
            print(f"\n{move_num}. White: {w_str}{rej_note}  |  Black: {b_str}")
            print(render_board(env.board))
            if status != "ongoing":
                agent.engine.assimilate_feedback(
                    obs, is_success=(status == "white_win"), is_failure=(status == "black_win")
                )
                print(f"\nGame over: {status} | FEN: {env.board.to_fen()}")
                return status
            move_num += 1
            if delay > 0:
                time.sleep(delay)
            continue

        # Human vs HBLLM Mode B (White = HBLLM, Black = Human)
        w_mv, w_rej, _ = _agent_pick_legal_move(
            agent, env.board, search_depth=search_depth, search_budget_ms=110.0
        )
        if w_mv is None:
            print("\nHBLLM resigned (no move found).")
            return "aborted_illegal_loop"
        mid_board = env.board.apply_move(w_mv)
        mid_lattice = mid_board.to_array()
        print(
            f"\n{move_num}. HBLLM plays White: {w_mv.uci()}"
            + (f" [probed {w_rej}]" if w_rej else "")
        )
        print(render_board(mid_board))
        status_mid = mid_board.game_status()
        if status_mid != "ongoing":
            print(f"\nGame over: {status_mid} | FEN: {mid_board.to_fen()}")
            return status_mid

        legal_black = mid_board.legal_moves()
        while True:
            raw = input("Your move (UCI e.g. e7e5, or 'moves'/'fen'/'quit'): ").strip()
            low = raw.lower()
            if low in ("quit", "q", "exit"):
                print("Exited.")
                return "aborted"
            if low == "moves":
                print("Legal moves:", " ".join(m.uci() for m in legal_black))
                continue
            if low == "fen":
                print("FEN:", mid_board.to_fen())
                continue
            if low == "board":
                print(render_board(mid_board))
                continue
            chosen = _parse_human_move(low, legal_black)
            if chosen is not None:
                break
            print("Illegal or unrecognized move. Example: e7e5, g8f6, e8g8. Type 'moves' to list.")

        after_human = mid_board.apply_move(chosen)
        env.board = after_human
        env.accepted_moves += 1
        status_end = after_human.game_status()
        obs = env._make_observation(mid_lattice=mid_lattice, status=status_end)
        # Feed back transition outcome to Mode B planner so HBLLM keeps learning from human moves
        agent.engine.assimilate_feedback(
            obs,
            is_success=(status_end == "white_win"),
            is_failure=(status_end == "black_win"),
        )
        print(render_board(env.board))
        if status_end != "ongoing":
            print(f"\nGame over: {status_end} | FEN: {env.board.to_fen()}")
            return status_end
        move_num += 1

    print(f"\nReached max moves ({max_moves}). FEN: {env.board.to_fen()}")
    return env.board.game_status()


def main() -> int:
    parser = argparse.ArgumentParser(description="Watch or play chess against HBLLM Mode B")
    parser.add_argument("--human", action="store_true", help="Play as Black against HBLLM (White)")
    parser.add_argument("--warmup", type=int, default=2, help="Sparring episodes before match")
    parser.add_argument("--fen", type=str, default=START_FEN, help="Starting FEN position")
    parser.add_argument("--opp-depth", type=int, default=2, help="AI opponent search depth")
    parser.add_argument("--search-depth", type=int, default=4, help="HBLLM search depth")
    parser.add_argument("--max-moves", type=int, default=80, help="Max full moves to play")
    parser.add_argument("--delay", type=float, default=0.0, help="Seconds to pause between moves")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--memory-dir", type=str, default=None, help="Persistent HCIR memory dir")
    args = parser.parse_args()

    play_cli(
        human=args.human,
        warmup=args.warmup,
        fen=args.fen,
        opp_depth=args.opp_depth,
        search_depth=args.search_depth,
        max_moves=args.max_moves,
        delay=args.delay,
        seed=args.seed,
        memory_dir=args.memory_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
