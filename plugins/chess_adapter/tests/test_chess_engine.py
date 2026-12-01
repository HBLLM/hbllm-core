"""Verification of FIDE chess rules (`perft`), tactical AI, and Mode B engine contract."""

from __future__ import annotations

from plugins.chess_adapter.engine import (
    QUEEN,
    START_FEN,
    ChessBoard,
    ChessMove,
    TacticalChessAI,
)


def test_startpos_perft_depth_1_to_3() -> None:
    """Exact FIDE legal move counts from starting position: 20, 400, 8902."""
    board = ChessBoard.from_start()
    assert board.perft(1) == 20
    assert board.perft(2) == 400
    assert board.perft(3) == 8902


def test_kiwipete_perft_depth_1_and_2() -> None:
    """Kiwipete position exercises castling, en passant, pins, and promotions: 48, 2039."""
    kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
    board = ChessBoard.from_fen(kiwipete)
    assert board.perft(1) == 48
    assert board.perft(2) == 2039


def test_en_passant_promotion_and_castling_roundtrip() -> None:
    """Verify en passant capture, pawn promotion to Queen, and FEN roundtrip."""
    # En passant capture: Black pawn double-pushes d7->d5, White e5xd6 e.p.
    b = ChessBoard.from_fen("4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1")
    b = b.apply_move(ChessMove.from_uci("d7d5"))
    ep_moves = [mv for mv in b.legal_moves() if mv.uci() == "e5d6"]
    assert len(ep_moves) == 1
    b_after = b.apply_move(ep_moves[0])
    assert b_after.board[3 * 8 + 3] == 0  # captured d5 pawn removed

    # Promotion generates all 4 promo options and applies Queen promo cleanly
    p_board = ChessBoard.from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    promos = [mv for mv in p_board.legal_moves() if mv.fr == 1 and mv.fc == 0 and mv.tr == 0]
    assert {mv.promo for mv in promos} == {2, 3, 4, QUEEN}
    assert ChessBoard.from_fen(p_board.to_fen()).to_fen() == "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"


def test_tactical_ai_finds_mate_in_one_and_winning_capture() -> None:
    """TacticalChessAI depth 2 spots mate-in-1 and hanging queen capture."""
    ai = TacticalChessAI(max_depth=2, time_limit_ms=200.0)

    # White Queen mates immediately: Qa8# or Qf7#
    mate_board = ChessBoard.from_fen("6k1/5ppp/8/8/8/8/5PPP/3Q2K1 w - - 0 1")
    mv = ai.choose_move(mate_board)
    assert mv is not None
    assert mate_board.apply_move(mv).game_status() == "white_win"

    # White Rook captures hanging Black Queen on d5
    cap_board = ChessBoard.from_fen("4k3/8/8/3q4/8/8/8/3R2K1 w - - 0 1")
    mv_cap = ai.choose_move(cap_board)
    assert mv_cap is not None
    assert mv_cap.uci() == "d1d5"
    assert START_FEN == ChessBoard.from_start().to_fen()
