"""Self-contained FIDE Chess Engine & Tactical Alpha-Beta AI Opponent (Plugin Layer Only).

Implements full chess rules (castling, en passant, promotions, pin legality,
checkmate, stalemate, 50-move rule, insufficient material, threefold repetition,
and FEN serialization) plus a multi-ply Negamax/Alpha-Beta + Quiescence opponent
for evaluating Mode B experience-first HBLLM agents.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

EMPTY = 0
PAWN = 1
KNIGHT = 2
BISHOP = 3
ROOK = 4
QUEEN = 5
KING = 6

CASTLE_WK = 1
CASTLE_WQ = 2
CASTLE_BK = 4
CASTLE_BQ = 8

START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"

_FEN_CHAR_TO_PIECE = {
    "P": PAWN,
    "N": KNIGHT,
    "B": BISHOP,
    "R": ROOK,
    "Q": QUEEN,
    "K": KING,
    "p": -PAWN,
    "n": -KNIGHT,
    "b": -BISHOP,
    "r": -ROOK,
    "q": -QUEEN,
    "k": -KING,
}
_PIECE_TO_FEN_CHAR = {v: k for k, v in _FEN_CHAR_TO_PIECE.items()}
_PROMO_CHARS = {KNIGHT: "n", BISHOP: "b", ROOK: "r", QUEEN: "q"}
_CHAR_TO_PROMO = {"n": KNIGHT, "b": BISHOP, "r": ROOK, "q": QUEEN}

_KNIGHT_DELTAS = ((-2, -1), (-2, 1), (-1, -2), (-1, 2), (1, -2), (1, 2), (2, -1), (2, 1))
_KING_DELTAS = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_ORTHO_DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIAG_DIRS = ((-1, -1), (-1, 1), (1, -1), (1, 1))

# Classical PeSTO-inspired midgame piece values & piece-square tables (White perspective, row 0 = rank 8)
_PIECE_VAL = (0, 100, 320, 330, 500, 900, 20000)

_PST_PAWN = (
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    50,
    50,
    50,
    50,
    50,
    50,
    50,
    50,
    10,
    10,
    20,
    30,
    30,
    20,
    10,
    10,
    5,
    5,
    10,
    27,
    27,
    10,
    5,
    5,
    0,
    0,
    0,
    24,
    24,
    0,
    0,
    0,
    5,
    -5,
    -10,
    0,
    0,
    -10,
    -5,
    5,
    5,
    10,
    10,
    -20,
    -20,
    10,
    10,
    5,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
)
_PST_KNIGHT = (
    -50,
    -40,
    -30,
    -30,
    -30,
    -30,
    -40,
    -50,
    -40,
    -20,
    0,
    0,
    0,
    0,
    -20,
    -40,
    -30,
    0,
    10,
    15,
    15,
    10,
    0,
    -30,
    -30,
    5,
    15,
    20,
    20,
    15,
    5,
    -30,
    -30,
    0,
    15,
    20,
    20,
    15,
    0,
    -30,
    -30,
    5,
    10,
    15,
    15,
    10,
    5,
    -30,
    -40,
    -20,
    0,
    5,
    5,
    0,
    -20,
    -40,
    -50,
    -40,
    -30,
    -30,
    -30,
    -30,
    -40,
    -50,
)
_PST_BISHOP = (
    -20,
    -10,
    -10,
    -10,
    -10,
    -10,
    -10,
    -20,
    -10,
    0,
    0,
    0,
    0,
    0,
    0,
    -10,
    -10,
    0,
    5,
    10,
    10,
    5,
    0,
    -10,
    -10,
    5,
    5,
    10,
    10,
    5,
    5,
    -10,
    -10,
    0,
    10,
    10,
    10,
    10,
    0,
    -10,
    -10,
    10,
    10,
    10,
    10,
    10,
    10,
    -10,
    -10,
    5,
    0,
    0,
    0,
    0,
    5,
    -10,
    -20,
    -10,
    -10,
    -10,
    -10,
    -10,
    -10,
    -20,
)
_PST_ROOK = (
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    0,
    5,
    10,
    10,
    10,
    10,
    10,
    10,
    5,
    -5,
    0,
    0,
    0,
    0,
    0,
    0,
    -5,
    -5,
    0,
    0,
    0,
    0,
    0,
    0,
    -5,
    -5,
    0,
    0,
    0,
    0,
    0,
    0,
    -5,
    -5,
    0,
    0,
    0,
    0,
    0,
    0,
    -5,
    -5,
    0,
    0,
    0,
    0,
    0,
    0,
    -5,
    0,
    0,
    0,
    5,
    5,
    0,
    0,
    0,
)
_PST_QUEEN = (
    -20,
    -10,
    -10,
    -5,
    -5,
    -10,
    -10,
    -20,
    -10,
    0,
    0,
    0,
    0,
    0,
    0,
    -10,
    -10,
    0,
    5,
    5,
    5,
    5,
    0,
    -10,
    -5,
    0,
    5,
    5,
    5,
    5,
    0,
    -5,
    0,
    0,
    5,
    5,
    5,
    5,
    0,
    -5,
    -10,
    5,
    5,
    5,
    5,
    5,
    0,
    -10,
    -10,
    0,
    5,
    0,
    0,
    0,
    0,
    -10,
    -20,
    -10,
    -10,
    -5,
    -5,
    -10,
    -10,
    -20,
)
_PST_KING = (
    -30,
    -40,
    -40,
    -50,
    -50,
    -40,
    -40,
    -30,
    -30,
    -40,
    -40,
    -50,
    -50,
    -40,
    -40,
    -30,
    -30,
    -40,
    -40,
    -50,
    -50,
    -40,
    -40,
    -30,
    -30,
    -40,
    -40,
    -50,
    -50,
    -40,
    -40,
    -30,
    -20,
    -30,
    -30,
    -40,
    -40,
    -30,
    -30,
    -20,
    -10,
    -20,
    -20,
    -20,
    -20,
    -20,
    -20,
    -10,
    20,
    20,
    0,
    0,
    0,
    0,
    20,
    20,
    20,
    30,
    10,
    0,
    0,
    10,
    30,
    20,
)
_PSTS = ((), _PST_PAWN, _PST_KNIGHT, _PST_BISHOP, _PST_ROOK, _PST_QUEEN, _PST_KING)


@dataclass(frozen=True, slots=True)
class ChessMove:
    """Immutable chess move `(fr, fc) -> (tr, tc)` with optional promotion piece code."""

    fr: int
    fc: int
    tr: int
    tc: int
    promo: int = 0

    def uci(self) -> str:
        f_ch = chr(ord("a") + self.fc) + str(8 - self.fr)
        t_ch = chr(ord("a") + self.tc) + str(8 - self.tr)
        p_ch = _PROMO_CHARS.get(self.promo, "") if self.promo else ""
        return f_ch + t_ch + p_ch

    @classmethod
    def from_uci(cls, uci: str) -> ChessMove:
        fc = ord(uci[0]) - ord("a")
        fr = 8 - int(uci[1])
        tc = ord(uci[2]) - ord("a")
        tr = 8 - int(uci[3])
        promo = _CHAR_TO_PROMO.get(uci[4].lower(), 0) if len(uci) >= 5 else 0
        return cls(fr, fc, tr, tc, promo)


class ChessBoard:
    """Fast FIDE-compliant 8x8 chess board state with full rule validation."""

    __slots__ = ("board", "turn", "castling", "ep_sq", "halfmove", "fullmove", "_rep_counts")

    def __init__(
        self,
        board: list[int] | None = None,
        *,
        turn: int = 1,
        castling: int = CASTLE_WK | CASTLE_WQ | CASTLE_BK | CASTLE_BQ,
        ep_sq: int = -1,
        halfmove: int = 0,
        fullmove: int = 1,
        rep_counts: dict[tuple[bytes, int, int, int], int] | None = None,
    ) -> None:
        self.board: list[int] = list(board) if board is not None else [0] * 64
        self.turn = turn
        self.castling = castling
        self.ep_sq = ep_sq
        self.halfmove = halfmove
        self.fullmove = fullmove
        self._rep_counts: dict[tuple[bytes, int, int, int], int] = (
            dict(rep_counts) if rep_counts is not None else {}
        )
        if rep_counts is None:
            k = self._pos_key()
            self._rep_counts[k] = 1

    @classmethod
    def from_start(cls) -> ChessBoard:
        return cls.from_fen(START_FEN)

    @classmethod
    def from_fen(cls, fen: str) -> ChessBoard:
        parts = fen.strip().split()
        ranks = parts[0].split("/")
        if len(ranks) != 8:
            raise ValueError(f"Invalid FEN ranks: {fen!r}")
        board = [0] * 64
        for r, rank_str in enumerate(ranks):
            c = 0
            for ch in rank_str:
                if ch.isdigit():
                    c += int(ch)
                else:
                    board[r * 8 + c] = _FEN_CHAR_TO_PIECE[ch]
                    c += 1
        turn = 1 if len(parts) < 2 or parts[1] == "w" else -1
        c_str = parts[2] if len(parts) > 2 else "-"
        castling = 0
        if "K" in c_str:
            castling |= CASTLE_WK
        if "Q" in c_str:
            castling |= CASTLE_WQ
        if "k" in c_str:
            castling |= CASTLE_BK
        if "q" in c_str:
            castling |= CASTLE_BQ
        ep_str = parts[3] if len(parts) > 3 else "-"
        ep_sq = -1 if ep_str == "-" else ((8 - int(ep_str[1])) * 8 + (ord(ep_str[0]) - ord("a")))
        hm = int(parts[4]) if len(parts) > 4 else 0
        fm = int(parts[5]) if len(parts) > 5 else 1
        return cls(board, turn=turn, castling=castling, ep_sq=ep_sq, halfmove=hm, fullmove=fm)

    def to_fen(self) -> str:
        rows: list[str] = []
        for r in range(8):
            empties = 0
            s = []
            for c in range(8):
                p = self.board[r * 8 + c]
                if p == 0:
                    empties += 1
                else:
                    if empties:
                        s.append(str(empties))
                        empties = 0
                    s.append(_PIECE_TO_FEN_CHAR[p])
            if empties:
                s.append(str(empties))
            rows.append("".join(s))
        t_ch = "w" if self.turn == 1 else "b"
        c_parts = []
        if self.castling & CASTLE_WK:
            c_parts.append("K")
        if self.castling & CASTLE_WQ:
            c_parts.append("Q")
        if self.castling & CASTLE_BK:
            c_parts.append("k")
        if self.castling & CASTLE_BQ:
            c_parts.append("q")
        c_str = "".join(c_parts) or "-"
        ep_str = (
            "-"
            if self.ep_sq < 0
            else (chr(ord("a") + (self.ep_sq % 8)) + str(8 - (self.ep_sq // 8)))
        )
        return f"{'/'.join(rows)} {t_ch} {c_str} {ep_str} {self.halfmove} {self.fullmove}"

    def to_array(self) -> np.ndarray:
        return np.asarray(self.board, dtype=np.int16).reshape(8, 8)

    def copy(self) -> ChessBoard:
        return ChessBoard(
            self.board,
            turn=self.turn,
            castling=self.castling,
            ep_sq=self.ep_sq,
            halfmove=self.halfmove,
            fullmove=self.fullmove,
            rep_counts=self._rep_counts,
        )

    def _pos_key(self) -> tuple[bytes, int, int, int]:
        return (bytes((p + 8) for p in self.board), self.turn, self.castling, self.ep_sq)

    def find_king(self, side: int) -> int:
        target = KING if side == 1 else -KING
        try:
            return self.board.index(target)
        except ValueError:
            return -1

    def is_square_attacked(self, r: int, c: int, by_side: int) -> bool:
        b = self.board
        # Pawn attacks: a pawn of `by_side` moves toward smaller row if by_side==1, larger if -1
        pawn_src_r = r + 1 if by_side == 1 else r - 1
        pawn_tok = PAWN if by_side == 1 else -PAWN
        if 0 <= pawn_src_r < 8:
            if c > 0 and b[pawn_src_r * 8 + c - 1] == pawn_tok:
                return True
            if c < 7 and b[pawn_src_r * 8 + c + 1] == pawn_tok:
                return True

        # Knights
        knight_tok = KNIGHT if by_side == 1 else -KNIGHT
        for dr, dc in _KNIGHT_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and b[nr * 8 + nc] == knight_tok:
                return True

        # King
        king_tok = KING if by_side == 1 else -KING
        for dr, dc in _KING_DELTAS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < 8 and 0 <= nc < 8 and b[nr * 8 + nc] == king_tok:
                return True

        # Orthogonal sliders (Rook / Queen)
        rook_tok = ROOK if by_side == 1 else -ROOK
        queen_tok = QUEEN if by_side == 1 else -QUEEN
        for dr, dc in _ORTHO_DIRS:
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                tok = b[nr * 8 + nc]
                if tok != 0:
                    if tok == rook_tok or tok == queen_tok:
                        return True
                    break
                nr += dr
                nc += dc

        # Diagonal sliders (Bishop / Queen)
        bishop_tok = BISHOP if by_side == 1 else -BISHOP
        for dr, dc in _DIAG_DIRS:
            nr, nc = r + dr, c + dc
            while 0 <= nr < 8 and 0 <= nc < 8:
                tok = b[nr * 8 + nc]
                if tok != 0:
                    if tok == bishop_tok or tok == queen_tok:
                        return True
                    break
                nr += dr
                nc += dc

        return False

    def in_check(self, side: int | None = None) -> bool:
        s = self.turn if side is None else side
        ksq = self.find_king(s)
        if ksq < 0:
            return False
        return self.is_square_attacked(ksq // 8, ksq % 8, -s)

    def _pseudo_moves(self) -> list[ChessMove]:
        b = self.board
        side = self.turn
        moves: list[ChessMove] = []
        fwd = -1 if side == 1 else 1
        start_rank = 6 if side == 1 else 1
        promo_rank = 0 if side == 1 else 7

        for sq in range(64):
            tok = b[sq]
            if tok == 0 or (tok > 0) != (side > 0):
                continue
            pt = abs(tok)
            fr, fc = divmod(sq, 8)

            if pt == PAWN:
                tr1 = fr + fwd
                if 0 <= tr1 < 8:
                    idx1 = tr1 * 8 + fc
                    if b[idx1] == 0:
                        if tr1 == promo_rank:
                            for pr in (QUEEN, ROOK, BISHOP, KNIGHT):
                                moves.append(ChessMove(fr, fc, tr1, fc, pr))
                        else:
                            moves.append(ChessMove(fr, fc, tr1, fc))
                            if fr == start_rank:
                                tr2 = fr + 2 * fwd
                                if b[tr2 * 8 + fc] == 0:
                                    moves.append(ChessMove(fr, fc, tr2, fc))
                    for dc in (-1, 1):
                        tc = fc + dc
                        if 0 <= tc < 8:
                            cap_sq = tr1 * 8 + tc
                            dst = b[cap_sq]
                            if dst != 0 and (dst > 0) != (side > 0):
                                if tr1 == promo_rank:
                                    for pr in (QUEEN, ROOK, BISHOP, KNIGHT):
                                        moves.append(ChessMove(fr, fc, tr1, tc, pr))
                                else:
                                    moves.append(ChessMove(fr, fc, tr1, tc))
                            elif cap_sq == self.ep_sq:
                                moves.append(ChessMove(fr, fc, tr1, tc))

            elif pt == KNIGHT:
                for dr, dc in _KNIGHT_DELTAS:
                    tr, tc = fr + dr, fc + dc
                    if 0 <= tr < 8 and 0 <= tc < 8:
                        dst = b[tr * 8 + tc]
                        if dst == 0 or (dst > 0) != (side > 0):
                            moves.append(ChessMove(fr, fc, tr, tc))

            elif pt == KING:
                for dr, dc in _KING_DELTAS:
                    tr, tc = fr + dr, fc + dc
                    if 0 <= tr < 8 and 0 <= tc < 8:
                        dst = b[tr * 8 + tc]
                        if dst == 0 or (dst > 0) != (side > 0):
                            moves.append(ChessMove(fr, fc, tr, tc))
                # Castling
                if side == 1 and fr == 7 and fc == 4:
                    if (
                        (self.castling & CASTLE_WK)
                        and b[61] == 0
                        and b[62] == 0
                        and b[63] == ROOK
                        and not self.is_square_attacked(7, 4, -1)
                        and not self.is_square_attacked(7, 5, -1)
                        and not self.is_square_attacked(7, 6, -1)
                    ):
                        moves.append(ChessMove(7, 4, 7, 6))
                    if (
                        (self.castling & CASTLE_WQ)
                        and b[59] == 0
                        and b[58] == 0
                        and b[57] == 0
                        and b[56] == ROOK
                        and not self.is_square_attacked(7, 4, -1)
                        and not self.is_square_attacked(7, 3, -1)
                        and not self.is_square_attacked(7, 2, -1)
                    ):
                        moves.append(ChessMove(7, 4, 7, 2))
                elif side == -1 and fr == 0 and fc == 4:
                    if (
                        (self.castling & CASTLE_BK)
                        and b[5] == 0
                        and b[6] == 0
                        and b[7] == -ROOK
                        and not self.is_square_attacked(0, 4, 1)
                        and not self.is_square_attacked(0, 5, 1)
                        and not self.is_square_attacked(0, 6, 1)
                    ):
                        moves.append(ChessMove(0, 4, 0, 6))
                    if (
                        (self.castling & CASTLE_BQ)
                        and b[3] == 0
                        and b[2] == 0
                        and b[1] == 0
                        and b[0] == -ROOK
                        and not self.is_square_attacked(0, 4, 1)
                        and not self.is_square_attacked(0, 3, 1)
                        and not self.is_square_attacked(0, 2, 1)
                    ):
                        moves.append(ChessMove(0, 4, 0, 2))

            else:
                dirs = (
                    _ORTHO_DIRS
                    if pt == ROOK
                    else (_DIAG_DIRS if pt == BISHOP else (*_ORTHO_DIRS, *_DIAG_DIRS))
                )
                for dr, dc in dirs:
                    tr, tc = fr + dr, fc + dc
                    while 0 <= tr < 8 and 0 <= tc < 8:
                        dst = b[tr * 8 + tc]
                        if dst == 0:
                            moves.append(ChessMove(fr, fc, tr, tc))
                        else:
                            if (dst > 0) != (side > 0):
                                moves.append(ChessMove(fr, fc, tr, tc))
                            break
                        tr += dr
                        tc += dc

        return moves

    def apply_move(self, mv: ChessMove, *, track_rep: bool = True) -> ChessBoard:
        """Apply move without re-validating check legality and return new ChessBoard."""
        nb = list(self.board)
        f_sq = mv.fr * 8 + mv.fc
        t_sq = mv.tr * 8 + mv.tc
        tok = nb[f_sq]
        pt = abs(tok)
        side = self.turn
        captured = nb[t_sq]

        new_ep = -1
        new_castling = self.castling

        # En passant capture
        if pt == PAWN and t_sq == self.ep_sq:
            cap_r = mv.tr + (1 if side == 1 else -1)
            nb[cap_r * 8 + mv.tc] = 0
            captured = -side * PAWN

        # Double pawn push sets ep square
        if pt == PAWN and abs(mv.tr - mv.fr) == 2:
            new_ep = ((mv.fr + mv.tr) // 2) * 8 + mv.fc

        # Castling rook movement
        if pt == KING and abs(mv.tc - mv.fc) == 2:
            if mv.tc == 6:
                nb[mv.fr * 8 + 5] = nb[mv.fr * 8 + 7]
                nb[mv.fr * 8 + 7] = 0
            elif mv.tc == 2:
                nb[mv.fr * 8 + 3] = nb[mv.fr * 8 + 0]
                nb[mv.fr * 8 + 0] = 0

        # Update castling flags
        if pt == KING:
            if side == 1:
                new_castling &= ~(CASTLE_WK | CASTLE_WQ)
            else:
                new_castling &= ~(CASTLE_BK | CASTLE_BQ)
        elif pt == ROOK:
            if f_sq == 63:
                new_castling &= ~CASTLE_WK
            elif f_sq == 56:
                new_castling &= ~CASTLE_WQ
            elif f_sq == 7:
                new_castling &= ~CASTLE_BK
            elif f_sq == 0:
                new_castling &= ~CASTLE_BQ
        if t_sq == 63:
            new_castling &= ~CASTLE_WK
        elif t_sq == 56:
            new_castling &= ~CASTLE_WQ
        elif t_sq == 7:
            new_castling &= ~CASTLE_BK
        elif t_sq == 0:
            new_castling &= ~CASTLE_BQ

        moved_tok = (mv.promo * side) if (pt == PAWN and mv.promo) else tok
        nb[f_sq] = 0
        nb[t_sq] = moved_tok

        hm = 0 if (pt == PAWN or captured != 0) else (self.halfmove + 1)
        fm = self.fullmove + (1 if side == -1 else 0)
        child = ChessBoard(
            nb,
            turn=-side,
            castling=new_castling,
            ep_sq=new_ep,
            halfmove=hm,
            fullmove=fm,
            rep_counts=self._rep_counts if track_rep else {},
        )
        if track_rep:
            k = child._pos_key()
            child._rep_counts[k] = child._rep_counts.get(k, 0) + 1
        return child

    def legal_moves(self) -> list[ChessMove]:
        legal: list[ChessMove] = []
        moving_side = self.turn
        b = self.board
        for mv in self._pseudo_moves():
            if abs(b[mv.tr * 8 + mv.tc]) == KING:
                continue
            nxt = self.apply_move(mv, track_rep=False)
            if not nxt.in_check(moving_side):
                legal.append(mv)
        return legal

    def is_insufficient_material(self) -> bool:
        non_kings: list[tuple[int, int, int]] = []
        for sq, tok in enumerate(self.board):
            pt = abs(tok)
            if pt == 0 or pt == KING:
                continue
            if pt in (PAWN, ROOK, QUEEN):
                return False
            non_kings.append((tok, sq // 8, sq % 8))
        if len(non_kings) <= 1:
            return True
        if len(non_kings) == 2 and all(abs(t) == BISHOP for t, _, _ in non_kings):
            c0 = (non_kings[0][1] + non_kings[0][2]) % 2
            c1 = (non_kings[1][1] + non_kings[1][2]) % 2
            return c0 == c1
        return False

    def is_threefold_repetition(self) -> bool:
        return self._rep_counts.get(self._pos_key(), 0) >= 3

    def game_status(self) -> str:
        """Return 'ongoing', 'white_win', 'black_win', or 'draw'."""
        if (
            self.halfmove >= 100
            or self.is_threefold_repetition()
            or self.is_insufficient_material()
        ):
            return "draw"
        if not self.legal_moves():
            if self.in_check():
                return "black_win" if self.turn == 1 else "white_win"
            return "draw"
        return "ongoing"

    def perft(self, depth: int) -> int:
        if depth <= 0:
            return 1
        if depth == 1:
            return len(self.legal_moves())
        total = 0
        for mv in self.legal_moves():
            total += self.apply_move(mv, track_rep=False).perft(depth - 1)
        return total


def evaluate_chess_board(board: ChessBoard) -> float:
    """Static centipawn evaluation from `board.turn` perspective."""
    b = board.board
    score = 0.0
    w_bishops = 0
    b_bishops = 0
    for sq in range(64):
        tok = b[sq]
        if tok == 0:
            continue
        pt = abs(tok)
        val = float(_PIECE_VAL[pt])
        if tok > 0:
            score += val + _PSTS[pt][sq]
            if pt == BISHOP:
                w_bishops += 1
        else:
            r, c = divmod(sq, 8)
            mirrored = (7 - r) * 8 + c
            score -= val + _PSTS[pt][mirrored]
            if pt == BISHOP:
                b_bishops += 1
    if w_bishops >= 2:
        score += 35.0
    if b_bishops >= 2:
        score -= 35.0
    return score if board.turn == 1 else -score


class TacticalChessAI:
    """Iterative-Deepening Negamax + Alpha-Beta + Quiescence chess opponent."""

    def __init__(self, *, max_depth: int = 3, time_limit_ms: float = 120.0) -> None:
        self.max_depth = int(max_depth)
        self.time_limit_ms = float(time_limit_ms)
        self._tt: dict[tuple[bytes, int, int, int], tuple[int, float, int]] = {}
        self._killers: dict[int, list[ChessMove]] = {}

    def _order_moves(
        self, board: ChessBoard, moves: list[ChessMove], ply: int, hash_mv: ChessMove | None = None
    ) -> list[ChessMove]:
        b = board.board
        ks = self._killers.get(ply, [])

        def _key(mv: ChessMove) -> int:
            if hash_mv is not None and mv == hash_mv:
                return -1_000_000
            cap = b[mv.tr * 8 + mv.tc]
            if cap != 0:
                att = abs(b[mv.fr * 8 + mv.fc])
                return -100_000 - (10 * _PIECE_VAL[abs(cap)] - _PIECE_VAL[att])
            if mv.promo:
                return -90_000 - _PIECE_VAL[mv.promo]
            if mv in ks:
                return -50_000
            return 0

        return sorted(moves, key=_key)

    def choose_move(self, board: ChessBoard) -> ChessMove | None:
        legal = board.legal_moves()
        if not legal:
            return None
        if len(legal) == 1:
            return legal[0]

        deadline = time.perf_counter() + (self.time_limit_ms / 1000.0)
        self._killers.clear()
        if len(self._tt) > 50_000:
            self._tt.clear()

        def _quiesce(cur: ChessBoard, alpha: float, beta: float, qdepth: int) -> float:
            stand_pat = evaluate_chess_board(cur)
            if stand_pat >= beta:
                return beta
            if alpha < stand_pat:
                alpha = stand_pat
            if qdepth <= 0 or time.perf_counter() >= deadline:
                return alpha
            cb = cur.board
            caps = [mv for mv in cur.legal_moves() if cb[mv.tr * 8 + mv.tc] != 0 or mv.promo != 0]
            for mv in self._order_moves(cur, caps, 99):
                nxt = cur.apply_move(mv, track_rep=False)
                sc = -_quiesce(nxt, -beta, -alpha, qdepth - 1)
                if sc >= beta:
                    return beta
                if sc > alpha:
                    alpha = sc
            return alpha

        def _negamax(cur: ChessBoard, depth: int, alpha: float, beta: float, ply: int) -> float:
            if cur.halfmove >= 100 or cur.is_insufficient_material():
                return 0.0
            key = cur._pos_key()
            tt_hit = self._tt.get(key)
            if tt_hit is not None and tt_hit[0] >= depth:
                flag, val = tt_hit[2], tt_hit[1]
                if flag == 0:
                    return val
                if flag == -1 and val > alpha:
                    alpha = val
                elif flag == 1 and val < beta:
                    beta = val
                if alpha >= beta:
                    return val

            if depth <= 0 or time.perf_counter() >= deadline:
                return _quiesce(cur, alpha, beta, 3)

            mvs = cur.legal_moves()
            if not mvs:
                if cur.in_check():
                    return -50_000.0 + ply
                return 0.0

            alpha_orig = alpha
            best_v = -1e9
            for mv in self._order_moves(cur, mvs, ply):
                nxt = cur.apply_move(mv, track_rep=False)
                val = -_negamax(nxt, depth - 1, -beta, -alpha, ply + 1)
                if val > best_v:
                    best_v = val
                if val > alpha:
                    alpha = val
                if alpha >= beta:
                    if cur.board[mv.tr * 8 + mv.tc] == 0:
                        kl = self._killers.setdefault(ply, [])
                        if mv not in kl:
                            kl.insert(0, mv)
                            if len(kl) > 2:
                                kl.pop()
                    break
                if time.perf_counter() >= deadline:
                    break

            flag_out = 0 if (alpha_orig < best_v < beta) else (-1 if best_v >= beta else 1)
            self._tt[key] = (depth, best_v, flag_out)
            return best_v

        best_mv = legal[0]
        for d in range(1, self.max_depth + 1):
            if time.perf_counter() >= deadline and d > 1:
                break
            cur_best = best_mv
            cur_sc = -1e9
            alpha = -1e9
            beta = 1e9
            ordered = self._order_moves(board, legal, 0, hash_mv=best_mv)
            completed = True
            for mv in ordered:
                if time.perf_counter() >= deadline and d > 1:
                    completed = False
                    break
                nxt = board.apply_move(mv, track_rep=False)
                val = -_negamax(nxt, d - 1, -beta, -alpha, 1)
                if val > cur_sc:
                    cur_sc = val
                    cur_best = mv
                if val > alpha:
                    alpha = val
            if completed or d == 1:
                best_mv = cur_best
        return best_mv
