"""Concrete S-expression AST, lexer, recursive-descent parser, and value bijection."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.registers import REGISTER_NAMES

# ═══════════════════════════════════════════════════════════════════════════
# Errors & Concrete S-Expression AST
# ═══════════════════════════════════════════════════════════════════════════


class HCIRParseError(ValueError):
    """Raised when `.hcir` text fails lexical, syntactic, or Rule-0 validation."""

    def __init__(self, message: str, *, line: int = 1, col: int = 1) -> None:
        self.line = line
        self.col = col
        super().__init__(f"line {line}, col {col}: {message}")


@dataclass(frozen=True)
class SAtomNil:
    line: int
    col: int


@dataclass(frozen=True)
class SAtomBool:
    value: bool
    line: int
    col: int


@dataclass(frozen=True)
class SAtomInt:
    value: int
    line: int
    col: int


@dataclass(frozen=True)
class SAtomFloat:
    value: float
    line: int
    col: int


@dataclass(frozen=True)
class SAtomStr:
    value: str
    line: int
    col: int


@dataclass(frozen=True)
class SAtomReg:
    slot: str
    line: int
    col: int


@dataclass(frozen=True)
class SAtomVar:
    name: str
    line: int
    col: int


@dataclass(frozen=True)
class SAtomKw:
    name: str
    line: int
    col: int


@dataclass(frozen=True)
class SAtomSym:
    name: str
    line: int
    col: int


@dataclass(frozen=True)
class SList:
    items: tuple[SNode, ...]
    line: int
    col: int


SNode = (
    SAtomNil
    | SAtomBool
    | SAtomInt
    | SAtomFloat
    | SAtomStr
    | SAtomReg
    | SAtomVar
    | SAtomKw
    | SAtomSym
    | SList
)

_FORBIDDEN_LISP_HEADS: frozenset[str] = frozenset({"defmacro", "eval", "lambda", "quote", "if"})
_VAR_RE = re.compile(r"^\?[A-Za-z0-9_.-]+$")
_KW_RE = re.compile(r"^:[A-Za-z_][A-Za-z0-9_-]*$")
_SAFE_SYM_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_./*+\-?]*$")
_INT_RE = re.compile(r"^[+-]?[0-9]+$")
_FLOAT_RE = re.compile(r"^[+-]?[0-9]+(?:\.[0-9]+(?:[eE][+-]?[0-9]+)?|[eE][+-]?[0-9]+)$")

# ═══════════════════════════════════════════════════════════════════════════
# Lexer & Recursive-Descent S-Expression Parser
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    line: int
    col: int


def _tokenize(src: str) -> list[_Token]:
    tokens: list[_Token] = []
    i = 0
    n = len(src)
    line = 1
    col = 1

    while i < n:
        ch = src[i]
        if ch in (" ", "\t", "\r"):
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue
        if ch == ";":
            while i < n and src[i] != "\n":
                i += 1
                col += 1
            continue
        if ch == "(":
            tokens.append(_Token("LPAREN", "(", line, col))
            i += 1
            col += 1
            continue
        if ch == ")":
            tokens.append(_Token("RPAREN", ")", line, col))
            i += 1
            col += 1
            continue
        if ch == '"':
            start_line, start_col = line, col
            i += 1
            col += 1
            buf: list[str] = []
            closed = False
            while i < n:
                c = src[i]
                if c == '"':
                    i += 1
                    col += 1
                    closed = True
                    break
                if c == "\\":
                    i += 1
                    col += 1
                    if i >= n:
                        raise HCIRParseError("Unterminated escape in string", line=line, col=col)
                    esc = src[i]
                    if esc in ('"', "\\", "/"):
                        buf.append(esc)
                        i += 1
                        col += 1
                    elif esc == "n":
                        buf.append("\n")
                        i += 1
                        col += 1
                    elif esc == "r":
                        buf.append("\r")
                        i += 1
                        col += 1
                    elif esc == "b":
                        buf.append("\b")
                        i += 1
                        col += 1
                    elif esc == "f":
                        buf.append("\f")
                        i += 1
                        col += 1
                    elif esc == "t":
                        buf.append("\t")
                        i += 1
                        col += 1
                    elif esc == "u":
                        hex_part = src[i + 1 : i + 5]
                        if len(hex_part) < 4 or not all(
                            hc in "0123456789abcdefABCDEF" for hc in hex_part
                        ):
                            raise HCIRParseError(
                                f"Invalid \\u escape: {hex_part!r}", line=line, col=col
                            )
                        cp = int(hex_part, 16)
                        if 0xD800 <= cp <= 0xDBFF:
                            if src[i + 5 : i + 7] == "\\u":
                                lo_hex = src[i + 7 : i + 11]
                                if len(lo_hex) == 4 and all(
                                    hc in "0123456789abcdefABCDEF" for hc in lo_hex
                                ):
                                    lo = int(lo_hex, 16)
                                    if 0xDC00 <= lo <= 0xDFFF:
                                        combined = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                                        buf.append(chr(combined))
                                        i += 11
                                        col += 11
                                        continue
                            raise HCIRParseError(
                                f"Unpaired high UTF-16 surrogate \\u{hex_part}",
                                line=line,
                                col=col,
                            )
                        if 0xDC00 <= cp <= 0xDFFF:
                            raise HCIRParseError(
                                f"Unpaired low UTF-16 surrogate \\u{hex_part}",
                                line=line,
                                col=col,
                            )
                        buf.append(chr(cp))
                        i += 5
                        col += 5
                    else:
                        raise HCIRParseError(
                            f"Unsupported string escape \\{esc}", line=line, col=col
                        )
                elif c == "\n":
                    buf.append(c)
                    i += 1
                    line += 1
                    col = 1
                else:
                    buf.append(c)
                    i += 1
                    col += 1
            if not closed:
                raise HCIRParseError("Unterminated string literal", line=start_line, col=start_col)
            tokens.append(_Token("STRING", "".join(buf), start_line, start_col))
            continue

        start_i = i
        start_col = col
        while i < n and src[i] not in (" ", "\t", "\r", "\n", "(", ")", '"', ";"):
            i += 1
            col += 1
        tokens.append(_Token("ATOM", src[start_i:i], line, start_col))

    return tokens


def _classify_atom(tok: _Token) -> SNode:
    txt, line, col = tok.text, tok.line, tok.col
    if tok.kind == "STRING":
        return SAtomStr(txt, line, col)
    if txt == "nil":
        return SAtomNil(line, col)
    if txt == "true":
        return SAtomBool(True, line, col)
    if txt == "false":
        return SAtomBool(False, line, col)
    if txt.lower() in ("nan", "+nan", "-nan"):
        raise HCIRParseError("NaN float literal is not allowed in .hcir", line=line, col=col)
    if txt in ("+inf", "-inf"):
        return SAtomFloat(float("inf") if txt == "+inf" else float("-inf"), line, col)
    if _INT_RE.fullmatch(txt):
        return SAtomInt(int(txt), line, col)
    if _FLOAT_RE.fullmatch(txt):
        val = float(txt)
        if val == 0.0:
            val = 0.0
        return SAtomFloat(val, line, col)
    if txt.startswith("$"):
        if txt in REGISTER_NAMES:
            return SAtomReg(txt, line, col)
        raise HCIRParseError(
            f"Invalid register {txt!r}; expected one of $r0..$r7", line=line, col=col
        )
    if txt.startswith("?"):
        if not _VAR_RE.fullmatch(txt):
            raise HCIRParseError(f"Invalid symbolic variable {txt!r}", line=line, col=col)
        return SAtomVar(txt, line, col)
    if txt.startswith(":"):
        if not _KW_RE.fullmatch(txt):
            raise HCIRParseError(f"Invalid keyword {txt!r}", line=line, col=col)
        return SAtomKw(txt[1:], line, col)
    if txt == "->" or _SAFE_SYM_RE.fullmatch(txt):
        return SAtomSym(txt, line, col)
    raise HCIRParseError(f"Invalid atom token {txt!r}", line=line, col=col)


def _parse_sexpr_nodes(src: str, *, max_depth: int = 256) -> list[SNode]:
    tokens = _tokenize(src)
    pos = 0
    total = len(tokens)

    def parse_one(depth: int = 0) -> SNode:
        nonlocal pos
        if depth > max_depth:
            tok = tokens[pos] if pos < total else tokens[-1]
            raise HCIRParseError(
                f"Maximum S-expression nesting depth ({max_depth}) exceeded",
                line=tok.line,
                col=tok.col,
            )
        tok = tokens[pos]
        if tok.kind == "LPAREN":
            start_line, start_col = tok.line, tok.col
            pos += 1
            items: list[SNode] = []
            while pos < total and tokens[pos].kind != "RPAREN":
                items.append(parse_one(depth + 1))
            if pos >= total:
                raise HCIRParseError("Unclosed '('", line=start_line, col=start_col)
            pos += 1
            return SList(tuple(items), start_line, start_col)
        if tok.kind == "RPAREN":
            raise HCIRParseError("Unexpected ')'", line=tok.line, col=tok.col)
        pos += 1
        return _classify_atom(tok)

    forms: list[SNode] = []
    while pos < total:
        forms.append(parse_one(0))
    return forms


# ═══════════════════════════════════════════════════════════════════════════
# Lossless Value Bijection (Untyped Payloads)
# ═══════════════════════════════════════════════════════════════════════════


def _format_float(val: float) -> str:
    fv = float(val)
    if math.isnan(fv):
        raise ValueError("NaN is not permitted in canonical .hcir")
    if math.isinf(fv):
        return "+inf" if fv > 0.0 else "-inf"
    if fv == 0.0:
        fv = 0.0
    s = repr(fv)
    if "." not in s and "e" not in s and "E" not in s:
        s = f"{s}.0"
    return s


def _quote_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _is_bare_ident(value: str) -> bool:
    return (
        value not in ("nil", "true", "false")
        and bool(_SAFE_SYM_RE.fullmatch(value))
        and not value.startswith(("?", ":", "$"))
    )


def _encode_ident(value: str) -> SAtomSym | SAtomStr:
    if _is_bare_ident(value):
        return SAtomSym(value, 0, 0)
    return SAtomStr(value, 0, 0)


def _encode_str_token(value: str) -> SAtomReg | SAtomVar | SAtomStr:
    if value in REGISTER_NAMES:
        return SAtomReg(value, 0, 0)
    if _VAR_RE.fullmatch(value):
        return SAtomVar(value, 0, 0)
    return SAtomStr(value, 0, 0)


def _encode_value(value: Any) -> SNode:
    if value is None:
        return SAtomNil(0, 0)
    if isinstance(value, bool):
        return SAtomBool(value, 0, 0)
    if isinstance(value, int):
        return SAtomInt(value, 0, 0)
    if isinstance(value, float):
        return SAtomFloat(float(value), 0, 0)
    if isinstance(value, str):
        return _encode_str_token(value)
    if isinstance(value, tuple):
        return SList((SAtomSym("tuple", 0, 0), *(_encode_value(v) for v in value)), 0, 0)
    if isinstance(value, list):
        return SList((SAtomSym("list", 0, 0), *(_encode_value(v) for v in value)), 0, 0)
    if isinstance(value, Mapping):
        entries = sorted(value.items(), key=lambda kv: str(kv[0]))
        pairs = tuple(SList((SAtomStr(str(k), 0, 0), _encode_value(v)), 0, 0) for k, v in entries)
        return SList((SAtomSym("map", 0, 0), *pairs), 0, 0)
    if hasattr(value, "value") and isinstance(getattr(value, "value"), str):
        return _encode_str_token(str(value.value))
    if hasattr(value, "model_dump"):
        return _encode_value(value.model_dump())
    raise TypeError(f"Unsupported value type for .hcir encoding: {type(value).__name__}")


def _decode_str(node: SNode, *, allow_sym: bool = True, allow_reg_var: bool = True) -> str:
    if isinstance(node, SAtomStr):
        return node.value
    if allow_reg_var and isinstance(node, SAtomReg):
        return node.slot
    if allow_reg_var and isinstance(node, SAtomVar):
        return node.name
    if allow_sym and isinstance(node, SAtomSym):
        return node.name
    raise HCIRParseError(f"Expected string/symbol atom, got {node!r}", line=node.line, col=node.col)


def _decode_kv_pairs(nodes: Sequence[SNode]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in nodes:
        if not isinstance(item, SList) or len(item.items) != 2:
            raise HCIRParseError(
                "Expected (key value) pair in map/params", line=item.line, col=item.col
            )
        k = _decode_str(item.items[0], allow_sym=True, allow_reg_var=False)
        out[k] = _decode_value(item.items[1])
    return out


def _decode_value(node: SNode) -> Any:
    if isinstance(node, SAtomNil):
        return None
    if isinstance(node, SAtomBool):
        return node.value
    if isinstance(node, SAtomInt):
        return node.value
    if isinstance(node, SAtomFloat):
        return node.value
    if isinstance(node, SAtomStr):
        return node.value
    if isinstance(node, SAtomReg):
        return node.slot
    if isinstance(node, SAtomVar):
        return node.name
    if isinstance(node, SAtomSym):
        return node.name
    if isinstance(node, SAtomKw):
        raise HCIRParseError(
            f"Unexpected keyword :{node.name} in value position", line=node.line, col=node.col
        )
    assert isinstance(node, SList)
    if not node.items:
        raise HCIRParseError(
            "Empty '()' is not valid in untyped value position", line=node.line, col=node.col
        )
    head = node.items[0]
    if not isinstance(head, SAtomSym):
        raise HCIRParseError(
            "Expected symbolic head in value container", line=head.line, col=head.col
        )
    if head.name in _FORBIDDEN_LISP_HEADS:
        raise HCIRParseError(
            f"Lisp form '{head.name}' is forbidden by ADR 007 Rule 0", line=head.line, col=head.col
        )
    if head.name == "list":
        return [_decode_value(item) for item in node.items[1:]]
    if head.name == "tuple":
        return tuple(_decode_value(item) for item in node.items[1:])
    if head.name == "map":
        return _decode_kv_pairs(node.items[1:])
    if head.name == "pattern":
        from hbllm.hcir.sexpr import _decode_graph_pattern

        return _decode_graph_pattern(node).model_dump()
    if head.name == "pattern-map":
        return _decode_kv_pairs(node.items[1:])
    if head.name == "expr-guard":
        from hbllm.hcir.sexpr import _decode_expr_guard

        return _decode_expr_guard(node)
    if head.name == "fuzzy-ast":
        if len(node.items) != 2:
            raise HCIRParseError(
                "(fuzzy-ast ...) requires 1 child form", line=node.line, col=node.col
            )
        from hbllm.hcir.sexpr import _decode_fuzzy_expr

        return _decode_fuzzy_expr(node.items[1]).model_dump()
    raise HCIRParseError(
        f"Unsupported form '{head.name}' in untyped value position", line=head.line, col=head.col
    )


def _decode_bool(node: SNode) -> bool:
    if isinstance(node, SAtomBool):
        return node.value
    raise HCIRParseError(f"Expected true/false boolean, got {node!r}", line=node.line, col=node.col)


def _decode_int(node: SNode) -> int:
    if isinstance(node, SAtomInt):
        return node.value
    raise HCIRParseError(f"Expected integer, got {node!r}", line=node.line, col=node.col)


def _decode_float(node: SNode) -> float:
    if isinstance(node, SAtomFloat):
        return node.value
    if isinstance(node, SAtomInt):
        return float(node.value)
    raise HCIRParseError(f"Expected float/int number, got {node!r}", line=node.line, col=node.col)


def _head_sym(lst: SList) -> str:
    if not lst.items or not isinstance(lst.items[0], SAtomSym):
        raise HCIRParseError("Expected list with symbolic head", line=lst.line, col=lst.col)
    h = lst.items[0].name
    if h in _FORBIDDEN_LISP_HEADS:
        raise HCIRParseError(
            f"Form '({h} ...)' is forbidden in .hcir v1 (ADR 007 Rule 0)",
            line=lst.items[0].line,
            col=lst.items[0].col,
        )
    return h


def _split_kw_and_pos(items: Sequence[SNode]) -> tuple[dict[str, SNode], list[SNode]]:
    kws: dict[str, SNode] = {}
    pos: list[SNode] = []
    i = 0
    n = len(items)
    while i < n:
        cur = items[i]
        if isinstance(cur, SAtomKw):
            if i + 1 >= n:
                raise HCIRParseError(
                    f"Keyword :{cur.name} missing value", line=cur.line, col=cur.col
                )
            if cur.name in kws:
                raise HCIRParseError(f"Duplicate keyword :{cur.name}", line=cur.line, col=cur.col)
            kws[cur.name] = items[i + 1]
            i += 2
        else:
            pos.append(cur)
            i += 1
    return kws, pos


def _encode_map_pairs(mapping: Mapping[str, Any]) -> tuple[SList, ...]:
    return tuple(
        SList((SAtomStr(str(k), 0, 0), _encode_value(v)), 0, 0)
        for k, v in sorted(mapping.items(), key=lambda kv: str(kv[0]))
    )
