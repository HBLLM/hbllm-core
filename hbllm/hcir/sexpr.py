"""Canonical `.hcir` S-expression codec and BLAKE3 semantic digest (ADR 007).

This module is a lossless serialization/inspection boundary over existing HCIR
structures (`InstructionStream`, `GraphPattern`, `SymbolicExpr`, `FuzzyExpr`,
`HCIRNode` subclasses, `RelationCompositionPolicy`, `HCIREdge`, and seed
bundles).  It does not introduce a second runtime or Lisp evaluator.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.fuzzy import (
    FuzzyExpr,
    RelationCompositionPolicy,
)
from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.nodes import (
    AdaptiveMembershipNode,
    ConceptNode,
    ConstructionNode,
    HCIRNode,
    LearnedRuleNode,
    ProcedureNode,
    SkillNode,
)
from hbllm.hcir.registers import REGISTER_NAMES
from hbllm.hcir.sexpr_ast import (
    _VAR_RE,
    HCIRParseError,
    SAtomBool,
    SAtomFloat,
    SAtomInt,
    SAtomKw,
    SAtomNil,
    SAtomReg,
    SAtomStr,
    SAtomSym,
    SAtomVar,
    SList,
    SNode,
    _decode_bool,
    _decode_float,
    _decode_int,
    _decode_kv_pairs,
    _decode_str,
    _decode_value,
    _encode_ident,
    _encode_map_pairs,
    _encode_str_token,
    _encode_value,
    _format_float,
    _head_sym,
    _parse_sexpr_nodes,
    _quote_str,
    _split_kw_and_pos,
)
from hbllm.hcir.sexpr_blake3 import _py_blake3_hex as _py_blake3_hex
from hbllm.hcir.sexpr_blake3 import blake3_hex as blake3_hex
from hbllm.hcir.sexpr_digest import canonical_digest, exact_digest, semantic_digest
from hbllm.hcir.sexpr_nodes import (
    _decode_adaptive_membership_node,
    _decode_composition_policy,
    _decode_concept_node,
    _decode_construction_node,
    _decode_edge,
    _decode_generic_node,
    _decode_procedure_node,
    _decode_rule_node,
    _decode_seed_bundle,
    _decode_skill_node,
    _encode_adaptive_membership_node,
    _encode_composition_policy,
    _encode_concept_node,
    _encode_construction_node,
    _encode_edge,
    _encode_generic_node,
    _encode_procedure_node,
    _encode_rule_node,
    _encode_seed_bundle,
    _encode_skill_node,
)
from hbllm.hcir.skills.declarative import SymbolicExpr
from hbllm.hcir.unification import EdgePattern, GraphPattern, NodePattern

__all__ = [
    "HCIRParseError",
    "blake3_hex",
    "canonical_digest",
    "exact_digest",
    "format_hcir",
    "parse_hcir",
    "semantic_digest",
]


# ═══════════════════════════════════════════════════════════════════════════
# Family 2 — GraphPattern Codec
# ═══════════════════════════════════════════════════════════════════════════


def _encode_edge_type_kw(edge_type: str | None) -> SAtomKw:
    if edge_type is None:
        return SAtomKw("any", 0, 0)
    return SAtomKw(edge_type, 0, 0)


def _encode_node_pattern(np: NodePattern) -> SList:
    items: list[SNode] = [SAtomSym("node", 0, 0), _encode_str_token(np.var)]
    if np.node_type is not None:
        items.extend((SAtomKw("type", 0, 0), _encode_ident(np.node_type)))
    if np.id is not None:
        items.extend((SAtomKw("id", 0, 0), SAtomStr(np.id, 0, 0)))
    if np.min_confidence is not None:
        items.extend((SAtomKw("min-confidence", 0, 0), SAtomFloat(float(np.min_confidence), 0, 0)))
    if np.tags:
        items.extend(
            (SAtomKw("tags", 0, 0), SList(tuple(SAtomStr(t, 0, 0) for t in np.tags), 0, 0))
        )
    if np.attributes:
        pairs = tuple(
            SList((SAtomStr(str(k), 0, 0), _encode_value(v)), 0, 0)
            for k, v in sorted(np.attributes.items(), key=lambda kv: str(kv[0]))
        )
        items.append(SList((SAtomSym("attrs", 0, 0), *pairs), 0, 0))
    if np.fuzzy_memberships:
        pairs = tuple(
            SList((SAtomStr(str(k), 0, 0), SAtomFloat(float(v), 0, 0)), 0, 0)
            for k, v in sorted(np.fuzzy_memberships.items(), key=lambda kv: str(kv[0]))
        )
        items.append(SList((SAtomSym("fuzzy", 0, 0), *pairs), 0, 0))
    if np.numeric_tolerances:
        t_items: list[SNode] = [SAtomSym("tolerances", 0, 0)]
        for attr, spec in sorted(np.numeric_tolerances.items(), key=lambda kv: str(kv[0])):
            sp_pairs = tuple(
                SList((SAtomStr(str(sk), 0, 0), SAtomFloat(float(sv), 0, 0)), 0, 0)
                for sk, sv in sorted(spec.items(), key=lambda kv: str(kv[0]))
            )
            t_items.append(SList((SAtomStr(str(attr), 0, 0), *sp_pairs), 0, 0))
        items.append(SList(tuple(t_items), 0, 0))
    return SList(tuple(items), 0, 0)


def _decode_node_pattern(node: SNode) -> NodePattern:
    if not isinstance(node, SList) or _head_sym(node) != "node":
        raise HCIRParseError("Expected (node ...)", line=node.line, col=node.col)
    kws, pos = _split_kw_and_pos(node.items[1:])
    if not pos:
        raise HCIRParseError("(node ...) requires <var> argument", line=node.line, col=node.col)
    var_name = _decode_str(pos[0])
    attrs: dict[str, Any] = {}
    fuzzy_mem: dict[str, float] = {}
    num_tols: dict[str, dict[str, float]] = {}
    for sub in pos[1:]:
        if not isinstance(sub, SList):
            raise HCIRParseError(
                "Expected (attrs ...)/(fuzzy ...)/(tolerances ...)", line=sub.line, col=sub.col
            )
        sh = _head_sym(sub)
        if sh == "attrs":
            attrs.update(_decode_kv_pairs(sub.items[1:]))
        elif sh == "fuzzy":
            for p in sub.items[1:]:
                if not isinstance(p, SList) or len(p.items) != 2:
                    raise HCIRParseError(
                        "Expected (name degree) in (fuzzy ...)", line=p.line, col=p.col
                    )
                fuzzy_mem[_decode_str(p.items[0], allow_reg_var=False)] = _decode_float(p.items[1])
        elif sh == "tolerances":
            for t_entry in sub.items[1:]:
                if not isinstance(t_entry, SList) or len(t_entry.items) < 2:
                    raise HCIRParseError(
                        "Expected (attr (k v) ...) in (tolerances ...)",
                        line=t_entry.line,
                        col=t_entry.col,
                    )
                attr_k = _decode_str(t_entry.items[0], allow_reg_var=False)
                spec_map: dict[str, float] = {}
                for sp in t_entry.items[1:]:
                    if not isinstance(sp, SList) or len(sp.items) != 2:
                        raise HCIRParseError(
                            "Expected (key float) tolerance spec", line=sp.line, col=sp.col
                        )
                    spec_map[_decode_str(sp.items[0], allow_reg_var=False)] = _decode_float(
                        sp.items[1]
                    )
                num_tols[attr_k] = spec_map
        else:
            raise HCIRParseError(f"Unknown node pattern clause '{sh}'", line=sub.line, col=sub.col)
    tags: list[str] = []
    if "tags" in kws:
        tnode = kws["tags"]
        if not isinstance(tnode, SList):
            raise HCIRParseError(":tags expects a list", line=tnode.line, col=tnode.col)
        tags = [_decode_str(t) for t in tnode.items]
    return NodePattern(
        var=var_name,
        node_type=_decode_str(kws["type"]) if "type" in kws else None,
        id=_decode_str(kws["id"]) if "id" in kws else None,
        min_confidence=_decode_float(kws["min-confidence"]) if "min-confidence" in kws else None,
        tags=tags,
        attributes=attrs,
        fuzzy_memberships=fuzzy_mem,
        numeric_tolerances=num_tols,
    )


def _encode_edge_pattern(ep: EdgePattern) -> SList:
    if ep.edge_type is None:
        et_tok: SNode = SAtomKw("any", 0, 0)
    elif ep.edge_type != "any" and re.fullmatch(r"^[A-Za-z_][A-Za-z0-9_-]*$", ep.edge_type):
        et_tok = _encode_edge_type_kw(ep.edge_type)
    else:
        et_tok = SAtomStr(ep.edge_type, 0, 0)
    items: list[SNode] = [
        SAtomSym("edge", 0, 0),
        _encode_str_token(ep.source),
        et_tok,
        _encode_str_token(ep.target),
    ]
    if ep.min_weight is not None:
        items.extend((SAtomKw("min-weight", 0, 0), SAtomFloat(float(ep.min_weight), 0, 0)))
    if ep.min_semantic_degree is not None:
        items.extend(
            (SAtomKw("min-semantic-degree", 0, 0), SAtomFloat(float(ep.min_semantic_degree), 0, 0))
        )
    return SList(tuple(items), 0, 0)


def _decode_edge_pattern(node: SNode) -> EdgePattern:
    if not isinstance(node, SList) or _head_sym(node) != "edge":
        raise HCIRParseError("Expected (edge ...)", line=node.line, col=node.col)
    if len(node.items) < 4:
        raise HCIRParseError(
            "(edge ...) requires <source> <edge-type> <target>", line=node.line, col=node.col
        )
    src = _decode_str(node.items[1])
    et_node = node.items[2]
    if isinstance(et_node, SAtomKw):
        edge_type = None if et_node.name == "any" else et_node.name
    elif isinstance(et_node, SAtomNil):
        edge_type = None
    else:
        edge_type = _decode_str(et_node)
    tgt = _decode_str(node.items[3])
    kws, pos = _split_kw_and_pos(node.items[4:])
    if pos:
        raise HCIRParseError(
            "Unexpected positional argument in (edge ...)", line=pos[0].line, col=pos[0].col
        )
    return EdgePattern(
        source=src,
        edge_type=edge_type,
        target=tgt,
        min_weight=_decode_float(kws["min-weight"]) if "min-weight" in kws else None,
        min_semantic_degree=(
            _decode_float(kws["min-semantic-degree"]) if "min-semantic-degree" in kws else None
        ),
    )


def _encode_graph_pattern(gp: GraphPattern) -> SList:
    items: list[SNode] = [SAtomSym("pattern", 0, 0)]
    if not gp.distinct_nodes:
        items.extend((SAtomKw("distinct-nodes", 0, 0), SAtomBool(False, 0, 0)))
    if gp.nodes:
        items.append(
            SList((SAtomSym("nodes", 0, 0), *(_encode_node_pattern(n) for n in gp.nodes)), 0, 0)
        )
    if gp.edges:
        items.append(
            SList((SAtomSym("edges", 0, 0), *(_encode_edge_pattern(e) for e in gp.edges)), 0, 0)
        )
    if gp.any_of:
        items.append(
            SList(
                (SAtomSym("any-of", 0, 0), *(_encode_graph_pattern(sub) for sub in gp.any_of)),
                0,
                0,
            )
        )
    if gp.none_of:
        items.append(
            SList(
                (SAtomSym("none-of", 0, 0), *(_encode_graph_pattern(sub) for sub in gp.none_of)),
                0,
                0,
            )
        )
    return SList(tuple(items), 0, 0)


def _decode_graph_pattern(node: SNode) -> GraphPattern:
    if not isinstance(node, SList) or _head_sym(node) != "pattern":
        raise HCIRParseError("Expected (pattern ...)", line=node.line, col=node.col)
    kws, pos = _split_kw_and_pos(node.items[1:])
    distinct = _decode_bool(kws["distinct-nodes"]) if "distinct-nodes" in kws else True
    nodes: list[NodePattern] = []
    edges: list[EdgePattern] = []
    any_of: list[GraphPattern] = []
    none_of: list[GraphPattern] = []
    for sub in pos:
        if not isinstance(sub, SList):
            raise HCIRParseError("Expected clause inside (pattern ...)", line=sub.line, col=sub.col)
        sh = _head_sym(sub)
        if sh == "nodes":
            nodes.extend(_decode_node_pattern(c) for c in sub.items[1:])
        elif sh == "edges":
            edges.extend(_decode_edge_pattern(c) for c in sub.items[1:])
        elif sh == "any-of":
            any_of.extend(_decode_graph_pattern(c) for c in sub.items[1:])
        elif sh == "none-of":
            none_of.extend(_decode_graph_pattern(c) for c in sub.items[1:])
        else:
            raise HCIRParseError(f"Unknown pattern clause '{sh}'", line=sub.line, col=sub.col)
    return GraphPattern(
        nodes=nodes,
        edges=edges,
        any_of=any_of,
        none_of=none_of,
        distinct_nodes=distinct,
    )


def _encode_expr_guard(d: Mapping[str, Any], *, mode: Literal["canonical", "exact"]) -> SList:
    raw_se = d["symbolic_expr"]
    se = SymbolicExpr.model_validate(dict(raw_se))
    if mode == "exact" and se.model_dump() != dict(raw_se):
        return SList((SAtomSym("pattern-map", 0, 0), *_encode_map_pairs(d)), 0, 0)
    items: list[SNode] = [SAtomSym("expr-guard", 0, 0), _encode_symbolic_expr(se)]
    if "capabilities" in d:
        caps = d["capabilities"]
        if isinstance(caps, list):
            items.extend(
                (
                    SAtomKw("capabilities", 0, 0),
                    SList(tuple(_encode_value(c) for c in caps), 0, 0),
                )
            )
        else:
            items.extend((SAtomKw("capabilities-val", 0, 0), _encode_value(caps)))
    if "signature" in d:
        items.extend((SAtomKw("signature", 0, 0), _encode_value(d["signature"])))
    extra = {k: v for k, v in d.items() if k not in ("symbolic_expr", "capabilities", "signature")}
    if extra:
        items.extend((SAtomKw("extra", 0, 0), SList(_encode_map_pairs(extra), 0, 0)))
    return SList(tuple(items), 0, 0)


def _decode_expr_guard(node: SList) -> dict[str, Any]:
    kws, pos = _split_kw_and_pos(node.items[1:])
    if len(pos) != 1:
        raise HCIRParseError(
            "(expr-guard ...) requires 1 SymbolicExpr", line=node.line, col=node.col
        )
    out: dict[str, Any] = {"symbolic_expr": _decode_symbolic_expr(pos[0]).model_dump()}
    if "capabilities" in kws:
        cap_node = kws["capabilities"]
        if not isinstance(cap_node, SList):
            raise HCIRParseError(
                ":capabilities expects a list", line=cap_node.line, col=cap_node.col
            )
        out["capabilities"] = [_decode_value(c) for c in cap_node.items]
    elif "capabilities-val" in kws:
        out["capabilities"] = _decode_value(kws["capabilities-val"])
    if "signature" in kws:
        out["signature"] = _decode_value(kws["signature"])
    if "extra" in kws:
        ex = kws["extra"]
        if not isinstance(ex, SList):
            raise HCIRParseError(":extra expects pair list", line=ex.line, col=ex.col)
        out.update(_decode_kv_pairs(ex.items))
    return out


def _is_clean_graph_pattern_dict(d: Mapping[str, Any]) -> bool:
    if not any(k in {"nodes", "edges", "any_of", "none_of", "distinct_nodes"} for k in d):
        return False
    try:
        gp = GraphPattern.model_validate(dict(d))
    except (ValueError, TypeError):
        return False
    return gp.model_dump() == dict(d)


def _encode_pattern_slot(val: Any, *, mode: Literal["canonical", "exact"]) -> SNode:
    if isinstance(val, GraphPattern):
        return _encode_graph_pattern(val)
    if isinstance(val, Mapping):
        if _is_clean_graph_pattern_dict(val):
            return _encode_graph_pattern(GraphPattern.model_validate(dict(val)))
        if mode == "canonical" and any(
            k in {"nodes", "edges", "any_of", "none_of", "distinct_nodes"} for k in val
        ):
            try:
                return _encode_graph_pattern(GraphPattern.model_validate(dict(val)))
            except (ValueError, TypeError):
                pass
        if (
            "symbolic_expr" in val
            and isinstance(val["symbolic_expr"], Mapping)
            and set(val.keys()) <= {"symbolic_expr", "capabilities", "signature"}
        ):
            try:
                return _encode_expr_guard(val, mode=mode)
            except (ValueError, TypeError):
                pass
        if not any(k in {"nodes", "edges", "any_of", "none_of", "distinct_nodes"} for k in val):
            return SList((SAtomSym("pattern-map", 0, 0), *_encode_map_pairs(val)), 0, 0)
        return SList((SAtomSym("raw-pattern", 0, 0), _encode_value(dict(val))), 0, 0)
    return SList((SAtomSym("raw-pattern", 0, 0), _encode_value(val)), 0, 0)


def _decode_pattern_slot(node: SNode) -> Any:
    if isinstance(node, SList) and node.items and isinstance(node.items[0], SAtomSym):
        h = node.items[0].name
        if h == "pattern":
            return _decode_graph_pattern(node).model_dump()
        if h == "pattern-map":
            return _decode_kv_pairs(node.items[1:])
        if h == "expr-guard":
            return _decode_expr_guard(node)
        if h == "raw-pattern":
            if len(node.items) != 2:
                raise HCIRParseError(
                    "(raw-pattern ...) requires 1 value", line=node.line, col=node.col
                )
            return _decode_value(node.items[1])
    return _decode_value(node)


# ═══════════════════════════════════════════════════════════════════════════
# Family 3 — FuzzyExpr & SymbolicExpr Codecs
# ═══════════════════════════════════════════════════════════════════════════


def _encode_fuzzy_expr(fe: FuzzyExpr) -> SList:
    op = fe.op
    a = fe.args
    ch = fe.children

    def _fallback() -> SList:
        items: list[SNode] = [SAtomSym("fuzzy-op", 0, 0), SAtomStr(op, 0, 0)]
        if a:
            items.extend((SAtomKw("args", 0, 0), SList(_encode_map_pairs(a), 0, 0)))
        if ch:
            items.extend(
                (SAtomKw("children", 0, 0), SList(tuple(_encode_fuzzy_expr(c) for c in ch), 0, 0))
            )
        return SList(tuple(items), 0, 0)

    if (
        op == "const"
        and not ch
        and set(a.keys()) == {"value"}
        and isinstance(a["value"], (int, float))
        and not isinstance(a["value"], bool)
    ):
        return SList((SAtomSym("const", 0, 0), SAtomFloat(float(a["value"]), 0, 0)), 0, 0)
    if (
        op == "var"
        and not ch
        and "name" in a
        and isinstance(a["name"], str)
        and set(a.keys()) <= {"name", "default"}
        and (
            "default" not in a
            or (isinstance(a["default"], (int, float)) and not isinstance(a["default"], bool))
        )
    ):
        items: list[SNode] = [SAtomSym("var", 0, 0), SAtomStr(a["name"], 0, 0)]
        if "default" in a:
            items.extend((SAtomKw("default", 0, 0), SAtomFloat(float(a["default"]), 0, 0)))
        return SList(tuple(items), 0, 0)
    if op == "membership" and not ch:
        items = [SAtomSym("membership", 0, 0)]
        slot_map = (
            ("model_id", "model-id", "str"),
            ("var", "var", "str"),
            ("value", "value", "val"),
            ("kernel_family", "kernel", "ident"),
            ("reference_scale_kind", "scale", "ident"),
            ("scale_context", "scale-context", "val"),
        )
        used: set[str] = set()
        for pk, kw_name, kind in slot_map:
            if pk in a:
                used.add(pk)
                val = a[pk]
                if kind == "str" and isinstance(val, str):
                    items.extend((SAtomKw(kw_name, 0, 0), SAtomStr(val, 0, 0)))
                elif kind == "ident" and isinstance(val, str):
                    items.extend((SAtomKw(kw_name, 0, 0), _encode_ident(val)))
                else:
                    items.extend((SAtomKw(kw_name, 0, 0), _encode_value(val)))
        if "parameters" in a and isinstance(a["parameters"], Mapping):
            used.add("parameters")
            items.extend((SAtomKw("params", 0, 0), SList(_encode_map_pairs(a["parameters"]), 0, 0)))
        extra = {k: v for k, v in a.items() if k not in used}
        if extra:
            items.extend((SAtomKw("extra", 0, 0), SList(_encode_map_pairs(extra), 0, 0)))
        return SList(tuple(items), 0, 0)
    if op in ("and", "or") and not a:
        return SList((SAtomSym(op, 0, 0), *(_encode_fuzzy_expr(c) for c in ch)), 0, 0)
    if op == "not" and not a and len(ch) <= 1:
        return SList((SAtomSym("not", 0, 0), *(_encode_fuzzy_expr(c) for c in ch)), 0, 0)
    if op in ("implies", "equiv") and not a and len(ch) == 2:
        return SList(
            (SAtomSym(op, 0, 0), _encode_fuzzy_expr(ch[0]), _encode_fuzzy_expr(ch[1])), 0, 0
        )
    if (
        op == "hedge"
        and len(ch) == 1
        and set(a.keys()) == {"hedge"}
        and isinstance(a["hedge"], str)
    ):
        return SList(
            (SAtomSym("hedge", 0, 0), _encode_ident(a["hedge"]), _encode_fuzzy_expr(ch[0])),
            0,
            0,
        )
    if (
        op == "alpha_cut"
        and len(ch) == 1
        and "alpha" in a
        and isinstance(a["alpha"], (int, float))
        and not isinstance(a["alpha"], bool)
        and set(a.keys()) <= {"alpha", "strict"}
        and ("strict" not in a or isinstance(a["strict"], bool))
    ):
        items = [SAtomSym("alpha-cut", 0, 0), SAtomFloat(float(a["alpha"]), 0, 0)]
        if "strict" in a:
            items.extend((SAtomKw("strict", 0, 0), SAtomBool(bool(a["strict"]), 0, 0)))
        items.append(_encode_fuzzy_expr(ch[0]))
        return SList(tuple(items), 0, 0)
    return _fallback()


def _decode_fuzzy_expr(node: SNode) -> FuzzyExpr:
    if not isinstance(node, SList):
        raise HCIRParseError("Expected FuzzyExpr list form", line=node.line, col=node.col)
    h = _head_sym(node)
    if h == "fuzzy-op":
        kws, pos = _split_kw_and_pos(node.items[1:])
        if len(pos) != 1:
            raise HCIRParseError("(fuzzy-op ...) requires op string", line=node.line, col=node.col)
        op_name = _decode_str(pos[0])
        args: dict[str, Any] = {}
        children: list[FuzzyExpr] = []
        if "args" in kws:
            ak = kws["args"]
            if not isinstance(ak, SList):
                raise HCIRParseError(":args expects pair list", line=ak.line, col=ak.col)
            args = _decode_kv_pairs(ak.items)
        if "children" in kws:
            ck = kws["children"]
            if not isinstance(ck, SList):
                raise HCIRParseError(":children expects list", line=ck.line, col=ck.col)
            children = [_decode_fuzzy_expr(c) for c in ck.items]
        return FuzzyExpr.model_validate(
            {"op": op_name, "args": args, "children": [c.model_dump() for c in children]}
        )
    if h == "const":
        if len(node.items) != 2:
            raise HCIRParseError("(const ...) requires 1 float", line=node.line, col=node.col)
        return FuzzyExpr(op="const", args={"value": _decode_float(node.items[1])})
    if h == "var":
        kws, pos = _split_kw_and_pos(node.items[1:])
        if len(pos) != 1:
            raise HCIRParseError("(var ...) requires 1 name", line=node.line, col=node.col)
        args = {"name": _decode_str(pos[0], allow_sym=True)}
        if "default" in kws:
            args["default"] = _decode_float(kws["default"])
        return FuzzyExpr(op="var", args=args)
    if h == "membership":
        kws, pos = _split_kw_and_pos(node.items[1:])
        if pos:
            raise HCIRParseError(
                "Unexpected positional arg in (membership ...)", line=pos[0].line, col=pos[0].col
            )
        args = {}
        rev = {
            "model-id": "model_id",
            "var": "var",
            "value": "value",
            "kernel": "kernel_family",
            "scale": "reference_scale_kind",
            "scale-context": "scale_context",
        }
        for kw_k, arg_k in rev.items():
            if kw_k in kws:
                args[arg_k] = _decode_value(kws[kw_k])
        if "params" in kws:
            pnode = kws["params"]
            if not isinstance(pnode, SList):
                raise HCIRParseError(":params expects pair list", line=pnode.line, col=pnode.col)
            args["parameters"] = _decode_kv_pairs(pnode.items)
        if "extra" in kws:
            ex = kws["extra"]
            if not isinstance(ex, SList):
                raise HCIRParseError(":extra expects pair list", line=ex.line, col=ex.col)
            args.update(_decode_kv_pairs(ex.items))
        return FuzzyExpr(op="membership", args=args)
    if h == "and":
        return FuzzyExpr(op="and", children=[_decode_fuzzy_expr(c) for c in node.items[1:]])
    if h == "or":
        return FuzzyExpr(op="or", children=[_decode_fuzzy_expr(c) for c in node.items[1:]])
    if h == "not":
        return FuzzyExpr(op="not", children=[_decode_fuzzy_expr(c) for c in node.items[1:]])
    if h in ("implies", "equiv"):
        if len(node.items) != 3:
            raise HCIRParseError(f"({h} ...) requires 2 children", line=node.line, col=node.col)
        bin_children = [_decode_fuzzy_expr(node.items[1]), _decode_fuzzy_expr(node.items[2])]
        if h == "implies":
            return FuzzyExpr(op="implies", children=bin_children)
        return FuzzyExpr(op="equiv", children=bin_children)
    if h == "hedge":
        if len(node.items) != 3:
            raise HCIRParseError("(hedge ...) requires <kind> <expr>", line=node.line, col=node.col)
        return FuzzyExpr(
            op="hedge",
            args={"hedge": _decode_str(node.items[1])},
            children=[_decode_fuzzy_expr(node.items[2])],
        )
    if h == "alpha-cut":
        kws, pos = _split_kw_and_pos(node.items[1:])
        if len(pos) != 2:
            raise HCIRParseError(
                "(alpha-cut ...) requires <alpha> <expr>", line=node.line, col=node.col
            )
        args = {"alpha": _decode_float(pos[0])}
        if "strict" in kws:
            args["strict"] = _decode_bool(kws["strict"])
        return FuzzyExpr(op="alpha_cut", args=args, children=[_decode_fuzzy_expr(pos[1])])
    raise HCIRParseError(f"Unknown FuzzyExpr form '{h}'", line=node.line, col=node.col)


_SEXPR_COMPOUND_HEADS = {"all_of": "all-of", "any_of": "any-of", "not": "not"}
_SEXPR_LEAF_HEADS = {
    "affordance": "affordance",
    "grid_dim": "grid-dim",
    "entity_bbox": "entity-bbox",
    "entity_count": "entity-count",
    "color_dist": "color-dist",
    "cut_set": "cut-set",
    "homogeneous_region": "homogeneous-region",
    "pixel_density": "pixel-density",
    "symmetry": "symmetry",
    "metadata": "metadata",
    "causal_do": "causal-do",
    "fuzzy_expr": "fuzzy-expr",
    "predictive_confidence": "predictive-confidence",
}
_REV_SEXPR_COMPOUND = {v: k for k, v in _SEXPR_COMPOUND_HEADS.items()}
_REV_SEXPR_LEAF = {v: k for k, v in _SEXPR_LEAF_HEADS.items()}

_SEXPR_ARG_TO_KW: dict[str, str] = {
    "exact": "exact",
    "required": "required",
    "forbidden": "forbidden",
    "exact_shape": "exact-shape",
    "min_height": "min-height",
    "max_height": "max-height",
    "min_width": "min-width",
    "max_width": "max-width",
    "min_distinct_colors": "min-distinct-colors",
    "max_distinct_colors": "max-distinct-colors",
    "present_colors": "present-colors",
    "absent_colors": "absent-colors",
    "min_partitions": "min-partitions",
    "key": "key",
    "expected_value": "expected-value",
    "variable": "variable",
    "operator": "operator",
    "profile_id": "profile-id",
    "alpha": "alpha",
    "max_free_energy": "max-free-energy",
    "min_confidence": "min-confidence",
}
_KW_TO_SEXPR_ARG = {v: k for k, v in _SEXPR_ARG_TO_KW.items()}


def _encode_symbolic_expr(se: SymbolicExpr) -> SList:
    if se.op in _SEXPR_COMPOUND_HEADS and not se.args:
        items: list[SNode] = [SAtomSym(_SEXPR_COMPOUND_HEADS[se.op], 0, 0)]
        if se.alu_syscall is not None:
            items.extend((SAtomKw("alu-syscall", 0, 0), SAtomStr(se.alu_syscall, 0, 0)))
        items.extend(_encode_symbolic_expr(c) for c in se.children)
        return SList(tuple(items), 0, 0)

    if se.op in _SEXPR_LEAF_HEADS and not se.children:
        head = _SEXPR_LEAF_HEADS[se.op]
        items = [SAtomSym(head, 0, 0)]
        used: set[str] = set()
        if se.op == "fuzzy_expr":
            if "expr" in se.args and isinstance(se.args["expr"], Mapping):
                try:
                    fe = FuzzyExpr.model_validate(dict(se.args["expr"]))
                except (ValueError, TypeError):
                    fe = None
                if fe is not None and fe.model_dump() == dict(se.args["expr"]):
                    used.add("expr")
                    items.append(_encode_fuzzy_expr(fe))
                else:
                    return _encode_sexpr_fallback(se)
            else:
                return _encode_sexpr_fallback(se)
        if se.alu_syscall is not None:
            items.extend((SAtomKw("alu-syscall", 0, 0), SAtomStr(se.alu_syscall, 0, 0)))
        for k in sorted(se.args.keys()):
            if k in used:
                continue
            val = se.args[k]
            if k in _SEXPR_ARG_TO_KW:
                items.extend((SAtomKw(_SEXPR_ARG_TO_KW[k], 0, 0), _encode_value(val)))
                used.add(k)
        extra = {k: v for k, v in se.args.items() if k not in used}
        if extra:
            items.extend((SAtomKw("extra", 0, 0), SList(_encode_map_pairs(extra), 0, 0)))
        return SList(tuple(items), 0, 0)

    return _encode_sexpr_fallback(se)


def _encode_sexpr_fallback(se: SymbolicExpr) -> SList:
    items: list[SNode] = [
        SAtomSym("sexpr", 0, 0),
        SAtomKw("op", 0, 0),
        SAtomStr(se.op, 0, 0),
    ]
    if se.alu_syscall is not None:
        items.extend((SAtomKw("alu-syscall", 0, 0), SAtomStr(se.alu_syscall, 0, 0)))
    if se.args:
        items.extend((SAtomKw("args", 0, 0), SList(_encode_map_pairs(se.args), 0, 0)))
    if se.children:
        items.extend(
            (
                SAtomKw("children", 0, 0),
                SList(tuple(_encode_symbolic_expr(c) for c in se.children), 0, 0),
            )
        )
    return SList(tuple(items), 0, 0)


def _decode_symbolic_expr(node: SNode) -> SymbolicExpr:
    if not isinstance(node, SList):
        raise HCIRParseError("Expected SymbolicExpr list form", line=node.line, col=node.col)
    h = _head_sym(node)
    if h == "sexpr":
        kws, pos = _split_kw_and_pos(node.items[1:])
        if pos or "op" not in kws:
            raise HCIRParseError("(sexpr ...) requires :op", line=node.line, col=node.col)
        args = {}
        if "args" in kws:
            ak = kws["args"]
            if not isinstance(ak, SList):
                raise HCIRParseError(":args expects pair list", line=ak.line, col=ak.col)
            args = _decode_kv_pairs(ak.items)
        children = []
        if "children" in kws:
            ck = kws["children"]
            if not isinstance(ck, SList):
                raise HCIRParseError(":children expects list", line=ck.line, col=ck.col)
            children = [_decode_symbolic_expr(c) for c in ck.items]
        return SymbolicExpr(
            op=_decode_str(kws["op"]),
            args=args,
            children=children,
            alu_syscall=_decode_str(kws["alu-syscall"]) if "alu-syscall" in kws else None,
        )
    if h in _REV_SEXPR_COMPOUND:
        kws, pos = _split_kw_and_pos(node.items[1:])
        return SymbolicExpr(
            op=_REV_SEXPR_COMPOUND[h],
            children=[_decode_symbolic_expr(c) for c in pos],
            alu_syscall=_decode_str(kws["alu-syscall"]) if "alu-syscall" in kws else None,
        )
    if h in _REV_SEXPR_LEAF:
        op_name = _REV_SEXPR_LEAF[h]
        kws, pos = _split_kw_and_pos(node.items[1:])
        leaf_args: dict[str, Any] = {}
        if op_name == "fuzzy_expr":
            if len(pos) != 1:
                raise HCIRParseError(
                    "(fuzzy-expr ...) requires 1 FuzzyExpr", line=node.line, col=node.col
                )
            leaf_args["expr"] = _decode_fuzzy_expr(pos[0]).model_dump()
        elif pos:
            raise HCIRParseError(
                f"Unexpected positional arg in ({h} ...)", line=pos[0].line, col=pos[0].col
            )
        alu_sys = _decode_str(kws["alu-syscall"]) if "alu-syscall" in kws else None
        for kw_k, kw_v in kws.items():
            if kw_k in ("alu-syscall", "extra"):
                continue
            if kw_k in _KW_TO_SEXPR_ARG:
                leaf_args[_KW_TO_SEXPR_ARG[kw_k]] = _decode_value(kw_v)
            else:
                raise HCIRParseError(
                    f"Unknown keyword :{kw_k} in ({h} ...)", line=kw_v.line, col=kw_v.col
                )
        if "extra" in kws:
            ex = kws["extra"]
            if not isinstance(ex, SList):
                raise HCIRParseError(":extra expects pair list", line=ex.line, col=ex.col)
            leaf_args.update(_decode_kv_pairs(ex.items))
        return SymbolicExpr(op=op_name, args=leaf_args, alu_syscall=alu_sys)
    raise HCIRParseError(f"Unknown SymbolicExpr head '{h}'", line=node.line, col=node.col)


# ═══════════════════════════════════════════════════════════════════════════
# Family 1 — Instruction & InstructionStream Codec
# ═══════════════════════════════════════════════════════════════════════════

_BRANCH_OP_TO_SYM: dict[str, str] = {
    "if_empty": "empty?",
    "if_not_empty": "not-empty?",
    "if_true": "true?",
    "if_false": "false?",
    "if_equals": "eq?",
    "if_not_equals": "neq?",
    "if_lt": "lt?",
    "if_lte": "lte?",
    "if_gt": "gt?",
    "if_gte": "gte?",
    "if_confidence_lt": "confidence-lt?",
    "if_surprise_gt": "surprise-gt?",
    "if_degree_gte": "degree-gte?",
    "if_degree_lt": "degree-lt?",
}
_SYM_TO_BRANCH_OP = {v: k for k, v in _BRANCH_OP_TO_SYM.items()}
_BRANCH_EQ_OPS = frozenset({"if_equals", "if_not_equals"})
_BRANCH_NUM_OPS = frozenset(
    {
        "if_lt",
        "if_lte",
        "if_gt",
        "if_gte",
        "if_confidence_lt",
        "if_surprise_gt",
        "if_degree_gte",
        "if_degree_lt",
    }
)


def _encode_bind_spec(val: Any) -> SNode:
    if isinstance(val, str):
        return _encode_str_token(val)
    return _encode_value(val)


def _decode_bind_spec(node: SNode) -> Any:
    return _decode_value(node)


def _can_encode_clean_probe(params: Mapping[str, Any]) -> bool:
    has_reg = "register" in params
    has_var = "var" in params
    if has_reg and has_var:
        return False
    if has_reg:
        return isinstance(params["register"], str) and params["register"] in REGISTER_NAMES
    if has_var:
        return isinstance(params["var"], str) and bool(_VAR_RE.fullmatch(params["var"]))
    return True


def _encode_branch_when(params: Mapping[str, Any]) -> tuple[SNode | None, set[str]]:
    if "condition" not in params:
        return None, set()
    cond = params["condition"]
    if cond == "unconditional":
        return SAtomSym("always", 0, 0), {"condition"}
    if not isinstance(cond, str) or cond not in _BRANCH_OP_TO_SYM:
        return None, set()
    if not _can_encode_clean_probe(params):
        return None, set()

    sym = _BRANCH_OP_TO_SYM[cond]
    used: set[str] = {"condition"}
    items: list[SNode] = [SAtomSym(sym, 0, 0)]
    if "register" in params:
        items.append(SAtomReg(params["register"], 0, 0))
        used.add("register")
    elif "var" in params:
        items.append(SAtomVar(params["var"], 0, 0))
        used.add("var")

    if cond in _BRANCH_EQ_OPS:
        if "value" not in params:
            return None, set()
        items.append(_encode_value(params["value"]))
        used.add("value")
        return SList(tuple(items), 0, 0), used
    if cond in _BRANCH_NUM_OPS:
        if "threshold" in params and "value" not in params:
            num_key = "threshold"
        elif "value" in params and "threshold" not in params:
            num_key = "value"
        else:
            return None, set()
        num_val = params[num_key]
        if not isinstance(num_val, (int, float)) or isinstance(num_val, bool):
            return None, set()
        items.append(_encode_value(num_val))
        used.add(num_key)
        if num_key == "value":
            items.extend((SAtomKw("key", 0, 0), SAtomSym("value", 0, 0)))
        return SList(tuple(items), 0, 0), used
    return SList(tuple(items), 0, 0), used


def _decode_branch_when(node: SNode) -> dict[str, Any]:
    if isinstance(node, SAtomSym) and node.name == "always":
        return {"condition": "unconditional"}
    if not isinstance(node, SList):
        raise HCIRParseError("Invalid :when clause in (branch ...)", line=node.line, col=node.col)
    sym = _head_sym(node)
    if sym not in _SYM_TO_BRANCH_OP:
        raise HCIRParseError(f"Unknown branch condition '{sym}'", line=node.line, col=node.col)
    cond = _SYM_TO_BRANCH_OP[sym]
    kws, pos = _split_kw_and_pos(node.items[1:])
    out: dict[str, Any] = {"condition": cond}
    if cond in _BRANCH_EQ_OPS:
        if len(pos) == 2:
            _assign_probe(out, pos[0])
            out["value"] = _decode_value(pos[1])
        elif len(pos) == 1:
            out["value"] = _decode_value(pos[0])
        else:
            raise HCIRParseError(
                f"({sym} ...) expects [<probe>] <value>", line=node.line, col=node.col
            )
        return out
    if cond in _BRANCH_NUM_OPS:
        if len(pos) == 2:
            _assign_probe(out, pos[0])
            val = _decode_value(pos[1])
        elif len(pos) == 1:
            val = _decode_value(pos[0])
        else:
            raise HCIRParseError(
                f"({sym} ...) expects [<probe>] <number>", line=node.line, col=node.col
            )
        num_key = _decode_str(kws["key"]) if "key" in kws else "threshold"
        out[num_key] = val
        return out
    if len(pos) == 1:
        _assign_probe(out, pos[0])
    elif len(pos) > 1:
        raise HCIRParseError(f"({sym} ...) takes at most 1 probe", line=node.line, col=node.col)
    return out


def _assign_probe(out: dict[str, Any], probe: SNode) -> None:
    if isinstance(probe, SAtomReg):
        out["register"] = probe.slot
    elif isinstance(probe, SAtomVar):
        out["var"] = probe.name
    else:
        raise HCIRParseError(
            "Branch probe must be $r0..$r7 or ?var", line=probe.line, col=probe.col
        )


_SIMPLE_OPCODE_SLOTS: dict[Opcode, tuple[tuple[str, str], ...]] = {
    Opcode.ASSERT: (
        ("node_data", "node"),
        ("edge_data", "edge"),
        ("author", "author"),
        ("branch_name", "branch"),
        ("bind", "bind"),
    ),
    Opcode.RETRACT: (
        ("node_id", "node-id"),
        ("edge_id", "edge-id"),
        ("author", "author"),
        ("branch_name", "branch"),
        ("bind", "bind"),
    ),
    Opcode.QUERY: (
        ("node_type", "node-type"),
        ("category", "category"),
        ("lifecycle", "lifecycle"),
        ("scope_tenant", "scope-tenant"),
        ("text_contains", "text-contains"),
        ("min_confidence", "min-confidence"),
        ("limit", "limit"),
        ("branch_name", "branch"),
        ("bind", "bind"),
    ),
    Opcode.WAIT: (
        ("event_type", "event-type"),
        ("event", "event"),
        ("condition", "condition"),
        ("timeout_ms", "timeout-ms"),
        ("bind", "bind"),
    ),
    Opcode.FORK: (("branch_name", "branch"), ("bind", "bind")),
    Opcode.MERGE: (("branch_name", "branch"), ("author", "author"), ("bind", "bind")),
    Opcode.ROLLBACK: (
        ("branch_name", "branch"),
        ("target_version", "target-version"),
        ("reason", "reason"),
        ("bind", "bind"),
    ),
}
_REV_SIMPLE_OPCODE_SLOTS: dict[Opcode, dict[str, str]] = {
    op: {kw: pk for pk, kw in pairs} for op, pairs in _SIMPLE_OPCODE_SLOTS.items()
}


def _encode_instruction(ins: Instruction, *, mode: Literal["canonical", "exact"]) -> SList:
    op = ins.opcode
    p = ins.params
    used: set[str] = set()
    items: list[SNode] = [SAtomSym(op.value.lower(), 0, 0)]

    if op == Opcode.EXECUTE:
        if "capability" in p and isinstance(p["capability"], str):
            items.append(_encode_ident(p["capability"]))
            used.add("capability")
        else:
            items.append(SAtomKw("no-capability", 0, 0))
        if "params" in p and isinstance(p["params"], Mapping):
            used.add("params")
            items.extend((SAtomKw("params", 0, 0), SList(_encode_map_pairs(p["params"]), 0, 0)))
        if "branch_name" in p:
            used.add("branch_name")
            items.extend((SAtomKw("branch", 0, 0), _encode_value(p["branch_name"])))
        if "bind" in p:
            used.add("bind")
            items.extend((SAtomKw("bind", 0, 0), _encode_bind_spec(p["bind"])))
    elif op == Opcode.UNIFY:
        if "pattern" in p:
            used.add("pattern")
            items.append(_encode_pattern_slot(p["pattern"], mode=mode))
        else:
            items.append(SAtomKw("no-pattern", 0, 0))
        for pk, kw in (
            ("source", "source"),
            ("fuzzy", "fuzzy"),
            ("profile_id", "profile-id"),
            ("min_degree", "min-degree"),
            ("limit", "limit"),
            ("branch_name", "branch"),
            ("bind", "bind"),
            ("bind_all", "bind-all"),
        ):
            if pk in p:
                used.add(pk)
                val_node = (
                    _encode_bind_spec(p[pk]) if pk in ("bind", "bind_all") else _encode_value(p[pk])
                )
                items.extend((SAtomKw(kw, 0, 0), val_node))
    elif op == Opcode.BRANCH:
        when_node, when_used = _encode_branch_when(p)
        if when_node is not None:
            used.update(when_used)
            items.extend((SAtomKw("when", 0, 0), when_node))
        if "target_label" in p:
            used.add("target_label")
            items.extend((SAtomKw("goto", 0, 0), _encode_value(p["target_label"])))
        if "target_pc" in p:
            used.add("target_pc")
            items.extend((SAtomKw("goto-pc", 0, 0), _encode_value(p["target_pc"])))
    elif op == Opcode.CALL:
        has_id = "skill_id" in p
        has_name = "skill_name" in p
        has_goal = "goal_pattern" in p
        if has_id and not has_name and not has_goal:
            used.add("skill_id")
            items.append(SList((SAtomSym("id", 0, 0), _encode_value(p["skill_id"])), 0, 0))
        elif has_name and not has_id and not has_goal:
            used.add("skill_name")
            items.append(SList((SAtomSym("name", 0, 0), _encode_value(p["skill_name"])), 0, 0))
        elif has_goal and not has_id and not has_name:
            used.add("goal_pattern")
            items.append(
                SList(
                    (SAtomSym("goal", 0, 0), _encode_pattern_slot(p["goal_pattern"], mode=mode)),
                    0,
                    0,
                )
            )
        else:
            items.append(SList((SAtomSym("none", 0, 0),), 0, 0))
        for pk, kw in (
            ("args", "args"),
            ("fuzzy", "fuzzy"),
            ("profile_id", "profile-id"),
            ("min_degree", "min-degree"),
            ("eval_context", "eval-context"),
            ("branch_name", "branch"),
            ("bind", "bind"),
        ):
            if pk in p:
                used.add(pk)
                val_node = _encode_bind_spec(p[pk]) if pk == "bind" else _encode_value(p[pk])
                items.extend((SAtomKw(kw, 0, 0), val_node))
    elif op == Opcode.RETURN:
        if set(p.keys()) == {"yield"} and isinstance(p["yield"], list):
            used.add("yield")
            items.extend(_encode_value(v) for v in p["yield"])
        elif not p:
            items.append(SAtomKw("empty", 0, 0))
        elif set(p.keys()) == {"value"}:
            used.add("value")
            items.extend((SAtomKw("value", 0, 0), _encode_value(p["value"])))
    else:
        for pk, kw in _SIMPLE_OPCODE_SLOTS[op]:
            if pk in p:
                used.add(pk)
                val_node = _encode_bind_spec(p[pk]) if pk == "bind" else _encode_value(p[pk])
                items.extend((SAtomKw(kw, 0, 0), val_node))

    if mode == "exact":
        items.extend((SAtomKw("id", 0, 0), SAtomStr(ins.id, 0, 0)))
    if ins.cost_estimate != 0:
        items.extend((SAtomKw("cost", 0, 0), SAtomInt(ins.cost_estimate, 0, 0)))

    extra = {k: v for k, v in p.items() if k not in used}
    if extra:
        items.extend((SAtomKw("extra", 0, 0), SList(_encode_map_pairs(extra), 0, 0)))

    core = SList(tuple(items), 0, 0)
    if ins.label is not None:
        return SList((SAtomSym("label", 0, 0), _encode_ident(ins.label), core), 0, 0)
    return core


def _decode_instruction(node: SNode) -> Instruction:
    if not isinstance(node, SList):
        raise HCIRParseError("Expected instruction form", line=node.line, col=node.col)
    label: str | None = None
    cur = node
    if _head_sym(cur) == "label":
        if len(cur.items) != 3:
            raise HCIRParseError(
                "(label ...) requires <label> <instruction>", line=cur.line, col=cur.col
            )
        label = _decode_str(cur.items[1], allow_sym=True)
        inner = cur.items[2]
        if not isinstance(inner, SList):
            raise HCIRParseError(
                "Expected instruction inside (label ...)", line=inner.line, col=inner.col
            )
        cur = inner

    head = _head_sym(cur).upper()
    try:
        op = Opcode(head)
    except ValueError as exc:
        raise HCIRParseError(f"Unknown opcode '{head}'", line=cur.line, col=cur.col) from exc

    # Special handling for boolean-flag keywords (:no-capability, :no-pattern, :empty)
    raw_items = list(cur.items[1:])
    flag_kws: set[str] = set()
    cleaned_items: list[SNode] = []
    idx = 0
    while idx < len(raw_items):
        tok = raw_items[idx]
        if isinstance(tok, SAtomKw) and tok.name in ("no-capability", "no-pattern", "empty"):
            flag_kws.add(tok.name)
            idx += 1
        else:
            cleaned_items.append(tok)
            idx += 1

    kws, pos = _split_kw_and_pos(cleaned_items)
    params: dict[str, Any] = {}
    ins_id: str | None = _decode_str(kws["id"]) if "id" in kws else None
    cost = _decode_int(kws["cost"]) if "cost" in kws else 0

    if op == Opcode.EXECUTE:
        if "no-capability" not in flag_kws:
            if not pos:
                raise HCIRParseError(
                    "(execute ...) requires <capability>", line=cur.line, col=cur.col
                )
            params["capability"] = _decode_str(pos[0])
            pos = pos[1:]
        if pos:
            raise HCIRParseError(
                "Unexpected positional argument in (execute ...)", line=pos[0].line, col=pos[0].col
            )
        if "params" in kws:
            pnode = kws["params"]
            if not isinstance(pnode, SList):
                raise HCIRParseError(":params expects pair list", line=pnode.line, col=pnode.col)
            params["params"] = _decode_kv_pairs(pnode.items)
        if "branch" in kws:
            params["branch_name"] = _decode_value(kws["branch"])
        if "bind" in kws:
            params["bind"] = _decode_bind_spec(kws["bind"])
    elif op == Opcode.UNIFY:
        if "no-pattern" not in flag_kws:
            if not pos:
                raise HCIRParseError("(unify ...) requires <pattern>", line=cur.line, col=cur.col)
            params["pattern"] = _decode_pattern_slot(pos[0])
            pos = pos[1:]
        if pos:
            raise HCIRParseError(
                "Unexpected positional arg in (unify ...)", line=pos[0].line, col=pos[0].col
            )
        for kw, pk in (
            ("source", "source"),
            ("fuzzy", "fuzzy"),
            ("profile-id", "profile_id"),
            ("min-degree", "min_degree"),
            ("limit", "limit"),
            ("branch", "branch_name"),
            ("bind", "bind"),
            ("bind-all", "bind_all"),
        ):
            if kw in kws:
                params[pk] = _decode_value(kws[kw])
    elif op == Opcode.BRANCH:
        if pos:
            raise HCIRParseError(
                "Unexpected positional arg in (branch ...)", line=pos[0].line, col=pos[0].col
            )
        if "when" in kws:
            params.update(_decode_branch_when(kws["when"]))
        if "goto" in kws:
            params["target_label"] = _decode_value(kws["goto"])
        if "goto-pc" in kws:
            params["target_pc"] = _decode_value(kws["goto-pc"])
    elif op == Opcode.CALL:
        if not pos or not isinstance(pos[0], SList):
            raise HCIRParseError(
                "(call ...) requires (id ...)/(name ...)/(goal ...)/(none)",
                line=cur.line,
                col=cur.col,
            )
        spec = pos[0]
        if len(pos) > 1:
            raise HCIRParseError(
                "Unexpected positional arg in (call ...)", line=pos[1].line, col=pos[1].col
            )
        sh = _head_sym(spec)
        if sh == "id":
            if len(spec.items) != 2:
                raise HCIRParseError("(id ...) requires 1 arg", line=spec.line, col=spec.col)
            params["skill_id"] = _decode_value(spec.items[1])
        elif sh == "name":
            if len(spec.items) != 2:
                raise HCIRParseError("(name ...) requires 1 arg", line=spec.line, col=spec.col)
            params["skill_name"] = _decode_value(spec.items[1])
        elif sh == "goal":
            if len(spec.items) != 2:
                raise HCIRParseError("(goal ...) requires 1 pattern", line=spec.line, col=spec.col)
            params["goal_pattern"] = _decode_pattern_slot(spec.items[1])
        elif sh != "none":
            raise HCIRParseError(f"Unknown (call ...) target '{sh}'", line=spec.line, col=spec.col)
        for kw, pk in (
            ("args", "args"),
            ("fuzzy", "fuzzy"),
            ("profile-id", "profile_id"),
            ("min-degree", "min_degree"),
            ("eval-context", "eval_context"),
            ("branch", "branch_name"),
            ("bind", "bind"),
        ):
            if kw in kws:
                params[pk] = _decode_value(kws[kw])
    elif op == Opcode.RETURN:
        if "empty" in flag_kws:
            if pos or "value" in kws:
                raise HCIRParseError(
                    "(return :empty) cannot take positional or :value args",
                    line=cur.line,
                    col=cur.col,
                )
        elif "value" in kws:
            if pos:
                raise HCIRParseError(
                    "(return :value ...) cannot take positional args",
                    line=pos[0].line,
                    col=pos[0].col,
                )
            params["value"] = _decode_value(kws["value"])
        elif "extra" not in kws or pos:
            params["yield"] = [_decode_value(v) for v in pos]
    else:
        if pos:
            raise HCIRParseError(
                f"Unexpected positional arg in ({op.value.lower()} ...)",
                line=pos[0].line,
                col=pos[0].col,
            )
        rev = _REV_SIMPLE_OPCODE_SLOTS[op]
        for kw, pk in rev.items():
            if kw in kws:
                params[pk] = _decode_value(kws[kw])

    if "extra" in kws:
        ex = kws["extra"]
        if not isinstance(ex, SList):
            raise HCIRParseError(":extra expects pair list", line=ex.line, col=ex.col)
        params.update(_decode_kv_pairs(ex.items))

    kw_args: dict[str, Any] = {
        "opcode": op,
        "params": params,
        "label": label,
        "cost_estimate": cost,
    }
    if ins_id is not None:
        kw_args["id"] = ins_id
    return Instruction(**kw_args)


def _encode_stream_body(
    stream: InstructionStream, *, head: str = "stream", mode: Literal["canonical", "exact"]
) -> SList:
    items: list[SNode] = [SAtomSym(head, 0, 0)]
    if mode == "exact":
        items.extend((SAtomKw("id", 0, 0), SAtomStr(stream.id, 0, 0)))
    if stream.author:
        items.extend((SAtomKw("author", 0, 0), SAtomStr(stream.author, 0, 0)))
    if stream.description:
        items.extend((SAtomKw("description", 0, 0), SAtomStr(stream.description, 0, 0)))
    items.extend(_encode_instruction(ins, mode=mode) for ins in stream.instructions)
    return SList(tuple(items), 0, 0)


def _decode_stream(node: SList) -> InstructionStream:
    kws, pos = _split_kw_and_pos(node.items[1:])
    kw_args: dict[str, Any] = {
        "instructions": [_decode_instruction(c) for c in pos],
        "author": _decode_str(kws["author"]) if "author" in kws else "",
        "description": _decode_str(kws["description"]) if "description" in kws else "",
    }
    if "id" in kws:
        kw_args["id"] = _decode_str(kws["id"])
    return InstructionStream(**kw_args)


# ═══════════════════════════════════════════════════════════════════════════
# Top-Level Encode / Decode & Deterministic Pretty-Printer
# ═══════════════════════════════════════════════════════════════════════════

_MULTILINE_HEADS: frozenset[str] = frozenset(
    {
        "hcir",
        "seed-bundle",
        "stream",
        "pattern",
        "nodes",
        "edges",
        "any-of",
        "none-of",
        "skill",
        "procedure",
        "rule",
        "construction",
        "concept",
        "adaptive-membership",
        "node-record",
        "composition-policy",
        "edge-def",
        "meta",
        "params",
        "body",
        "compiled-template",
        "concepts",
        "rules",
        "skills",
        "constructions",
        "lexical-rules",
        "slot-constraints",
        "semantic-mapping",
    }
)


def _render_atom(node: SNode) -> str:
    if isinstance(node, SAtomNil):
        return "nil"
    if isinstance(node, SAtomBool):
        return "true" if node.value else "false"
    if isinstance(node, SAtomInt):
        return str(node.value)
    if isinstance(node, SAtomFloat):
        return _format_float(node.value)
    if isinstance(node, SAtomStr):
        return _quote_str(node.value)
    if isinstance(node, SAtomReg):
        return node.slot
    if isinstance(node, SAtomVar):
        return node.name
    if isinstance(node, SAtomKw):
        return f":{node.name}"
    if isinstance(node, SAtomSym):
        return node.name
    raise TypeError(f"Not an atom: {node!r}")


def _can_render_inline(node: SNode) -> bool:
    if not isinstance(node, SList):
        return True
    if (
        node.items
        and isinstance(node.items[0], SAtomSym)
        and node.items[0].name in _MULTILINE_HEADS
    ):
        return False
    return all(
        not isinstance(c, SList)
        or (
            not (
                c.items and isinstance(c.items[0], SAtomSym) and c.items[0].name in _MULTILINE_HEADS
            )
        )
        for c in node.items
    )


def _group_list_entries(items: tuple[SNode, ...]) -> list[list[SNode]]:
    """Group head + keyword pairs or positional child forms cleanly onto lines."""
    if not items:
        return []
    groups: list[list[SNode]] = []
    if isinstance(items[0], SAtomSym):
        header: list[SNode] = [items[0]]
        idx = 1
        # Keep short inline label/name right after head on line 0
        if idx < len(items) and not isinstance(items[idx], (SAtomKw, SList)):
            header.append(items[idx])
            idx += 1
        groups.append(header)
    else:
        idx = 0
    while idx < len(items):
        cur = items[idx]
        if (
            isinstance(cur, SAtomKw)
            and idx + 1 < len(items)
            and not (
                isinstance(items[idx], SAtomKw)
                and cur.name in ("no-capability", "no-pattern", "empty")
            )
        ):
            groups.append([cur, items[idx + 1]])
            idx += 2
        else:
            groups.append([cur])
            idx += 1
    return groups


def _render_snode(node: SNode, indent: int = 0) -> str:
    if not isinstance(node, SList):
        return _render_atom(node)
    if not node.items:
        return "()"
    if _can_render_inline(node):
        flat = "(" + " ".join(_render_snode(c, 0) for c in node.items) + ")"
        if indent + len(flat) <= 88:
            return flat
    groups = _group_list_entries(node.items)
    pad = " " * (indent + 2)
    lines: list[str] = ["(" + " ".join(_render_snode(c, indent) for c in groups[0])]
    for grp in groups[1:]:
        if len(grp) == 2 and isinstance(grp[0], SAtomKw):
            kw_txt = _render_atom(grp[0])
            val_txt = _render_snode(grp[1], indent + 2)
            lines.append(f"{pad}{kw_txt} {val_txt}")
        else:
            lines.append(f"{pad}{_render_snode(grp[0], indent + 2)}")
    lines[-1] += ")"
    return "\n".join(lines)


def _encode_top_level(obj: Any, *, mode: Literal["canonical", "exact"]) -> tuple[str, SList]:
    if isinstance(obj, InstructionStream):
        return "stream", _encode_stream_body(obj, mode=mode)
    if isinstance(obj, GraphPattern):
        return "pattern", _encode_graph_pattern(obj)
    if isinstance(obj, SymbolicExpr):
        return "expr", _encode_symbolic_expr(obj)
    if isinstance(obj, FuzzyExpr):
        return "fuzzy-expr", _encode_fuzzy_expr(obj)
    if isinstance(obj, SkillNode):
        return "skill", _encode_skill_node(obj, mode=mode)
    if isinstance(obj, ProcedureNode):
        return "procedure", _encode_procedure_node(obj, mode=mode)
    if isinstance(obj, LearnedRuleNode):
        return "rule", _encode_rule_node(obj, mode=mode)
    if isinstance(obj, ConstructionNode):
        return "construction", _encode_construction_node(obj, mode=mode)
    if type(obj) is ConceptNode:
        return "concept", _encode_concept_node(obj, mode=mode)
    if isinstance(obj, AdaptiveMembershipNode):
        return "adaptive-membership", _encode_adaptive_membership_node(obj, mode=mode)
    if isinstance(obj, HCIRNode):
        return "node", _encode_generic_node(obj, mode=mode)
    if isinstance(obj, RelationCompositionPolicy):
        return "composition-policy", _encode_composition_policy(obj)
    if isinstance(obj, HCIREdge):
        return "edge", _encode_edge(obj, mode=mode)
    if isinstance(obj, Mapping) and (
        "kind" in obj or any(k in obj for k in ("concepts", "constructions", "skills", "rules"))
    ):
        return "seed-bundle", _encode_seed_bundle(obj, mode=mode)
    raise TypeError(f"Unsupported object type for format_hcir: {type(obj).__name__}")


def format_hcir(
    obj: Any,
    *,
    mode: Literal["canonical", "exact"] = "canonical",
    envelope: bool = True,
) -> str:
    """Serialize an HCIR object into deterministic `.hcir` text."""
    if mode not in ("canonical", "exact"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'canonical' or 'exact'")
    doc_type, payload = _encode_top_level(obj, mode=mode)
    root: SNode = (
        SList(
            (
                SAtomSym("hcir", 0, 0),
                SAtomKw("version", 0, 0),
                SAtomInt(1, 0, 0),
                SAtomKw("type", 0, 0),
                _encode_ident(doc_type),
                payload,
            ),
            0,
            0,
        )
        if envelope
        else payload
    )
    return _render_snode(root, 0) + "\n"


_DOC_TYPE_HEADS: dict[str, set[str]] = {
    "stream": {"stream"},
    "pattern": {"pattern"},
    "expr": {"sexpr", *_REV_SEXPR_COMPOUND.keys(), *_REV_SEXPR_LEAF.keys()},
    "fuzzy-expr": {
        "const",
        "var",
        "membership",
        "and",
        "or",
        "not",
        "implies",
        "equiv",
        "hedge",
        "alpha-cut",
        "fuzzy-op",
    },
    "skill": {"skill"},
    "procedure": {"procedure"},
    "rule": {"rule"},
    "construction": {"construction"},
    "concept": {"concept"},
    "adaptive-membership": {"adaptive-membership"},
    "node": {"node-record"},
    "composition-policy": {"composition-policy"},
    "edge": {"edge-def"},
    "seed-bundle": {"seed-bundle"},
}


def parse_hcir(text: str, *, expected_type: str | None = None) -> Any:
    """Parse canonical or exact `.hcir` text back into the corresponding HCIR object."""
    forms = _parse_sexpr_nodes(text)
    if len(forms) != 1:
        raise HCIRParseError(
            f"Expected exactly 1 top-level .hcir form, got {len(forms)}",
            line=forms[1].line if len(forms) > 1 else 1,
            col=forms[1].col if len(forms) > 1 else 1,
        )
    top = forms[0]
    if not isinstance(top, SList):
        raise HCIRParseError(
            "Top-level .hcir document must be a list form", line=top.line, col=top.col
        )

    doc_type: str | None = expected_type
    payload = top
    if _head_sym(top) == "hcir":
        kws, pos = _split_kw_and_pos(top.items[1:])
        if "version" not in kws or _decode_int(kws["version"]) != 1:
            raise HCIRParseError(
                "Unsupported or missing (hcir :version 1 ...)", line=top.line, col=top.col
            )
        if "type" not in kws or len(pos) != 1 or not isinstance(pos[0], SList):
            raise HCIRParseError(
                "(hcir ...) requires :type <doc-type> and 1 payload form",
                line=top.line,
                col=top.col,
            )
        env_type = _decode_str(kws["type"])
        if doc_type is not None and env_type != doc_type:
            raise HCIRParseError(
                f"Expected :type {doc_type!r}, got {env_type!r}",
                line=kws["type"].line,
                col=kws["type"].col,
            )
        doc_type = env_type
        payload = pos[0]

    head = _head_sym(payload)
    if doc_type is not None:
        allowed_heads = _DOC_TYPE_HEADS.get(doc_type)
        if allowed_heads is None:
            raise HCIRParseError(
                f"Unsupported document :type {doc_type!r}", line=payload.line, col=payload.col
            )
        if head not in allowed_heads:
            raise HCIRParseError(
                f"Payload head '{head}' does not match :type {doc_type!r}",
                line=payload.line,
                col=payload.col,
            )

    if doc_type == "fuzzy-expr" or head in {
        "const",
        "var",
        "membership",
        "and",
        "or",
        "implies",
        "equiv",
        "hedge",
        "alpha-cut",
        "fuzzy-op",
    }:
        return _decode_fuzzy_expr(payload)
    if doc_type == "expr" or head in {
        "sexpr",
        *_REV_SEXPR_COMPOUND.keys(),
        *_REV_SEXPR_LEAF.keys(),
    }:
        return _decode_symbolic_expr(payload)
    if head == "stream":
        return _decode_stream(payload)
    if head == "pattern":
        return _decode_graph_pattern(payload)
    if head == "skill":
        return _decode_skill_node(payload)
    if head == "procedure":
        return _decode_procedure_node(payload)
    if head == "rule":
        return _decode_rule_node(payload)
    if head == "construction":
        return _decode_construction_node(payload)
    if head == "concept":
        return _decode_concept_node(payload)
    if head == "adaptive-membership":
        return _decode_adaptive_membership_node(payload)
    if head == "node-record":
        return _decode_generic_node(payload)
    if head == "composition-policy":
        return _decode_composition_policy(payload)
    if head == "edge-def":
        return _decode_edge(payload)
    if head == "seed-bundle":
        return _decode_seed_bundle(payload)
    raise HCIRParseError(f"Unknown top-level form '{head}'", line=payload.line, col=payload.col)
