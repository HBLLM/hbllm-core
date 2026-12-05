"""Family 4 S-expression codecs for HCIR nodes, composition policies, edges, and seed bundles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

from hbllm.hcir.bytecode import Instruction, InstructionStream
from hbllm.hcir.fuzzy import RelationCompositionPolicy, RelationCompositionRule
from hbllm.hcir.graph import HCIREdge, HCIREdgeType
from hbllm.hcir.nodes import (
    NODE_TYPE_REGISTRY,
    AdaptiveMembershipNode,
    ConceptNode,
    ConstructionNode,
    HCIRNode,
    HCIRNodeType,
    LearnedRuleNode,
    ProcedureNode,
    SkillNode,
)
from hbllm.hcir.sexpr_ast import (
    HCIRParseError,
    SAtomBool,
    SAtomFloat,
    SAtomInt,
    SAtomKw,
    SAtomNil,
    SAtomStr,
    SAtomSym,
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
    _encode_value,
    _head_sym,
    _split_kw_and_pos,
)


def _codecs() -> Any:
    from hbllm.hcir import sexpr

    return sexpr


# ═══════════════════════════════════════════════════════════════════════════
# Family 4 — Cognitive Nodes, Policies, Edges & Seed Bundles
# ═══════════════════════════════════════════════════════════════════════════

_META_BASE_KEYS = frozenset(
    {
        "id",
        "node_type",
        "category",
        "lifecycle",
        "provenance",
        "uncertainty",
        "attention",
        "scope",
        "tags",
        "properties",
        "confidence",
    }
)


def _encode_meta(
    node: HCIRNode,
    *,
    mode: Literal["canonical", "exact"],
    extra_fields: Mapping[str, Any] | None = None,
) -> SList | None:
    if mode == "exact":
        dumped = node.model_dump(mode="json")
        clauses: list[SNode] = [
            SAtomSym("meta", 0, 0),
            SList((SAtomSym("id", 0, 0), SAtomStr(str(dumped["id"]), 0, 0)), 0, 0),
            SList((SAtomSym("category", 0, 0), _encode_ident(str(dumped["category"]))), 0, 0),
            SList((SAtomSym("lifecycle", 0, 0), _encode_ident(str(dumped["lifecycle"]))), 0, 0),
            SList((SAtomSym("provenance", 0, 0), _encode_value(dumped["provenance"])), 0, 0),
            SList((SAtomSym("uncertainty", 0, 0), _encode_value(dumped["uncertainty"])), 0, 0),
            SList((SAtomSym("attention", 0, 0), _encode_value(dumped["attention"])), 0, 0),
            SList((SAtomSym("scope", 0, 0), _encode_value(dumped["scope"])), 0, 0),
        ]
        if dumped.get("tags"):
            clauses.append(
                SList((SAtomSym("tags", 0, 0), *(SAtomStr(t, 0, 0) for t in dumped["tags"])), 0, 0)
            )
        if dumped.get("properties"):
            clauses.append(
                SList((SAtomSym("properties", 0, 0), _encode_value(dumped["properties"])), 0, 0)
            )
        if dumped.get("confidence") is not None:
            clauses.append(
                SList(
                    (SAtomSym("confidence", 0, 0), SAtomFloat(float(dumped["confidence"]), 0, 0)),
                    0,
                    0,
                )
            )
        if extra_fields:
            clauses.append(
                SList((SAtomSym("extra-fields", 0, 0), _encode_value(dict(extra_fields))), 0, 0)
            )
        return SList(tuple(clauses), 0, 0)

    clauses = [SAtomSym("meta", 0, 0)]
    if node.tags:
        clauses.append(
            SList((SAtomSym("tags", 0, 0), *(SAtomStr(t, 0, 0) for t in node.tags)), 0, 0)
        )
    if node.properties:
        clauses.append(SList((SAtomSym("properties", 0, 0), _encode_value(node.properties)), 0, 0))
    if node.confidence is not None and not isinstance(node, (LearnedRuleNode, ConceptNode)):
        clauses.append(
            SList((SAtomSym("confidence", 0, 0), SAtomFloat(float(node.confidence), 0, 0)), 0, 0)
        )
    return SList(tuple(clauses), 0, 0) if len(clauses) > 1 else None


def _decode_meta(node: SList) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in node.items[1:]:
        if not isinstance(item, SList) or not item.items:
            raise HCIRParseError("Invalid clause in (meta ...)", line=item.line, col=item.col)
        h = _head_sym(item)
        if h in ("id", "category", "lifecycle"):
            out[h] = _decode_str(item.items[1])
        elif h in ("provenance", "uncertainty", "attention", "scope", "properties"):
            out[h] = _decode_value(item.items[1])
        elif h == "tags":
            out["tags"] = [_decode_str(t) for t in item.items[1:]]
        elif h == "confidence":
            out["confidence"] = _decode_float(item.items[1])
        elif h == "extra-fields":
            ef = _decode_value(item.items[1])
            if isinstance(ef, Mapping):
                out.update(ef)
        else:
            raise HCIRParseError(f"Unknown (meta ...) clause '{h}'", line=item.line, col=item.col)
    return out


def _encode_params_clause(parameters: Sequence[Mapping[str, Any]]) -> SList:
    p_nodes: list[SNode] = []
    for p in parameters:
        pname = str(p.get("name", ""))
        p_items: list[SNode] = [SAtomSym("param", 0, 0), SAtomStr(pname, 0, 0)]
        used = {"name"}
        for pk, kw in (
            ("required", "required"),
            ("default", "default"),
            ("node_type", "node-type"),
            ("role", "role"),
        ):
            if pk in p:
                used.add(pk)
                p_items.extend((SAtomKw(kw, 0, 0), _encode_value(p[pk])))
        extra = {k: v for k, v in p.items() if k not in used}
        if extra:
            p_items.extend((SAtomKw("extra", 0, 0), SList(_encode_map_pairs(extra), 0, 0)))
        p_nodes.append(SList(tuple(p_items), 0, 0))
    return SList((SAtomSym("params", 0, 0), *p_nodes), 0, 0)


def _decode_params_clause(node: SList) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in node.items[1:]:
        if not isinstance(item, SList) or _head_sym(item) != "param":
            raise HCIRParseError(
                "Expected (param ...) in (params ...)", line=item.line, col=item.col
            )
        kws, pos = _split_kw_and_pos(item.items[1:])
        if len(pos) != 1:
            raise HCIRParseError("(param ...) requires <name>", line=item.line, col=item.col)
        entry: dict[str, Any] = {"name": _decode_str(pos[0])}
        for kw, pk in (
            ("required", "required"),
            ("default", "default"),
            ("node-type", "node_type"),
            ("role", "role"),
        ):
            if kw in kws:
                entry[pk] = _decode_value(kws[kw])
        if "extra" in kws:
            ex = kws["extra"]
            if not isinstance(ex, SList):
                raise HCIRParseError(":extra expects pair list", line=ex.line, col=ex.col)
            entry.update(_decode_kv_pairs(ex.items))
        out.append(entry)
    return out


def _encode_homoiconic_clauses(node: Any, *, mode: Literal["canonical", "exact"]) -> list[SNode]:
    clauses: list[SNode] = []
    if node.parameters:
        clauses.append(_encode_params_clause(node.parameters))
    if node.precondition_pattern is not None:
        clauses.append(
            SList(
                (
                    SAtomSym("precondition", 0, 0),
                    _codecs()._encode_pattern_slot(node.precondition_pattern, mode=mode),
                ),
                0,
                0,
            )
        )
    if node.postcondition_pattern is not None:
        clauses.append(
            SList(
                (
                    SAtomSym("postcondition", 0, 0),
                    _codecs()._encode_pattern_slot(node.postcondition_pattern, mode=mode),
                ),
                0,
                0,
            )
        )
    if mode == "exact" or node.alpha_success != 1.0 or node.beta_failure != 1.0:
        rel_items: list[SNode] = [
            SAtomSym("reliability", 0, 0),
            SAtomKw("alpha", 0, 0),
            SAtomFloat(float(node.alpha_success), 0, 0),
            SAtomKw("beta", 0, 0),
            SAtomFloat(float(node.beta_failure), 0, 0),
        ]
        if isinstance(node, SkillNode) and mode == "exact":
            rel_items.extend(
                (
                    SAtomKw("success-rate", 0, 0),
                    SAtomFloat(float(node.success_rate), 0, 0),
                    SAtomKw("invocations", 0, 0),
                    SAtomInt(int(node.invocation_count), 0, 0),
                )
            )
        clauses.append(SList(tuple(rel_items), 0, 0))
    if node.bytecode_stream is not None:
        raw_stream = node.bytecode_stream
        stream = InstructionStream.model_validate(raw_stream)
        if mode == "exact" and stream.model_dump() != dict(raw_stream):
            clauses.append(
                SList((SAtomSym("body-raw", 0, 0), _encode_value(dict(raw_stream))), 0, 0)
            )
        else:
            clauses.append(_codecs()._encode_stream_body(stream, head="body", mode=mode))
    return clauses


def _apply_homoiconic_clause(sh: str, item: SList, fields: dict[str, Any]) -> bool:
    if sh == "params":
        fields["parameters"] = _decode_params_clause(item)
        return True
    if sh == "precondition":
        if len(item.items) != 2:
            raise HCIRParseError(
                "(precondition ...) requires 1 pattern", line=item.line, col=item.col
            )
        fields["precondition_pattern"] = _codecs()._decode_pattern_slot(item.items[1])
        return True
    if sh == "postcondition":
        if len(item.items) != 2:
            raise HCIRParseError(
                "(postcondition ...) requires 1 pattern", line=item.line, col=item.col
            )
        fields["postcondition_pattern"] = _codecs()._decode_pattern_slot(item.items[1])
        return True
    if sh == "reliability":
        kws, pos = _split_kw_and_pos(item.items[1:])
        if pos:
            raise HCIRParseError(
                "Unexpected positional arg in (reliability ...)", line=pos[0].line, col=pos[0].col
            )
        if "alpha" in kws:
            fields["alpha_success"] = _decode_float(kws["alpha"])
        if "beta" in kws:
            fields["beta_failure"] = _decode_float(kws["beta"])
        if "success-rate" in kws:
            fields["success_rate"] = _decode_float(kws["success-rate"])
        if "invocations" in kws:
            fields["invocation_count"] = _decode_int(kws["invocations"])
        return True
    if sh == "body":
        fields["bytecode_stream"] = _codecs()._decode_stream(item).model_dump()
        return True
    if sh == "body-raw":
        if len(item.items) != 2:
            raise HCIRParseError("(body-raw ...) requires 1 map", line=item.line, col=item.col)
        fields["bytecode_stream"] = _decode_value(item.items[1])
        return True
    return False


def _encode_skill_node(node: SkillNode, *, mode: Literal["canonical", "exact"]) -> SList:
    items: list[SNode] = [SAtomSym("skill", 0, 0), SAtomStr(node.skill_name, 0, 0)]
    if mode == "canonical" and node.id:
        items.extend((SAtomKw("id", 0, 0), SAtomStr(node.id, 0, 0)))
    if node.description:
        items.extend((SAtomKw("description", 0, 0), SAtomStr(node.description, 0, 0)))
    if node.preconditions:
        items.append(
            SList(
                (SAtomSym("preconditions", 0, 0), *(SAtomStr(s, 0, 0) for s in node.preconditions)),
                0,
                0,
            )
        )
    if node.postconditions:
        items.append(
            SList(
                (
                    SAtomSym("postconditions", 0, 0),
                    *(SAtomStr(s, 0, 0) for s in node.postconditions),
                ),
                0,
                0,
            )
        )
    items.extend(_encode_homoiconic_clauses(node, mode=mode))
    extra = {"name": node.name} if mode == "exact" and node.name != node.skill_name else None
    if (meta := _encode_meta(node, mode=mode, extra_fields=extra)) is not None:
        items.append(meta)
    return SList(tuple(items), 0, 0)


def _decode_skill_node(node: SList) -> SkillNode:
    kws, pos = _split_kw_and_pos(node.items[1:])
    if not pos:
        raise HCIRParseError("(skill ...) requires <skill_name>", line=node.line, col=node.col)
    fields: dict[str, Any] = {"skill_name": _decode_str(pos[0])}
    if "id" in kws:
        fields["id"] = _decode_str(kws["id"])
    if "description" in kws:
        fields["description"] = _decode_str(kws["description"])
    for sub in pos[1:]:
        if not isinstance(sub, SList):
            raise HCIRParseError("Expected clause inside (skill ...)", line=sub.line, col=sub.col)
        sh = _head_sym(sub)
        if sh == "preconditions":
            fields["preconditions"] = [_decode_str(s) for s in sub.items[1:]]
        elif sh == "postconditions":
            fields["postconditions"] = [_decode_str(s) for s in sub.items[1:]]
        elif _apply_homoiconic_clause(sh, sub, fields):
            continue
        elif sh == "meta":
            fields.update(_decode_meta(sub))
        else:
            raise HCIRParseError(f"Unknown (skill ...) clause '{sh}'", line=sub.line, col=sub.col)
    return SkillNode.model_validate(fields)


def _encode_procedure_node(node: ProcedureNode, *, mode: Literal["canonical", "exact"]) -> SList:
    items: list[SNode] = [SAtomSym("procedure", 0, 0), SAtomStr(node.procedure_name, 0, 0)]
    if mode == "canonical" and node.id:
        items.extend((SAtomKw("id", 0, 0), SAtomStr(node.id, 0, 0)))
    if node.description:
        items.extend((SAtomKw("description", 0, 0), SAtomStr(node.description, 0, 0)))
    if node.is_atomic:
        items.extend((SAtomKw("atomic", 0, 0), SAtomBool(True, 0, 0)))
    if node.steps:
        items.append(
            SList((SAtomSym("steps", 0, 0), *(SAtomStr(s, 0, 0) for s in node.steps)), 0, 0)
        )
    items.extend(_encode_homoiconic_clauses(node, mode=mode))
    extra = {"name": node.name} if mode == "exact" and node.name != node.procedure_name else None
    if (meta := _encode_meta(node, mode=mode, extra_fields=extra)) is not None:
        items.append(meta)
    return SList(tuple(items), 0, 0)


def _decode_procedure_node(node: SList) -> ProcedureNode:
    kws, pos = _split_kw_and_pos(node.items[1:])
    if not pos:
        raise HCIRParseError(
            "(procedure ...) requires <procedure_name>", line=node.line, col=node.col
        )
    fields: dict[str, Any] = {"procedure_name": _decode_str(pos[0])}
    if "id" in kws:
        fields["id"] = _decode_str(kws["id"])
    if "description" in kws:
        fields["description"] = _decode_str(kws["description"])
    if "atomic" in kws:
        fields["is_atomic"] = _decode_bool(kws["atomic"])
    for sub in pos[1:]:
        if not isinstance(sub, SList):
            raise HCIRParseError(
                "Expected clause inside (procedure ...)", line=sub.line, col=sub.col
            )
        sh = _head_sym(sub)
        if sh == "steps":
            fields["steps"] = [_decode_str(s) for s in sub.items[1:]]
        elif _apply_homoiconic_clause(sh, sub, fields):
            continue
        elif sh == "meta":
            fields.update(_decode_meta(sub))
        else:
            raise HCIRParseError(
                f"Unknown (procedure ...) clause '{sh}'", line=sub.line, col=sub.col
            )
    return ProcedureNode.model_validate(fields)


def _encode_rule_node(node: LearnedRuleNode, *, mode: Literal["canonical", "exact"]) -> SList:
    items: list[SNode] = [
        SAtomSym("rule", 0, 0),
        SAtomStr(node.id, 0, 0),
        SAtomKw("condition", 0, 0),
        SAtomStr(node.condition, 0, 0),
        SAtomKw("prediction", 0, 0),
        SAtomStr(node.prediction, 0, 0),
    ]
    if node.domain:
        items.extend((SAtomKw("domain", 0, 0), SAtomStr(node.domain, 0, 0)))
    if mode == "exact" or node.confidence != 0.5:
        items.extend((SAtomKw("confidence", 0, 0), SAtomFloat(float(node.confidence), 0, 0)))
    if mode == "exact" or node.source_error_count != 0:
        items.extend(
            (SAtomKw("source-error-count", 0, 0), SAtomInt(int(node.source_error_count), 0, 0))
        )
    if node.applies_to_types:
        items.append(
            SList(
                (SAtomSym("applies-to", 0, 0), *(SAtomStr(t, 0, 0) for t in node.applies_to_types)),
                0,
                0,
            )
        )
    items.extend(_encode_homoiconic_clauses(node, mode=mode))
    if (meta := _encode_meta(node, mode=mode)) is not None:
        items.append(meta)
    return SList(tuple(items), 0, 0)


def _decode_rule_node(node: SList) -> LearnedRuleNode:
    kws, pos = _split_kw_and_pos(node.items[1:])
    if not pos:
        raise HCIRParseError("(rule ...) requires <id>", line=node.line, col=node.col)
    fields: dict[str, Any] = {"id": _decode_str(pos[0])}
    for kw, pk in (("condition", "condition"), ("prediction", "prediction"), ("domain", "domain")):
        if kw in kws:
            fields[pk] = _decode_str(kws[kw])
    if "confidence" in kws:
        fields["confidence"] = _decode_float(kws["confidence"])
    if "source-error-count" in kws:
        fields["source_error_count"] = _decode_int(kws["source-error-count"])
    for sub in pos[1:]:
        if not isinstance(sub, SList):
            raise HCIRParseError("Expected clause inside (rule ...)", line=sub.line, col=sub.col)
        sh = _head_sym(sub)
        if sh == "applies-to":
            fields["applies_to_types"] = [_decode_str(s) for s in sub.items[1:]]
        elif _apply_homoiconic_clause(sh, sub, fields):
            continue
        elif sh == "meta":
            fields.update(_decode_meta(sub))
        else:
            raise HCIRParseError(f"Unknown (rule ...) clause '{sh}'", line=sub.line, col=sub.col)
    return LearnedRuleNode.model_validate(fields)


def _encode_construction_node(
    node: ConstructionNode, *, mode: Literal["canonical", "exact"]
) -> SList:
    items: list[SNode] = [SAtomSym("construction", 0, 0), SAtomStr(node.construction_name, 0, 0)]
    if mode == "canonical" and node.id:
        items.extend((SAtomKw("id", 0, 0), SAtomStr(node.id, 0, 0)))
    items.extend(
        (
            SAtomKw("language", 0, 0),
            SAtomStr(node.language, 0, 0),
            SAtomKw("intent-type", 0, 0),
            SAtomStr(node.intent_type, 0, 0),
            SAtomKw("template", 0, 0),
            SAtomStr(node.syntactic_template, 0, 0),
        )
    )
    if node.trigger_tokens:
        items.append(
            SList(
                (SAtomSym("triggers", 0, 0), *(SAtomStr(t, 0, 0) for t in node.trigger_tokens)),
                0,
                0,
            )
        )
    if node.slot_constraints:
        items.append(
            SList(
                (SAtomSym("slot-constraints", 0, 0), *_encode_map_pairs(node.slot_constraints)),
                0,
                0,
            )
        )
    if node.semantic_mapping:
        items.append(
            SList(
                (SAtomSym("semantic-mapping", 0, 0), *_encode_map_pairs(node.semantic_mapping)),
                0,
                0,
            )
        )
    if node.compiled_hcir_template:
        tpl_ins: list[SNode] = []
        raw_fallback = False
        for raw_i in node.compiled_hcir_template:
            try:
                ins = Instruction.model_validate(dict(raw_i))
            except (ValueError, TypeError):
                raw_fallback = True
                break
            if mode == "exact" and ins.model_dump() != dict(raw_i):
                raw_fallback = True
                break
            tpl_ins.append(_codecs()._encode_instruction(ins, mode=mode))
        if raw_fallback:
            items.append(
                SList(
                    (
                        SAtomSym("compiled-template-raw", 0, 0),
                        _encode_value(node.compiled_hcir_template),
                    ),
                    0,
                    0,
                )
            )
        else:
            items.append(SList((SAtomSym("compiled-template", 0, 0), *tpl_ins), 0, 0))
    items.extend(_encode_homoiconic_clauses(node, mode=mode))
    extra = {"name": node.name} if mode == "exact" and node.name != node.construction_name else None
    if (meta := _encode_meta(node, mode=mode, extra_fields=extra)) is not None:
        items.append(meta)
    return SList(tuple(items), 0, 0)


def _decode_construction_node(node: SList) -> ConstructionNode:
    kws, pos = _split_kw_and_pos(node.items[1:])
    if not pos:
        raise HCIRParseError(
            "(construction ...) requires <construction_name>", line=node.line, col=node.col
        )
    fields: dict[str, Any] = {"construction_name": _decode_str(pos[0])}
    if "id" in kws:
        fields["id"] = _decode_str(kws["id"])
    if "language" in kws:
        fields["language"] = _decode_str(kws["language"])
    if "intent-type" in kws:
        fields["intent_type"] = _decode_str(kws["intent-type"])
    if "template" in kws:
        fields["syntactic_template"] = _decode_str(kws["template"])
    for sub in pos[1:]:
        if not isinstance(sub, SList):
            raise HCIRParseError(
                "Expected clause inside (construction ...)", line=sub.line, col=sub.col
            )
        sh = _head_sym(sub)
        if sh == "triggers":
            fields["trigger_tokens"] = [_decode_str(s) for s in sub.items[1:]]
        elif sh == "slot-constraints":
            fields["slot_constraints"] = _decode_kv_pairs(sub.items[1:])
        elif sh == "semantic-mapping":
            fields["semantic_mapping"] = _decode_kv_pairs(sub.items[1:])
        elif sh == "compiled-template":
            fields["compiled_hcir_template"] = [
                _codecs()._decode_instruction(c).model_dump() for c in sub.items[1:]
            ]
        elif sh == "compiled-template-raw":
            if len(sub.items) != 2:
                raise HCIRParseError(
                    "(compiled-template-raw ...) requires 1 list", line=sub.line, col=sub.col
                )
            fields["compiled_hcir_template"] = _decode_value(sub.items[1])
        elif _apply_homoiconic_clause(sh, sub, fields):
            continue
        elif sh == "meta":
            fields.update(_decode_meta(sub))
        else:
            raise HCIRParseError(
                f"Unknown (construction ...) clause '{sh}'", line=sub.line, col=sub.col
            )
    return ConstructionNode.model_validate(fields)


def _encode_concept_node(node: ConceptNode, *, mode: Literal["canonical", "exact"]) -> SList:
    items: list[SNode] = [
        SAtomSym("concept", 0, 0),
        SAtomStr(node.id, 0, 0),
        SAtomKw("label", 0, 0),
        SAtomStr(node.label, 0, 0),
    ]
    if node.domain:
        items.extend((SAtomKw("domain", 0, 0), SAtomStr(node.domain, 0, 0)))
    if node.definition:
        items.extend((SAtomKw("definition", 0, 0), SAtomStr(node.definition, 0, 0)))
    if node.confidence is not None and mode == "canonical":
        items.extend((SAtomKw("confidence", 0, 0), SAtomFloat(float(node.confidence), 0, 0)))
    if (meta := _encode_meta(node, mode=mode)) is not None:
        items.append(meta)
    return SList(tuple(items), 0, 0)


def _decode_concept_node(node: SList) -> ConceptNode:
    kws, pos = _split_kw_and_pos(node.items[1:])
    if not pos:
        raise HCIRParseError("(concept ...) requires <id>", line=node.line, col=node.col)
    fields: dict[str, Any] = {"id": _decode_str(pos[0])}
    for kw, pk in (("label", "label"), ("domain", "domain"), ("definition", "definition")):
        if kw in kws:
            fields[pk] = _decode_str(kws[kw])
    if "confidence" in kws:
        fields["confidence"] = _decode_float(kws["confidence"])
    for sub in pos[1:]:
        if not isinstance(sub, SList) or _head_sym(sub) != "meta":
            raise HCIRParseError("Unexpected clause in (concept ...)", line=sub.line, col=sub.col)
        fields.update(_decode_meta(sub))
    return ConceptNode.model_validate(fields)


def _encode_adaptive_membership_node(
    node: AdaptiveMembershipNode, *, mode: Literal["canonical", "exact"]
) -> SList:
    items: list[SNode] = [
        SAtomSym("adaptive-membership", 0, 0),
        SAtomStr(node.id, 0, 0),
        SAtomKw("model-id", 0, 0),
        SAtomStr(node.model_id, 0, 0),
        SAtomKw("target-id", 0, 0),
        SAtomStr(node.target_id, 0, 0),
    ]
    if mode == "exact" or node.contextual_scope != "default":
        items.extend((SAtomKw("contextual-scope", 0, 0), SAtomStr(node.contextual_scope, 0, 0)))
    items.extend(
        (
            SAtomKw("kernel", 0, 0),
            _encode_ident(node.kernel_family),
            SAtomKw("scale", 0, 0),
            _encode_ident(node.reference_scale_kind),
        )
    )
    if mode == "exact" or node.sample_count != 0:
        items.extend((SAtomKw("sample-count", 0, 0), SAtomInt(int(node.sample_count), 0, 0)))
    if mode == "exact" or node.version != 1:
        items.extend((SAtomKw("version", 0, 0), SAtomInt(int(node.version), 0, 0)))
    if node.parent_version is not None:
        items.extend((SAtomKw("parent-version", 0, 0), SAtomInt(int(node.parent_version), 0, 0)))
    if node.parent_hash is not None:
        items.extend((SAtomKw("parent-hash", 0, 0), SAtomStr(node.parent_hash, 0, 0)))
    if node.learned_parameters:
        items.append(
            SList(
                (SAtomSym("learned-params", 0, 0), *_encode_map_pairs(node.learned_parameters)),
                0,
                0,
            )
        )
    if node.version_snapshots:
        snap_items = tuple(
            SList((SAtomStr(str(ver), 0, 0), SList(_encode_map_pairs(pm), 0, 0)), 0, 0)
            for ver, pm in sorted(node.version_snapshots.items(), key=lambda kv: str(kv[0]))
        )
        items.append(SList((SAtomSym("version-snapshots", 0, 0), *snap_items), 0, 0))
    if (meta := _encode_meta(node, mode=mode)) is not None:
        items.append(meta)
    return SList(tuple(items), 0, 0)


def _decode_adaptive_membership_node(node: SList) -> AdaptiveMembershipNode:
    kws, pos = _split_kw_and_pos(node.items[1:])
    if not pos:
        raise HCIRParseError(
            "(adaptive-membership ...) requires <id>", line=node.line, col=node.col
        )
    fields: dict[str, Any] = {"id": _decode_str(pos[0])}
    for kw, pk in (
        ("model-id", "model_id"),
        ("target-id", "target_id"),
        ("contextual-scope", "contextual_scope"),
        ("kernel", "kernel_family"),
        ("scale", "reference_scale_kind"),
        ("parent-hash", "parent_hash"),
    ):
        if kw in kws:
            fields[pk] = _decode_str(kws[kw])
    for kw, pk in (
        ("sample-count", "sample_count"),
        ("version", "version"),
        ("parent-version", "parent_version"),
    ):
        if kw in kws:
            fields[pk] = _decode_int(kws[kw])
    for sub in pos[1:]:
        if not isinstance(sub, SList):
            raise HCIRParseError(
                "Expected clause in (adaptive-membership ...)", line=sub.line, col=sub.col
            )
        sh = _head_sym(sub)
        if sh == "learned-params":
            fields["learned_parameters"] = _decode_kv_pairs(sub.items[1:])
        elif sh == "version-snapshots":
            snaps: dict[str, dict[str, float]] = {}
            for entry in sub.items[1:]:
                if (
                    not isinstance(entry, SList)
                    or len(entry.items) != 2
                    or not isinstance(entry.items[1], SList)
                ):
                    raise HCIRParseError(
                        "Expected (ver (pairs...)) in (version-snapshots ...)",
                        line=entry.line,
                        col=entry.col,
                    )
                snaps[_decode_str(entry.items[0])] = _decode_kv_pairs(entry.items[1].items)
            fields["version_snapshots"] = snaps
        elif sh == "meta":
            fields.update(_decode_meta(sub))
        else:
            raise HCIRParseError(
                f"Unknown clause '{sh}' in (adaptive-membership ...)", line=sub.line, col=sub.col
            )
    return AdaptiveMembershipNode.model_validate(fields)


def _encode_generic_node(node: HCIRNode, *, mode: Literal["canonical", "exact"]) -> SList:
    dumped = node.model_dump(mode="json")
    payload = {k: v for k, v in dumped.items() if k not in _META_BASE_KEYS}
    items: list[SNode] = [
        SAtomSym("node-record", 0, 0),
        _encode_ident(node.node_type.value),
        SAtomStr(node.id, 0, 0),
    ]
    if payload:
        items.append(SList((SAtomSym("fields", 0, 0), *_encode_map_pairs(payload)), 0, 0))
    if (meta := _encode_meta(node, mode=mode)) is not None:
        items.append(meta)
    return SList(tuple(items), 0, 0)


def _decode_generic_node(node: SList) -> HCIRNode:
    _, pos = _split_kw_and_pos(node.items[1:])
    if len(pos) < 2:
        raise HCIRParseError(
            "(node-record ...) requires <node_type> <id>", line=node.line, col=node.col
        )
    nt = HCIRNodeType(_decode_str(pos[0]))
    cls = NODE_TYPE_REGISTRY[nt]
    fields: dict[str, Any] = {"id": _decode_str(pos[1]), "node_type": nt.value}
    for sub in pos[2:]:
        if not isinstance(sub, SList):
            raise HCIRParseError("Expected clause in (node-record ...)", line=sub.line, col=sub.col)
        sh = _head_sym(sub)
        if sh == "fields":
            fields.update(_decode_kv_pairs(sub.items[1:]))
        elif sh == "meta":
            fields.update(_decode_meta(sub))
        else:
            raise HCIRParseError(
                f"Unknown clause '{sh}' in (node-record ...)", line=sub.line, col=sub.col
            )
    return cls.model_validate(fields)


def _encode_composition_policy(policy: RelationCompositionPolicy) -> SList:
    r_nodes: list[SNode] = []
    for r in policy.rules:
        r_items: list[SNode] = [
            SAtomSym("compose-rule", 0, 0),
            SAtomStr(r.first_relation, 0, 0),
            SAtomStr(r.second_relation, 0, 0),
            SAtomSym("->", 0, 0),
            SAtomNil(0, 0) if r.composed_relation is None else SAtomStr(r.composed_relation, 0, 0),
            SAtomKw("directionality", 0, 0),
            _encode_ident(r.directionality),
            SAtomKw("guard", 0, 0),
            _encode_ident(r.geometric_guard),
        ]
        if r.max_scale_ratio is not None:
            r_items.extend(
                (SAtomKw("max-scale-ratio", 0, 0), SAtomFloat(float(r.max_scale_ratio), 0, 0))
            )
        if r.contextual_scope != "*":
            r_items.extend((SAtomKw("contextual-scope", 0, 0), SAtomStr(r.contextual_scope, 0, 0)))
        r_items.extend(
            (
                SAtomKw("operator", 0, 0),
                _encode_ident(r.composition_operator),
                SAtomKw("attenuation", 0, 0),
                SAtomFloat(float(r.attenuation_factor), 0, 0),
            )
        )
        r_nodes.append(SList(tuple(r_items), 0, 0))
    return SList(
        (SAtomSym("composition-policy", 0, 0), SAtomStr(policy.policy_id, 0, 0), *r_nodes), 0, 0
    )


def _decode_composition_policy(node: SList) -> RelationCompositionPolicy:
    if len(node.items) < 2:
        raise HCIRParseError(
            "(composition-policy ...) requires <policy_id>", line=node.line, col=node.col
        )
    policy_id = _decode_str(node.items[1])
    rules: list[RelationCompositionRule] = []
    for item in node.items[2:]:
        if not isinstance(item, SList) or _head_sym(item) != "compose-rule":
            raise HCIRParseError("Expected (compose-rule ...)", line=item.line, col=item.col)
        kws, pos = _split_kw_and_pos(item.items[1:])
        if len(pos) != 4 or not isinstance(pos[2], SAtomSym) or pos[2].name != "->":
            raise HCIRParseError(
                "(compose-rule ...) requires <r1> <r2> -> <out-or-nil>",
                line=item.line,
                col=item.col,
            )
        r1 = _decode_str(pos[0])
        r2 = _decode_str(pos[1])
        out_rel = None if isinstance(pos[3], SAtomNil) else _decode_str(pos[3])
        r_kw: dict[str, Any] = {
            "first_relation": r1,
            "second_relation": r2,
            "composed_relation": out_rel,
        }
        if "directionality" in kws:
            r_kw["directionality"] = _decode_str(kws["directionality"])
        if "guard" in kws:
            r_kw["geometric_guard"] = _decode_str(kws["guard"])
        if "max-scale-ratio" in kws:
            r_kw["max_scale_ratio"] = _decode_float(kws["max-scale-ratio"])
        if "contextual-scope" in kws:
            r_kw["contextual_scope"] = _decode_str(kws["contextual-scope"])
        if "operator" in kws:
            r_kw["composition_operator"] = _decode_str(kws["operator"])
        if "attenuation" in kws:
            r_kw["attenuation_factor"] = _decode_float(kws["attenuation"])
        rules.append(RelationCompositionRule(**r_kw))
    return RelationCompositionPolicy(policy_id=policy_id, rules=tuple(rules))


def _encode_edge(edge: HCIREdge, *, mode: Literal["canonical", "exact"]) -> SList:
    items: list[SNode] = [
        SAtomSym("edge-def", 0, 0),
        SAtomStr(edge.id, 0, 0),
        SAtomKw("type", 0, 0),
        _encode_ident(edge.edge_type.value),
        SAtomKw("sources", 0, 0),
        SList(tuple(SAtomStr(s, 0, 0) for s in edge.sources), 0, 0),
        SAtomKw("targets", 0, 0),
        SList(tuple(SAtomStr(t, 0, 0) for t in edge.targets), 0, 0),
    ]
    if mode == "exact" or edge.weight != 1.0:
        items.extend((SAtomKw("weight", 0, 0), SAtomFloat(float(edge.weight), 0, 0)))
    if edge.properties:
        items.append(SList((SAtomSym("properties", 0, 0), _encode_value(edge.properties)), 0, 0))
    if mode == "exact":
        items.append(
            SList(
                (
                    SAtomSym("provenance", 0, 0),
                    _encode_value(edge.provenance.model_dump(mode="json")),
                ),
                0,
                0,
            )
        )
    return SList(tuple(items), 0, 0)


def _decode_edge(node: SList) -> HCIREdge:
    kws, pos = _split_kw_and_pos(node.items[1:])
    if not pos or "type" not in kws or "sources" not in kws or "targets" not in kws:
        raise HCIRParseError(
            "(edge-def ...) requires <id> :type :sources :targets", line=node.line, col=node.col
        )
    src_n, tgt_n = kws["sources"], kws["targets"]
    if not isinstance(src_n, SList) or not isinstance(tgt_n, SList):
        raise HCIRParseError(":sources and :targets expect lists", line=node.line, col=node.col)
    fields: dict[str, Any] = {
        "id": _decode_str(pos[0]),
        "edge_type": HCIREdgeType(_decode_str(kws["type"])).value,
        "sources": [_decode_str(s) for s in src_n.items],
        "targets": [_decode_str(t) for t in tgt_n.items],
    }
    if "weight" in kws:
        fields["weight"] = _decode_float(kws["weight"])
    for sub in pos[1:]:
        if not isinstance(sub, SList):
            raise HCIRParseError("Expected clause in (edge-def ...)", line=sub.line, col=sub.col)
        sh = _head_sym(sub)
        if sh in ("properties", "provenance"):
            fields[sh] = _decode_value(sub.items[1])
        else:
            raise HCIRParseError(
                f"Unknown clause '{sh}' in (edge-def ...)", line=sub.line, col=sub.col
            )
    return HCIREdge.model_validate(fields)


def _encode_seed_bundle(bundle: Mapping[str, Any], *, mode: Literal["canonical", "exact"]) -> SList:
    kind = str(bundle.get("kind", "constructions" if "constructions" in bundle else "core-priors"))
    items: list[SNode] = [SAtomSym("seed-bundle", 0, 0), SAtomKw("kind", 0, 0), _encode_ident(kind)]
    for bk, kw in (
        ("version", "seed-version"),
        ("authority", "authority"),
        ("description", "description"),
        ("language", "language"),
    ):
        if bk in bundle and bundle[bk] is not None:
            items.extend((SAtomKw(kw, 0, 0), SAtomStr(str(bundle[bk]), 0, 0)))
    if "lexical_rules" in bundle and isinstance(bundle["lexical_rules"], Mapping):
        items.append(
            SList(
                (SAtomSym("lexical-rules", 0, 0), *_encode_map_pairs(bundle["lexical_rules"])), 0, 0
            )
        )
    if bundle.get("concepts"):
        c_nodes = [
            _encode_concept_node(
                c if isinstance(c, ConceptNode) else ConceptNode.model_validate(dict(c)),
                mode=mode,
            )
            for c in bundle["concepts"]
        ]
        items.append(SList((SAtomSym("concepts", 0, 0), *c_nodes), 0, 0))
    if bundle.get("rules"):
        r_nodes = [
            _encode_rule_node(
                r if isinstance(r, LearnedRuleNode) else LearnedRuleNode.model_validate(dict(r)),
                mode=mode,
            )
            for r in bundle["rules"]
        ]
        items.append(SList((SAtomSym("rules", 0, 0), *r_nodes), 0, 0))
    if bundle.get("skills"):
        s_nodes = [
            _encode_skill_node(
                s if isinstance(s, SkillNode) else SkillNode.model_validate(dict(s)),
                mode=mode,
            )
            for s in bundle["skills"]
        ]
        items.append(SList((SAtomSym("skills", 0, 0), *s_nodes), 0, 0))
    if bundle.get("constructions"):
        cxn_nodes = [
            _encode_construction_node(
                cx
                if isinstance(cx, ConstructionNode)
                else ConstructionNode.model_validate(dict(cx)),
                mode=mode,
            )
            for cx in bundle["constructions"]
        ]
        items.append(SList((SAtomSym("constructions", 0, 0), *cxn_nodes), 0, 0))
    if (pol := bundle.get("relation_composition_policy")) is not None:
        p_obj = (
            pol
            if isinstance(pol, RelationCompositionPolicy)
            else RelationCompositionPolicy.model_validate(dict(pol))
        )
        items.append(_encode_composition_policy(p_obj))
    if bundle.get("edges"):
        e_nodes = [
            _encode_edge(
                e if isinstance(e, HCIREdge) else HCIREdge.model_validate(dict(e)), mode=mode
            )
            for e in bundle["edges"]
        ]
        items.append(SList((SAtomSym("edges", 0, 0), *e_nodes), 0, 0))
    return SList(tuple(items), 0, 0)


def _decode_seed_bundle(node: SList) -> dict[str, Any]:
    kws, pos = _split_kw_and_pos(node.items[1:])
    out: dict[str, Any] = {}
    if "kind" in kws:
        out["kind"] = _decode_str(kws["kind"])
    for kw, bk in (
        ("seed-version", "version"),
        ("authority", "authority"),
        ("description", "description"),
        ("language", "language"),
    ):
        if kw in kws:
            out[bk] = _decode_str(kws[kw])
    for sub in pos:
        if not isinstance(sub, SList):
            raise HCIRParseError(
                "Expected section inside (seed-bundle ...)", line=sub.line, col=sub.col
            )
        sh = _head_sym(sub)
        if sh == "lexical-rules":
            out["lexical_rules"] = _decode_kv_pairs(sub.items[1:])
        elif sh == "concepts":
            out["concepts"] = [
                _decode_concept_node(c) for c in sub.items[1:] if isinstance(c, SList)
            ]
        elif sh == "rules":
            out["rules"] = [_decode_rule_node(r) for r in sub.items[1:] if isinstance(r, SList)]
        elif sh == "skills":
            out["skills"] = [_decode_skill_node(s) for s in sub.items[1:] if isinstance(s, SList)]
        elif sh == "constructions":
            out["constructions"] = [
                _decode_construction_node(cx) for cx in sub.items[1:] if isinstance(cx, SList)
            ]
        elif sh == "composition-policy":
            out["relation_composition_policy"] = _decode_composition_policy(sub)
        elif sh == "edges":
            out["edges"] = [_decode_edge(e) for e in sub.items[1:] if isinstance(e, SList)]
        else:
            raise HCIRParseError(
                f"Unknown section '{sh}' in (seed-bundle ...)", line=sub.line, col=sub.col
            )
    return out
