"""First-class canonical BLAKE3 semantic and exact digests for HCIR structures."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from hbllm.hcir.bytecode import InstructionStream, Opcode
from hbllm.hcir.fuzzy import FuzzyExpr, RelationCompositionPolicy
from hbllm.hcir.graph import CognitiveGraph, HCIREdge
from hbllm.hcir.nodes import (
    AdaptiveMembershipNode,
    ConceptNode,
    ConstructionNode,
    HCIRNode,
    LearnedRuleNode,
    ProcedureNode,
    SkillNode,
)
from hbllm.hcir.sexpr_ast import _format_float
from hbllm.hcir.sexpr_blake3 import blake3_hex
from hbllm.hcir.skills.declarative import SymbolicExpr
from hbllm.hcir.unification import GraphPattern

# ═══════════════════════════════════════════════════════════════════════════
# Phase 4 — First-Class BLAKE3 Semantic & Exact Digests
# ═══════════════════════════════════════════════════════════════════════════


def _norm_digest_val(val: Any) -> Any:
    if val is None:
        return ["nil"]
    if isinstance(val, bool):
        return ["bool", val]
    if isinstance(val, int):
        return ["int", val]
    if isinstance(val, float):
        if math.isnan(val):
            raise ValueError("NaN cannot be digested")
        fv = 0.0 if val == 0.0 else float(val)
        return ["float", _format_float(fv)]
    if isinstance(val, str):
        return ["str", val]
    if isinstance(val, tuple):
        return ["tuple", [_norm_digest_val(v) for v in val]]
    if isinstance(val, list):
        return ["list", [_norm_digest_val(v) for v in val]]
    if isinstance(val, Mapping):
        return [
            "map",
            [
                [str(k), _norm_digest_val(v)]
                for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
            ],
        ]
    if hasattr(val, "value") and isinstance(getattr(val, "value"), str):
        return ["str", str(val.value)]
    if hasattr(val, "model_dump"):
        return _norm_digest_val(val.model_dump())
    return ["str", str(val)]


def _norm_pattern_for_digest(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, GraphPattern):
        return ["graph_pattern", _norm_digest_val(raw.model_dump())]
    if isinstance(raw, Mapping) and any(
        k in {"nodes", "edges", "any_of", "none_of", "distinct_nodes"} for k in raw
    ):
        try:
            gp = GraphPattern.model_validate(dict(raw))
            return ["graph_pattern", _norm_digest_val(gp.model_dump())]
        except (ValueError, TypeError):
            pass
    if (
        isinstance(raw, Mapping)
        and "symbolic_expr" in raw
        and isinstance(raw["symbolic_expr"], Mapping)
    ):
        try:
            se = SymbolicExpr.model_validate(dict(raw["symbolic_expr"]))
            norm = dict(raw)
            norm["symbolic_expr"] = se.model_dump()
            return ["expr_guard", _norm_digest_val(norm)]
        except (ValueError, TypeError):
            pass
    return ["raw_pattern", _norm_digest_val(raw)]


def _norm_stream_for_semantic_digest(raw_or_stream: InstructionStream | Mapping[str, Any]) -> Any:
    stream = (
        raw_or_stream
        if isinstance(raw_or_stream, InstructionStream)
        else InstructionStream.model_validate(dict(raw_or_stream))
    )
    ins_list: list[Any] = []
    for ins in stream.instructions:
        params = dict(ins.params)
        if ins.opcode == Opcode.UNIFY and "pattern" in params:
            params["pattern"] = _norm_pattern_for_digest(params["pattern"])
        elif ins.opcode == Opcode.CALL and "goal_pattern" in params:
            params["goal_pattern"] = _norm_pattern_for_digest(params["goal_pattern"])
        ins_list.append(
            {
                "opcode": ins.opcode.value,
                "label": ins.label,
                "cost_estimate": int(ins.cost_estimate),
                "params": params,
            }
        )
    return _norm_digest_val({"instructions": ins_list})


def _canonical_semantic_projection(obj: Any) -> Any:
    if isinstance(obj, InstructionStream):
        return ["stream", _norm_stream_for_semantic_digest(obj)]
    if isinstance(obj, GraphPattern):
        return ["pattern", _norm_digest_val(obj.model_dump())]
    if isinstance(obj, SymbolicExpr):
        return ["expr", _norm_digest_val(obj.model_dump())]
    if isinstance(obj, FuzzyExpr):
        return ["fuzzy_expr", _norm_digest_val(obj.model_dump())]
    if isinstance(obj, RelationCompositionPolicy):
        return ["composition_policy", _norm_digest_val(obj.model_dump())]
    if isinstance(obj, HCIREdge):
        return [
            "edge",
            _norm_digest_val(
                {
                    "edge_type": obj.edge_type.value,
                    "sources": list(obj.sources),
                    "targets": list(obj.targets),
                    "weight": float(obj.weight),
                    "properties": dict(obj.properties),
                }
            ),
        ]
    if isinstance(obj, HCIRNode):
        base: dict[str, Any] = {
            "node_type": obj.node_type.value,
            "tags": sorted(str(t) for t in obj.tags),
            "properties": dict(obj.properties),
        }
        if isinstance(obj, SkillNode):
            base.update(
                {
                    "skill_name": obj.skill_name,
                    "description": obj.description,
                    "preconditions": list(obj.preconditions),
                    "postconditions": list(obj.postconditions),
                    "parameters": list(obj.parameters),
                    "precondition_pattern": _norm_pattern_for_digest(obj.precondition_pattern),
                    "postcondition_pattern": _norm_pattern_for_digest(obj.postcondition_pattern),
                    "alpha_success": float(obj.alpha_success),
                    "beta_failure": float(obj.beta_failure),
                    "bytecode_stream": (
                        _norm_stream_for_semantic_digest(obj.bytecode_stream)
                        if obj.bytecode_stream is not None
                        else None
                    ),
                }
            )
        elif isinstance(obj, ProcedureNode):
            base.update(
                {
                    "procedure_name": obj.procedure_name,
                    "description": obj.description,
                    "steps": list(obj.steps),
                    "is_atomic": bool(obj.is_atomic),
                    "parameters": list(obj.parameters),
                    "precondition_pattern": _norm_pattern_for_digest(obj.precondition_pattern),
                    "postcondition_pattern": _norm_pattern_for_digest(obj.postcondition_pattern),
                    "alpha_success": float(obj.alpha_success),
                    "beta_failure": float(obj.beta_failure),
                    "bytecode_stream": (
                        _norm_stream_for_semantic_digest(obj.bytecode_stream)
                        if obj.bytecode_stream is not None
                        else None
                    ),
                }
            )
        elif isinstance(obj, LearnedRuleNode):
            base.update(
                {
                    "condition": obj.condition,
                    "prediction": obj.prediction,
                    "confidence": float(obj.confidence),
                    "domain": obj.domain,
                    "applies_to_types": list(obj.applies_to_types),
                    "parameters": list(obj.parameters),
                    "precondition_pattern": _norm_pattern_for_digest(obj.precondition_pattern),
                    "postcondition_pattern": _norm_pattern_for_digest(obj.postcondition_pattern),
                    "alpha_success": float(obj.alpha_success),
                    "beta_failure": float(obj.beta_failure),
                    "bytecode_stream": (
                        _norm_stream_for_semantic_digest(obj.bytecode_stream)
                        if obj.bytecode_stream is not None
                        else None
                    ),
                }
            )
        elif isinstance(obj, ConstructionNode):
            base.update(
                {
                    "construction_name": obj.construction_name,
                    "language": obj.language,
                    "intent_type": obj.intent_type,
                    "syntactic_template": obj.syntactic_template,
                    "trigger_tokens": list(obj.trigger_tokens),
                    "slot_constraints": dict(obj.slot_constraints),
                    "semantic_mapping": dict(obj.semantic_mapping),
                    "compiled_hcir_template": _norm_stream_for_semantic_digest(
                        {"instructions": obj.compiled_hcir_template}
                    ),
                    "parameters": list(obj.parameters),
                    "precondition_pattern": _norm_pattern_for_digest(obj.precondition_pattern),
                    "postcondition_pattern": _norm_pattern_for_digest(obj.postcondition_pattern),
                    "alpha_success": float(obj.alpha_success),
                    "beta_failure": float(obj.beta_failure),
                    "bytecode_stream": (
                        _norm_stream_for_semantic_digest(obj.bytecode_stream)
                        if obj.bytecode_stream is not None
                        else None
                    ),
                }
            )
        elif isinstance(obj, ConceptNode):
            base.update(
                {
                    "label": obj.label,
                    "definition": obj.definition,
                    "domain": obj.domain,
                    "confidence": obj.confidence,
                }
            )
        elif isinstance(obj, AdaptiveMembershipNode):
            base.update(
                {
                    "target_id": obj.target_id,
                    "contextual_scope": obj.contextual_scope,
                    "kernel_family": obj.kernel_family,
                    "reference_scale_kind": obj.reference_scale_kind,
                    "learned_parameters": dict(obj.learned_parameters),
                }
            )
        else:
            dumped = obj.model_dump()
            for k in ("id", "provenance", "attention", "lifecycle", "uncertainty"):
                dumped.pop(k, None)
            base.update(dumped)
        return ["node", _norm_digest_val(base)]
    if isinstance(obj, CognitiveGraph):
        node_projs = [_canonical_semantic_projection(n) for n in obj.nodes.values()]
        edge_projs = [_canonical_semantic_projection(e) for e in obj.edges.values()]
        return [
            "graph",
            [
                sorted(
                    node_projs,
                    key=lambda p: json.dumps(p, separators=(",", ":"), ensure_ascii=False),
                ),
                sorted(
                    edge_projs,
                    key=lambda p: json.dumps(p, separators=(",", ":"), ensure_ascii=False),
                ),
            ],
        ]
    return ["value", _norm_digest_val(obj)]


def _exact_projection(obj: Any) -> Any:
    if isinstance(obj, CognitiveGraph):
        return [
            "exact_graph",
            [_exact_projection(n) for n in sorted(obj.nodes.values(), key=lambda x: x.id)],
            [_exact_projection(e) for e in sorted(obj.edges.values(), key=lambda x: x.id)],
        ]
    if hasattr(obj, "model_dump"):
        return ["exact", type(obj).__name__, _norm_digest_val(obj.model_dump())]
    return ["exact", type(obj).__name__, _norm_digest_val(obj)]


def semantic_digest(obj: Any) -> str:
    """Compute canonical BLAKE3 semantic identity digest independent of ephemeral IDs/timestamps."""
    proj = _canonical_semantic_projection(obj)
    payload = b"HCIR_SEMANTIC_V1\n" + json.dumps(
        proj, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return blake3_hex(payload)


canonical_digest = semantic_digest


def exact_digest(obj: Any) -> str:
    """Compute BLAKE3 exact digest preserving generated IDs, timestamps, and runtime counters."""
    proj = _exact_projection(obj)
    payload = b"HCIR_EXACT_V1\n" + json.dumps(
        proj, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return blake3_hex(payload)
