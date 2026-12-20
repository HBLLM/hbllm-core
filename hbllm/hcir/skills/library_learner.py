"""Wake–Sleep Anti-Unification & MDL Library Learner (Phase M4).

Synthesizes reusable parameterized homoiconic `SkillNode`s from recurring wake-phase
`InstructionStream` execution traces via deterministic Plotkin Least General
Generalization (LGG) anti-unification, gates promotion by Minimum Description Length
(MDL) compression gain, strips episode-local surface identifiers across seed
boundaries, and rewrites future bytecode streams into `Opcode.CALL` sites.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.receipt import ExecutionReceipt, ExecutionReceiptLookup
from hbllm.hcir.stores.learner_inbox_store import LearnerInboxStore
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import EpistemicModality, Provenance, Scope

logger = logging.getLogger(__name__)

_SURFACE_KEYS = frozenset(
    {
        "pos",
        "position",
        "coord",
        "target_pos",
        "target_positions",
        "coordinates",
        "bottleneck_state",
        "feature",
        "color",
        "required_feature",
        "initial_grid_hash",
        "subject",
        "object",
        "topic",
        "text",
        "surface",
    }
)
_ENTITY_ID_RE = re.compile(
    r"^(entity|obj|object|key|door|item|portal|box|beacon|target)_[A-Za-z0-9_]+$"
)


def _make_instruction(opcode: Opcode, cost_estimate: int = 0, /, **params: Any) -> Instruction:
    return Instruction(opcode=opcode, params=params, cost_estimate=cost_estimate)


def _is_symbolic_var(value: Any) -> bool:
    return isinstance(value, str) and (
        value.startswith("?") or (value.startswith("$r") and len(value) == 3)
    )


def _is_coordinate_pair(value: Any) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(coord, (int, float)) and not isinstance(coord, bool) for coord in value)
    )


def _count_param_leaves(value: Any) -> int:
    if isinstance(value, Mapping):
        return sum(_count_param_leaves(v) for v in value.values()) if value else 1
    if isinstance(value, (list, tuple)):
        return sum(_count_param_leaves(item) for item in value) if value else 1
    return 1


def instruction_dl(instruction: Instruction) -> float:
    """Compute description length of a single HCIR bytecode instruction."""
    return 1.0 + 0.5 * float(_count_param_leaves(instruction.params))


def stream_dl(stream: InstructionStream) -> float:
    """Compute total description length of non-RETURN instructions in an `InstructionStream`."""
    return sum(instruction_dl(ins) for ins in stream.instructions if ins.opcode != Opcode.RETURN)


def compute_mdl_gain(
    body: Sequence[Instruction],
    param_count: int,
    support_count: int,
    header_cost: float = 1.5,
) -> tuple[float, float, float]:
    """Compute `(raw_cost, compressed_cost, mdl_gain)` for promoting a macro candidate."""
    motif_cost = sum(instruction_dl(ins) for ins in body if ins.opcode != Opcode.RETURN)
    support = float(max(1, support_count))
    raw_cost = support * motif_cost
    compressed_cost = header_cost + motif_cost + support * (1.0 + 0.25 * param_count)
    return raw_cost, compressed_cost, raw_cost - compressed_cost


def sanitize_stream_for_cross_seed(
    stream: InstructionStream,
) -> tuple[InstructionStream, list[dict[str, Any]]]:
    """Strip episode-local surface IDs, colors, and coordinates into typed `?var` parameters."""
    parameters: list[dict[str, Any]] = []
    seen_vars: dict[tuple[str, str], str] = {}

    def _alloc_var(key: str, role: str) -> str:
        cache_key = (key, role)
        if cache_key not in seen_vars:
            entity_match = _ENTITY_ID_RE.match(key)
            raw_base = entity_match.group(1) if entity_match else (role or key or "arg")
            clean_base = re.sub(r"[^a-z0-9_]", "", raw_base.lower()) or "arg"
            param_name = f"{clean_base}_{len(parameters)}"
            parameters.append(
                {"name": param_name, "role": role, "required": False, "default": None}
            )
            seen_vars[cache_key] = f"?{param_name}"
        return seen_vars[cache_key]

    def _clean(value: Any, key: str = "", role: str = "") -> Any:
        if _is_symbolic_var(value):
            return value
        if isinstance(value, Mapping):
            local_role = str(value.get("role", role) or "")
            cleaned: dict[str, Any] = {}
            for k, v in value.items():
                key_str = str(k)
                if key_str in _SURFACE_KEYS or _is_coordinate_pair(v):
                    if local_role or key_str != "id":
                        cleaned[key_str] = _alloc_var(key_str, local_role)
                else:
                    cleaned[key_str] = _clean(v, key_str, local_role)
            return cleaned
        if isinstance(value, (list, tuple)):
            if _is_coordinate_pair(value):
                return _alloc_var(key or "coord", role)
            return type(value)(_clean(item, key, role) for item in value)
        if isinstance(value, str) and _ENTITY_ID_RE.match(value):
            return _alloc_var(value, role)
        return value

    sanitized_instructions = [
        ins.model_copy(update={"params": _clean(ins.params)}) for ins in stream.instructions
    ]
    return (
        stream.model_copy(
            update={"instructions": sanitized_instructions, "description": ""},
            deep=True,
        ),
        parameters,
    )


def _longest_common_subsequence(
    seq_a: Sequence[Instruction], seq_b: Sequence[Instruction]
) -> tuple[list[Instruction], list[Instruction]]:
    """Find longest contiguous opcode+capability/callee alignment between two instruction slices."""

    def _signatures(seq: Sequence[Instruction]) -> list[tuple[Opcode, str]]:
        sigs: list[tuple[Opcode, str]] = []
        for ins in seq:
            if ins.opcode == Opcode.CALL:
                if ins.params.get("skill_id"):
                    sigs.append((ins.opcode, str(ins.params["skill_id"])))
                elif isinstance(ins.params.get("goal_pattern"), Mapping):
                    gp = ins.params["goal_pattern"]
                    sigs.append(
                        (
                            ins.opcode,
                            f"goal:{gp.get('intent', '')}:{gp.get('relation', '')}",
                        )
                    )
                else:
                    sigs.append((ins.opcode, ""))
            else:
                sigs.append((ins.opcode, str(ins.params.get("capability", ""))))
        return sigs

    sig_a, sig_b = _signatures(seq_a), _signatures(seq_b)
    if sig_a == sig_b:
        return list(seq_a), list(seq_b)

    best_len, best_i, best_j = 0, 0, 0
    for i in range(len(sig_a)):
        for j in range(len(sig_b)):
            k = 0
            while i + k < len(sig_a) and j + k < len(sig_b) and sig_a[i + k] == sig_b[j + k]:
                k += 1
            if k > best_len:
                best_len, best_i, best_j = k, i, j
    return list(seq_a[best_i : best_i + best_len]), list(seq_b[best_j : best_j + best_len])


StreamRecordDisposition = Literal["accepted", "already_accepted", "rejected", "unknown"]


@dataclass(frozen=True)
class StreamRecordOutcome:
    """Explicit acknowledgement returned by `LibraryLearner.record_stream`."""

    disposition: StreamRecordDisposition
    accepted: bool
    reason: str = ""
    trace_id: str | None = None
    receipt_key: str | None = None
    trial_id: str | None = None
    fence_token: int | None = None
    durable_persisted: bool = False
    stream_digest: str = ""


@dataclass
class WakeTraceRecord:
    """Recorded wake-phase bytecode execution trace for offline consolidation."""

    trace_id: str
    stream: InstructionStream
    success: bool = True
    episode_epoch: int = 0
    tenant_id: str | None = None
    principal_id: str = ""
    world_id: str = ""
    capabilities_used: list[str] = field(default_factory=list)
    sanitized_for_transfer: bool = False
    domain: str = ""
    epistemic_modality: EpistemicModality = EpistemicModality.OBSERVED
    non_executable: bool = False
    human_reward: float | None = None
    goal_verified: bool | None = None
    receipt_key: str | None = None
    trial_id: str | None = None
    dependence_group: str | None = None
    fence_token: int | None = None


@dataclass
class AntiUnifiedCandidate:
    """Parameterized macro candidate synthesized by Plotkin LGG anti-unification."""

    candidate_id: str
    skill_name: str
    stream: InstructionStream
    parameters: list[dict[str, Any]]
    precondition_pattern: dict[str, Any]
    postcondition_pattern: dict[str, Any]
    support_count: int
    raw_cost: float
    compressed_cost: float
    mdl_gain: float
    hierarchy_level: int = 1
    callee_skills: list[str] = field(default_factory=list)

    def to_skill_node(
        self,
        tenant_id: str | None = None,
        *,
        principal_id: str = "",
        world_id: str = "",
        behavioral_validated: bool = False,
        validation_positive: int = 0,
        validation_negative: int = 0,
        lifecycle: NodeLifecycle | None = None,
        evidence_trace_ids: Sequence[str] = (),
        dependence_groups: Sequence[str] = (),
        shared: bool = False,
    ) -> SkillNode:
        """Materialize candidate as a homoiconic executable `SkillNode` with honest stats."""
        eff_lifecycle = (
            lifecycle
            if lifecycle is not None
            else (NodeLifecycle.ACTIVE if behavioral_validated else NodeLifecycle.OBSERVED)
        )
        # Honest Beta-Bernoulli posterior: separate validation outcomes from training support.
        alpha_s = 1.0 + float(max(0, validation_positive))
        beta_f = 1.0 + float(max(0, validation_negative))
        posterior_mean = alpha_s / (alpha_s + beta_f)
        description = (
            f"Wake-sleep macro '{self.skill_name}' "
            f"(level={self.hierarchy_level}, support={self.support_count}, mdl={self.mdl_gain:.2f})"
        )
        tags = ["wake_sleep_macro", "anti_unified", self.skill_name]
        if self.hierarchy_level > 1:
            tags.append("composed_skill")
        if not behavioral_validated:
            tags.append("pending_validation")
        return SkillNode(
            id=f"skill_ws_{self.candidate_id}",
            skill_name=self.skill_name,
            description=description,
            parameters=list(self.parameters),
            precondition_pattern=dict(self.precondition_pattern),
            postcondition_pattern=dict(self.postcondition_pattern),
            bytecode_stream=self.stream.model_dump(),
            alpha_success=alpha_s,
            beta_failure=beta_f,
            success_rate=posterior_mean if behavioral_validated else 0.0,
            invocation_count=0,
            lifecycle=eff_lifecycle,
            provenance=Provenance(created_by="library_learner"),
            scope=Scope(tenant_id=tenant_id) if tenant_id else Scope(),
            tags=tags,
            properties={
                "candidate_id": self.candidate_id,
                "mdl_gain": self.mdl_gain,
                "support_count": self.support_count,
                "unique_training_support": self.support_count,
                "validation_positive": int(max(0, validation_positive)),
                "validation_negative": int(max(0, validation_negative)),
                "behavioral_validated": bool(behavioral_validated),
                "validation_status": "validated" if behavioral_validated else "pending_validation",
                "hierarchy_level": self.hierarchy_level,
                "callee_skills": list(self.callee_skills),
                "evidence_trace_ids": sorted(set(evidence_trace_ids)),
                "dependence_groups": sorted(set(d for d in dependence_groups if d)),
                "principal_id": str(principal_id or ""),
                "world_id": str(world_id or ""),
                "shared": bool(shared),
            },
        )


def anti_unify_streams(
    stream_a: InstructionStream,
    stream_b: InstructionStream,
    *,
    skill_name: str = "",
    strip_surface_ids: bool = True,
    support_count: int = 2,
    skill_levels: Mapping[str, int] | None = None,
) -> AntiUnifiedCandidate | None:
    """Anti-unify two successful instruction streams via memoized Plotkin LGG."""
    seq_a, seq_b = _longest_common_subsequence(
        [ins for ins in stream_a.instructions if ins.opcode != Opcode.RETURN],
        [ins for ins in stream_b.instructions if ins.opcode != Opcode.RETURN],
    )
    if len(seq_a) < 2 or len(seq_a) != len(seq_b):
        return None

    memo: dict[tuple[str, str, str], str] = {}
    parameters: list[dict[str, Any]] = []

    def _lgg(val_a: Any, val_b: Any, key: str = "", role: str = "") -> Any:
        if (
            isinstance(val_a, Mapping)
            and isinstance(val_b, Mapping)
            and val_a.keys() == val_b.keys()
        ):
            local_role = str(val_a.get("role", val_b.get("role", role)) or "")
            return {str(k): _lgg(val_a[k], val_b[k], str(k), local_role) for k in val_a}
        if isinstance(val_a, list) and isinstance(val_b, list) and len(val_a) == len(val_b):
            return [_lgg(item_a, item_b, key, role) for item_a, item_b in zip(val_a, val_b)]

        is_surface = (
            strip_surface_ids
            and not _is_symbolic_var(val_a)
            and (
                key in _SURFACE_KEYS
                or _is_coordinate_pair(val_a)
                or (isinstance(val_a, str) and bool(_ENTITY_ID_RE.match(val_a)))
            )
        )
        if val_a == val_b and (not is_surface or _is_symbolic_var(val_a)):
            return val_a

        # Memoizing on (repr(val_a), repr(val_b), role) ensures recurring concrete IDs
        # across UNIFY and EXECUTE operands bind consistently to the same ?var.
        memo_key = (repr(val_a), repr(val_b), role)
        if memo_key not in memo:
            param_name = f"target_{len(parameters)}"
            memo[memo_key] = f"?{param_name}"
            parameters.append(
                {"name": param_name, "role": role, "required": False, "default": None}
            )
        return memo[memo_key]

    body = [
        ins_a.model_copy(update={"params": _lgg(ins_a.params, ins_b.params)})
        for ins_a, ins_b in zip(seq_a, seq_b)
    ]
    capabilities = [
        str(ins.params["capability"])
        for ins in seq_a
        if ins.opcode == Opcode.EXECUTE and "capability" in ins.params
    ]
    callee_skills = list(
        dict.fromkeys(
            str(ins.params["skill_id"])
            for ins in body
            if ins.opcode == Opcode.CALL and ins.params.get("skill_id")
        )
    )
    hierarchy_level = (
        1 + max((int((skill_levels or {}).get(sid, 1)) for sid in callee_skills), default=0)
        if callee_skills
        else 1
    )
    raw_cost, compressed_cost, mdl_gain = compute_mdl_gain(body, len(parameters), support_count)

    # Guarantee every synthesized macro grounds its primary parameter register before EXECUTE.
    if not any(ins.opcode == Opcode.UNIFY for ins in body) and parameters:
        primary = parameters[0]
        unify_pattern = {
            "id": f"?{primary['name']}",
            **({"role": primary["role"]} if primary["role"] else {}),
        }
        body.insert(0, _make_instruction(Opcode.UNIFY, 5, pattern=unify_pattern, bind="$r0"))

    bound_regs = [
        str(ins.params[key])
        for ins in body
        for key in ("bind", "bind_all")
        if isinstance(ins.params.get(key), str) and str(ins.params.get(key)).startswith("$r")
    ]
    if parameters or "$r0" in bound_regs:
        yield_regs = ["$r0"]
    elif bound_regs:
        yield_regs = [bound_regs[-1]]
    else:
        yield_regs = []

    if skill_name:
        macro_name = skill_name
    elif capabilities:
        macro_name = f"macro_{'_'.join(capabilities[:2])}_{uuid.uuid4().hex[:6]}"
    elif callee_skills:
        macro_name = f"macro_composed_{uuid.uuid4().hex[:6]}"
    else:
        macro_name = f"macro_routine_{uuid.uuid4().hex[:6]}"

    # Ensure UNIFY(bind="$rN") cannot leave downstream reads or RETURN yielding unset registers.
    if not any(ins.opcode == Opcode.BRANCH for ins in body):
        guarded_body: list[Instruction] = []
        used_miss_guard = False
        for ins in body:
            guarded_body.append(ins)
            if ins.opcode == Opcode.UNIFY:
                bspec = ins.params.get("bind")
                if isinstance(bspec, str) and bspec.startswith("$r"):
                    guarded_body.append(
                        _make_instruction(
                            Opcode.BRANCH,
                            0,
                            condition="if_empty",
                            register=bspec,
                            target_label="unify_miss",
                        )
                    )
                    used_miss_guard = True
        final_ins = [*guarded_body, _make_instruction(Opcode.RETURN, 0, **{"yield": yield_regs})]
        if used_miss_guard:
            final_ins.append(
                Instruction(
                    opcode=Opcode.RETURN,
                    params={"yield": []},
                    label="unify_miss",
                    cost_estimate=0,
                )
            )
    else:
        final_ins = [*body, _make_instruction(Opcode.RETURN, 0, **{"yield": yield_regs})]

    stream = InstructionStream(
        author="library_learner",
        description=f"Anti-unified macro {macro_name}",
        instructions=final_ins,
    )
    candidate_id = stream.semantic_hash()[:12]
    precondition: dict[str, Any] = {
        "capabilities": list(dict.fromkeys(capabilities)),
        "roles": [p["role"] for p in parameters if p["role"]],
    }
    if callee_skills:
        precondition["callee_skills"] = callee_skills
    return AntiUnifiedCandidate(
        candidate_id=candidate_id,
        skill_name=macro_name,
        stream=stream,
        parameters=parameters,
        precondition_pattern=precondition,
        postcondition_pattern={"skill_name": macro_name, "macro_hash": candidate_id},
        support_count=support_count,
        raw_cost=raw_cost,
        compressed_cost=compressed_cost,
        mdl_gain=mdl_gain,
        hierarchy_level=hierarchy_level,
        callee_skills=callee_skills,
    )


def _match_subsequence(
    subsequence: Sequence[Instruction],
    template: Sequence[Instruction],
    param_names: set[str],
) -> dict[str, Any] | None:
    """Attempt consistent positional+structural unification of `subsequence` against `template`."""
    if len(subsequence) != len(template):
        return None
    bindings: dict[str, Any] = {}

    def _unify_value(concrete: Any, pattern: Any) -> bool:
        if isinstance(pattern, str) and pattern.startswith("?") and pattern[1:] in param_names:
            return bindings.setdefault(pattern[1:], concrete) == concrete
        if isinstance(concrete, Mapping) and isinstance(pattern, Mapping):
            return concrete.keys() == pattern.keys() and all(
                _unify_value(concrete[k], pattern[k]) for k in pattern
            )
        if isinstance(concrete, list) and isinstance(pattern, list):
            return len(concrete) == len(pattern) and all(
                _unify_value(c_item, p_item) for c_item, p_item in zip(concrete, pattern)
            )
        return concrete == pattern

    matched = all(
        src.opcode == tmpl.opcode and _unify_value(src.params, tmpl.params)
        for src, tmpl in zip(subsequence, template)
    )
    return bindings if matched else None


def _has_concrete_discriminant(instructions: Sequence[Instruction]) -> bool:
    """Return True when instructions carry at least one concrete non-variable discriminant."""

    def _scan(value: Any, *, allow_string: bool = False) -> bool:
        if isinstance(value, Mapping):
            for k, v in value.items():
                key_str = str(k)
                if key_str in ("skill_id", "relation", "action", "action_id", "intent"):
                    if isinstance(v, str) and v and not _is_symbolic_var(v):
                        return True
                if allow_string or key_str in ("params", "goal_pattern", "args", "pattern"):
                    if _scan(v, allow_string=True):
                        return True
            return False
        if isinstance(value, (list, tuple)):
            return any(_scan(item, allow_string=allow_string) for item in value)
        return (
            allow_string and isinstance(value, str) and bool(value) and not _is_symbolic_var(value)
        )

    return any(_scan(ins.params) for ins in instructions)


def rewrite_stream_with_library(
    stream: InstructionStream, skills: Sequence[SkillNode]
) -> InstructionStream:
    """Bottom-up rewrite of recurring subsequences into `Opcode.CALL` sites."""
    parsed_templates: list[tuple[SkillNode, list[Instruction], set[str]]] = []
    for skill in skills:
        if skill.bytecode_stream is None:
            continue
        param_names = {
            str(param["name"])
            for param in (skill.parameters or [])
            if isinstance(param, Mapping) and "name" in param
        }
        core = [
            ins
            for ins in InstructionStream.model_validate(skill.bytecode_stream).instructions
            if ins.opcode != Opcode.RETURN
            and not (ins.opcode == Opcode.BRANCH and ins.params.get("target_label") == "unify_miss")
        ]
        if len(core) >= 2:
            parsed_templates.append((skill, core, param_names))
        if len(core) >= 3 and core[0].opcode == Opcode.UNIFY:
            parsed_templates.append((skill, core[1:], param_names))
        elif (
            len(core) == 2
            and core[0].opcode == Opcode.UNIFY
            and core[1].opcode in (Opcode.EXECUTE, Opcode.CALL)
            and _has_concrete_discriminant(core[1:])
        ):
            parsed_templates.append((skill, core[1:], param_names))

    parsed_templates.sort(
        key=lambda entry: (
            len(entry[1]),
            int((entry[0].properties or {}).get("hierarchy_level", 1)),
        ),
        reverse=True,
    )
    instructions = list(stream.instructions)
    for _pass in range(8):
        rewritten: list[Instruction] = []
        changed = False
        idx = 0
        while idx < len(instructions):
            matched_call: tuple[SkillNode, int, dict[str, Any]] | None = None
            for skill, core, param_names in parsed_templates:
                if idx + len(core) <= len(instructions):
                    args = _match_subsequence(
                        instructions[idx : idx + len(core)], core, param_names
                    )
                    if args is not None:
                        matched_call = (skill, len(core), args)
                        break
            if matched_call is not None:
                skill, span_len, args = matched_call
                rewritten.append(
                    _make_instruction(Opcode.CALL, 10, skill_id=skill.id, args=args, bind="$r0")
                )
                idx += span_len
                changed = True
            else:
                rewritten.append(instructions[idx])
                idx += 1
        instructions = rewritten
        if not changed:
            break

    return stream.model_copy(update={"instructions": instructions}, deep=True)


def segment_trace_by_effect_boundaries(
    stream: InstructionStream,
) -> list[list[Instruction]]:
    """Segment a trace at causal/subgoal effect boundaries without dropping obligations (ADLI-025).

    Starts a new segment after each state-mutating effect (``ASSERT``, ``RETRACT``,
    ``MERGE``, or ``EXECUTE``) or before a new ``UNIFY``/``CALL`` subgoal header,
    preserving exact instruction order, branches, and guards.
    """
    body = [ins for ins in stream.instructions if ins.opcode != Opcode.RETURN]
    if not body:
        return []
    segments: list[list[Instruction]] = []
    current: list[Instruction] = []
    effect_ops = (Opcode.ASSERT, Opcode.RETRACT, Opcode.MERGE)
    for ins in body:
        if current and ins.opcode == Opcode.UNIFY:
            segments.append(current)
            current = [ins]
            continue
        current.append(ins)
        if ins.opcode in effect_ops:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return segments


def _hydrate_existing_skills(
    tiered_workspace: Any | None,
    tenant_id: str | None = None,
    *,
    principal_id: str = "",
    world_id: str = "",
) -> dict[str, SkillNode]:
    """Load active consolidated ``SkillNode``s matching authoritative scope (fail-closed)."""
    skills: dict[str, SkillNode] = {}
    if tiered_workspace is None:
        return skills

    tier_candidates: list[Any] = []
    for attr_name in ("persistent", "brain"):
        tier = getattr(tiered_workspace, attr_name, None)
        if tier is not None:
            tier_candidates.append(tier)
    if not tier_candidates:
        tier_candidates.append(tiered_workspace)

    eff_tenant = str(tenant_id or "")
    eff_principal = str(principal_id or "")
    eff_world = str(world_id or "")

    for tier in tier_candidates:
        graph = getattr(tier, "graph", None)
        if graph is None:
            continue
        for node in graph.nodes_by_type(HCIRNodeType.SKILL):
            if not isinstance(node, SkillNode) or node.bytecode_stream is None:
                continue
            if node.lifecycle != NodeLifecycle.ACTIVE:
                continue
            if node.provenance.created_by == "skill_compiler":
                continue
            node_tid = str(node.scope.tenant_id or "") if node.scope is not None else ""
            if eff_tenant and node_tid != eff_tenant:
                continue
            props = node.properties if isinstance(node.properties, dict) else {}
            is_shared = bool(props.get("shared", False))
            node_principal = str(props.get("principal_id", "") or "")
            node_world = str(props.get("world_id", "") or "")
            if (
                not is_shared
                and eff_principal
                and node_principal
                and node_principal != eff_principal
            ):
                continue
            if not is_shared and eff_world and node_world and node_world != eff_world:
                continue
            skills[node.id] = node
    return skills


class LibraryLearner:
    """Deterministic Wake–Sleep Anti-Unification & MDL Skill Consolidation Engine."""

    def __init__(
        self,
        *,
        tiered_workspace: Any | None = None,
        tenant_id: str | None = None,
        principal_id: str = "",
        world_id: str = "",
        min_mdl_gain: float = 0.01,
        ledger_db_path: str | Path | None = None,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        strict_mode: bool = False,
        max_wake_traces: int = 2048,
        max_pair_comparisons: int = 10000,
    ) -> None:
        self._tiered_workspace = tiered_workspace
        self._tenant_id = tenant_id
        self._principal_id = str(principal_id or "")
        self._world_id = str(world_id or "")
        self.min_mdl_gain = min_mdl_gain
        self._receipt_lookup = receipt_lookup
        self._strict_mode = bool(strict_mode)
        self._max_wake_traces = max(1, int(max_wake_traces))
        self._max_pair_comparisons = max(1, int(max_pair_comparisons))
        self._episodic_cortex: Any | None = None
        self._ingested_trajectory_count: int = 0
        self._lock = threading.RLock()
        self.wake_traces: list[WakeTraceRecord] = []
        self.promoted_skills: dict[str, SkillNode] = {}
        self.consolidation_runs: int = 0
        self._seen_receipt_ids: set[str] = set()
        self._seen_receipt_order: deque[str] = deque()
        self._max_seen_receipts: int = 4096
        self._accepted_receipt_tenants: dict[tuple[str, str, str, str], str] = {}
        self._accepted_receipt_meta: dict[tuple[str, str, str, str], StreamRecordOutcome] = {}
        self._receipt_bound_scopes: dict[str, tuple[str, str, str]] = {}
        self._revoked_receipt_keys: set[tuple[str, str, str, str]] = set()
        self._consolidated_trace_ids_by_skill: dict[str, set[str]] = {}
        self._skill_evidence_traces: dict[str, set[str]] = {}
        self._ledger_db_path: Path | None = (
            Path(ledger_db_path) if ledger_db_path is not None else None
        )
        self._inbox_store: LearnerInboxStore | None = (
            LearnerInboxStore(self._ledger_db_path) if self._ledger_db_path is not None else None
        )
        if self._inbox_store is not None:
            self.hydrate_inbox()

    def _scope_tuple(
        self,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        world_id: str | None = None,
    ) -> tuple[str, str, str]:
        eff_t = str(tenant_id if tenant_id is not None else (self._tenant_id or ""))
        eff_p = str(principal_id if principal_id is not None else self._principal_id)
        eff_w = str(world_id if world_id is not None else self._world_id)
        return (eff_t, eff_p, eff_w)

    def hydrate_inbox(self) -> int:
        """Reload durable wake traces, support ledger, and revocation tombstones after restart."""
        if self._inbox_store is None:
            return 0
        loaded = 0
        with self._lock:
            inbox_rows, consolidated_rows, revoked = self._inbox_store.load_all()
            self._revoked_receipt_keys.update(revoked)
            for row in consolidated_rows:
                skill_id, trace_id = str(row[0]), str(row[1])
                self._consolidated_trace_ids_by_skill.setdefault(skill_id, set()).add(trace_id)
                self._skill_evidence_traces.setdefault(skill_id, set()).add(trace_id)
            for row in inbox_rows:
                tenant_scope = str(row[0] or "")
                principal_scope = str(row[1] or "")
                world_scope = str(row[2] or "")
                rkey = str(row[3])
                if (tenant_scope, principal_scope, world_scope, rkey) in self._revoked_receipt_keys:
                    continue
                scope_key = (tenant_scope, principal_scope, world_scope, rkey)
                if scope_key in self._accepted_receipt_tenants:
                    continue
                trace_id = str(row[4])
                trial_val = str(row[5]) if row[5] else None
                dep_group = str(row[6]) if row[6] else None
                fence_val = int(row[7]) if row[7] is not None else None
                domain = str(row[8] or "")
                ep_epoch = int(row[9] or 0)
                caps = list(json.loads(str(row[10] or "[]")))
                modality = EpistemicModality(str(row[11] or EpistemicModality.OBSERVED.value))
                h_reward = float(row[12]) if row[12] is not None else None
                g_verified = None if row[13] is None else bool(row[13])
                stream_json = str(row[14])
                stream = InstructionStream.model_validate_json(stream_json)
                s_digest = str(row[15] or "") or hashlib.sha256(stream_json.encode()).hexdigest()
                tenant_val = tenant_scope or None
                self._accepted_receipt_tenants[scope_key] = trace_id
                self._accepted_receipt_meta[scope_key] = StreamRecordOutcome(
                    disposition="accepted",
                    accepted=True,
                    reason="durable_inbox_hydrated",
                    trace_id=trace_id,
                    receipt_key=rkey,
                    trial_id=trial_val,
                    fence_token=fence_val,
                    durable_persisted=True,
                    stream_digest=s_digest,
                )
                self._receipt_bound_scopes.setdefault(
                    rkey, (tenant_scope, principal_scope, world_scope)
                )
                self._seen_receipt_ids.add(rkey)
                self.wake_traces.append(
                    WakeTraceRecord(
                        trace_id=trace_id,
                        stream=stream,
                        success=True,
                        episode_epoch=ep_epoch,
                        tenant_id=tenant_val,
                        principal_id=principal_scope,
                        world_id=world_scope,
                        capabilities_used=caps,
                        domain=domain,
                        epistemic_modality=modality,
                        non_executable=False,
                        human_reward=h_reward,
                        goal_verified=g_verified,
                        receipt_key=rkey,
                        trial_id=trial_val,
                        dependence_group=dep_group,
                        fence_token=fence_val,
                    )
                )
                loaded += 1
        return loaded

    def attach_workspace(self, workspace: Any, tenant_id: str | None = None) -> None:
        self._tiered_workspace = workspace
        if tenant_id:
            self._tenant_id = tenant_id

    def attach_episodic_cortex(self, cortex: Any) -> None:
        self._episodic_cortex = cortex

    def attach_receipt_lookup(self, lookup: ExecutionReceiptLookup) -> None:
        self._receipt_lookup = lookup

    def telemetry_snapshot(
        self,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        world_id: str | None = None,
    ) -> dict[str, Any]:
        """Return authoritative per-scope learner telemetry (null rate when zero samples, ADLI-034)."""
        t_s, p_s, w_s = self._scope_tuple(tenant_id, principal_id, world_id)
        with self._lock:
            scoped_traces = sum(
                1
                for rec in self.wake_traces
                if (str(rec.tenant_id or ""), rec.principal_id, rec.world_id) == (t_s, p_s, w_s)
            )
            scoped_active = [
                sk
                for sk in self.promoted_skills.values()
                if (str(getattr(getattr(sk, "scope", None), "tenant_id", "") or "")) == t_s
                and (
                    not p_s or str((sk.properties or {}).get("principal_id", "") or "") in ("", p_s)
                )
                and (not w_s or str((sk.properties or {}).get("world_id", "") or "") in ("", w_s))
            ]
            scoped_revoked = sum(
                1
                for rt, rp, rw, _rk in self._revoked_receipt_keys
                if (rt, rp, rw) == (t_s, p_s, w_s)
            )
            total_inv = sum(int(sk.invocation_count) for sk in scoped_active)
            return {
                "tenant_id": t_s,
                "principal_id": p_s,
                "world_id": w_s,
                "wake_trace_count": scoped_traces,
                "active_skill_count": len(scoped_active),
                "revoked_receipt_count": scoped_revoked,
                "consolidation_runs": self.consolidation_runs,
                "max_wake_traces": self._max_wake_traces,
                "max_pair_comparisons": self._max_pair_comparisons,
                "total_invocations": total_inv,
                "mean_skill_success_rate": (
                    round(
                        sum(float(sk.success_rate) for sk in scoped_active) / len(scoped_active), 4
                    )
                    if scoped_active and total_inv > 0
                    else None
                ),
            }

    def query_receipt_status(
        self,
        receipt_key: str,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        world_id: str | None = None,
    ) -> StreamRecordOutcome:
        """Query acceptance state strictly inside caller's scope (never leaks foreign records)."""
        clean_rkey = receipt_key.strip() if isinstance(receipt_key, str) else ""
        if not clean_rkey:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="empty_receipt_key",
            )
        tenant_scope, principal_scope, world_scope = self._scope_tuple(
            tenant_id, principal_id, world_id
        )
        with self._lock:
            if self._inbox_store is not None:
                found = self._inbox_store.query_receipt(
                    tenant_scope=tenant_scope,
                    principal_scope=principal_scope,
                    world_scope=world_scope,
                    receipt_key=clean_rkey,
                )
                if found is not None:
                    return StreamRecordOutcome(
                        disposition="already_accepted",
                        accepted=True,
                        reason="durable_inbox_hit",
                        trace_id=found["trace_id"],
                        receipt_key=clean_rkey,
                        trial_id=found["trial_id"],
                        fence_token=found["fence_token"],
                        durable_persisted=True,
                        stream_digest=found["stream_digest"],
                    )
                return StreamRecordOutcome(
                    disposition="unknown",
                    accepted=False,
                    reason="not_found",
                    receipt_key=clean_rkey,
                )
            cached = self._accepted_receipt_meta.get(
                (tenant_scope, principal_scope, world_scope, clean_rkey)
            )
            if cached is not None:
                return StreamRecordOutcome(
                    disposition="already_accepted",
                    accepted=True,
                    reason="volatile_memory_hit",
                    trace_id=cached.trace_id,
                    receipt_key=clean_rkey,
                    trial_id=cached.trial_id,
                    fence_token=cached.fence_token,
                    durable_persisted=False,
                    stream_digest=cached.stream_digest,
                )
            return StreamRecordOutcome(
                disposition="unknown",
                accepted=False,
                reason="not_found",
                receipt_key=clean_rkey,
                durable_persisted=False,
            )

    def record_stream(
        self,
        stream: InstructionStream,
        *,
        success: bool = True,
        episode_epoch: int = 0,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        world_id: str | None = None,
        capabilities_used: Sequence[str] = (),
        domain: str = "",
        epistemic_modality: EpistemicModality = EpistemicModality.OBSERVED,
        non_executable: bool = False,
        human_reward: float | None = None,
        goal_verified: bool | None = None,
        receipt_key: str | None = None,
        trial_id: str | None = None,
        dependence_group: str | None = None,
        fence_token: int | None = None,
        fence_checker: Callable[[], bool] | None = None,
    ) -> StreamRecordOutcome:
        """Buffer a wake-phase instruction stream for offline anti-unification."""
        clean_receipt_key = receipt_key.strip() if isinstance(receipt_key, str) else None
        if clean_receipt_key == "":
            clean_receipt_key = None
        clean_trial_id = (
            trial_id.strip() if isinstance(trial_id, str) and trial_id.strip() else None
        )
        clean_dep_group = (
            dependence_group.strip()
            if isinstance(dependence_group, str) and dependence_group.strip()
            else clean_trial_id
        )
        tenant_scope, principal_scope, world_scope = self._scope_tuple(
            tenant_id, principal_id, world_id
        )
        effective_tenant = tenant_scope or None
        scope_quad = (tenant_scope, principal_scope, world_scope, clean_receipt_key or "")

        if human_reward is not None and not math.isfinite(float(human_reward)):
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="non_finite_human_reward",
                receipt_key=clean_receipt_key,
                trial_id=clean_trial_id,
                fence_token=fence_token,
            )
        if goal_verified is False:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="goal_not_achieved",
                receipt_key=clean_receipt_key,
                trial_id=clean_trial_id,
                fence_token=fence_token,
            )
        if self._strict_mode and (not clean_receipt_key or goal_verified is not True):
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="strict_mode_requires_receipt_and_verified_goal",
                receipt_key=clean_receipt_key,
                trial_id=clean_trial_id,
                fence_token=fence_token,
            )
        if not success or len(stream.instructions) < 2:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="unsuccessful_or_short_stream",
                receipt_key=clean_receipt_key,
                trial_id=clean_trial_id,
                fence_token=fence_token,
            )
        if non_executable or epistemic_modality in (
            EpistemicModality.FICTIONAL,
            EpistemicModality.EXTERNAL_DATA,
            EpistemicModality.HYPOTHETICAL,
        ):
            logger.debug(
                "LibraryLearner skipped non-executable/fictional trace (modality=%s)",
                epistemic_modality,
            )
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="non_executable_or_unverified_modality",
                receipt_key=clean_receipt_key,
                trial_id=clean_trial_id,
                fence_token=fence_token,
            )
        if fence_token is not None and (
            isinstance(fence_token, bool) or not isinstance(fence_token, int) or fence_token <= 0
        ):
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="invalid_fence_token",
                receipt_key=clean_receipt_key,
                trial_id=clean_trial_id,
                fence_token=fence_token,
            )

        stream_copy = stream.model_copy(deep=True)
        stream_json_str = stream_copy.model_dump_json()
        computed_digest = hashlib.sha256(stream_json_str.encode()).hexdigest()

        with self._lock:
            if clean_receipt_key:
                if scope_quad in self._revoked_receipt_keys:
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="receipt_revoked",
                        receipt_key=clean_receipt_key,
                        trial_id=clean_trial_id,
                        fence_token=fence_token,
                    )
                bound_owner = self._receipt_bound_scopes.get(clean_receipt_key)
                if bound_owner is not None and bound_owner != (
                    tenant_scope,
                    principal_scope,
                    world_scope,
                ):
                    # Indistinguishable scope conflict rejection (ADLI-039: leak no owner details).
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="receipt_not_admissible",
                        receipt_key=clean_receipt_key,
                        trial_id=clean_trial_id,
                        fence_token=fence_token,
                    )
                cached_meta = self._accepted_receipt_meta.get(scope_quad)
                if cached_meta is not None:
                    if cached_meta.stream_digest and cached_meta.stream_digest != computed_digest:
                        return StreamRecordOutcome(
                            disposition="rejected",
                            accepted=False,
                            reason="stream_digest_mismatch_for_receipt",
                            receipt_key=clean_receipt_key,
                            trial_id=cached_meta.trial_id,
                            fence_token=cached_meta.fence_token,
                            durable_persisted=cached_meta.durable_persisted,
                            stream_digest=cached_meta.stream_digest,
                        )
                    return StreamRecordOutcome(
                        disposition="already_accepted",
                        accepted=True,
                        reason="duplicate_receipt_key",
                        trace_id=cached_meta.trace_id,
                        receipt_key=clean_receipt_key,
                        trial_id=cached_meta.trial_id,
                        fence_token=cached_meta.fence_token,
                        durable_persisted=cached_meta.durable_persisted,
                        stream_digest=cached_meta.stream_digest,
                    )

            # Bounded per-scope wake buffer quota (ADLI-012)
            scoped_count = sum(
                1
                for rec in self.wake_traces
                if (str(rec.tenant_id or ""), rec.principal_id, rec.world_id)
                == (tenant_scope, principal_scope, world_scope)
            )
            if scoped_count >= self._max_wake_traces:
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason="quota_exceeded",
                    receipt_key=clean_receipt_key,
                    trial_id=clean_trial_id,
                    fence_token=fence_token,
                )

            caps = list(capabilities_used) or [
                str(ins.params["capability"])
                for ins in stream.instructions
                if ins.opcode == Opcode.EXECUTE and "capability" in ins.params
            ]
            trace_id = f"wt_{len(self.wake_traces)}_{uuid.uuid4().hex[:6]}"
            durable_persisted = False

            if self._inbox_store is not None and clean_receipt_key:
                status, existing = self._inbox_store.insert_receipt_if_absent(
                    tenant_scope=tenant_scope,
                    principal_scope=principal_scope,
                    world_scope=world_scope,
                    receipt_key=clean_receipt_key,
                    trace_id=trace_id,
                    trial_id=clean_trial_id,
                    dependence_group=clean_dep_group,
                    fence_token=fence_token,
                    stream_digest=computed_digest,
                    domain=domain,
                    episode_epoch=int(episode_epoch),
                    capabilities=caps,
                    epistemic_modality=epistemic_modality.value,
                    human_reward=human_reward,
                    goal_verified=goal_verified,
                    stream_json=stream_json_str,
                    fence_checker=fence_checker,
                )
                if status == "revoked":
                    self._revoked_receipt_keys.add(scope_quad)
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="receipt_revoked",
                        receipt_key=clean_receipt_key,
                        trial_id=clean_trial_id,
                        fence_token=fence_token,
                    )
                if status == "scope_conflict":
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="receipt_not_admissible",
                        receipt_key=clean_receipt_key,
                        trial_id=clean_trial_id,
                        fence_token=fence_token,
                    )
                if status == "stale_fence":
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="stale_or_invalid_fence",
                        receipt_key=clean_receipt_key,
                        trial_id=clean_trial_id,
                        fence_token=fence_token,
                    )
                if status == "payload_conflict" and existing is not None:
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="stream_digest_mismatch_for_receipt",
                        receipt_key=clean_receipt_key,
                        trial_id=existing["trial_id"],
                        fence_token=existing["fence_token"],
                        durable_persisted=True,
                        stream_digest=existing["stream_digest"],
                    )
                if status == "duplicate_match" and existing is not None:
                    stored_meta = StreamRecordOutcome(
                        disposition="already_accepted",
                        accepted=True,
                        reason="duplicate_receipt_key",
                        trace_id=existing["trace_id"],
                        receipt_key=clean_receipt_key,
                        trial_id=existing["trial_id"],
                        fence_token=existing["fence_token"],
                        durable_persisted=True,
                        stream_digest=existing["stream_digest"],
                    )
                    self._accepted_receipt_tenants[scope_quad] = existing["trace_id"]
                    self._accepted_receipt_meta[scope_quad] = stored_meta
                    self._receipt_bound_scopes.setdefault(
                        clean_receipt_key, (tenant_scope, principal_scope, world_scope)
                    )
                    if not any(wt.trace_id == existing["trace_id"] for wt in self.wake_traces):
                        self.wake_traces.append(
                            WakeTraceRecord(
                                trace_id=existing["trace_id"],
                                stream=InstructionStream.model_validate_json(
                                    existing["stream_json"]
                                ),
                                success=True,
                                episode_epoch=episode_epoch,
                                tenant_id=effective_tenant,
                                principal_id=principal_scope,
                                world_id=world_scope,
                                capabilities_used=caps,
                                domain=domain,
                                epistemic_modality=epistemic_modality,
                                non_executable=non_executable,
                                human_reward=human_reward,
                                goal_verified=existing["goal_verified"],
                                receipt_key=clean_receipt_key,
                                trial_id=existing["trial_id"],
                                dependence_group=existing["dependence_group"],
                                fence_token=existing["fence_token"],
                            )
                        )
                    return stored_meta
                durable_persisted = True
            elif fence_checker is not None:
                try:
                    fence_valid = bool(fence_checker())
                except Exception:
                    fence_valid = False
                if not fence_valid:
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="stale_or_invalid_fence",
                        receipt_key=clean_receipt_key,
                        trial_id=clean_trial_id,
                        fence_token=fence_token,
                        durable_persisted=False,
                    )

            accepted_outcome = StreamRecordOutcome(
                disposition="accepted",
                accepted=True,
                reason="recorded",
                trace_id=trace_id,
                receipt_key=clean_receipt_key,
                trial_id=clean_trial_id,
                fence_token=fence_token,
                durable_persisted=durable_persisted,
                stream_digest=computed_digest,
            )

            if clean_receipt_key:
                if len(self._seen_receipt_order) >= self._max_seen_receipts:
                    evicted = self._seen_receipt_order.popleft()
                    self._seen_receipt_ids.discard(evicted)
                self._seen_receipt_ids.add(clean_receipt_key)
                self._seen_receipt_order.append(clean_receipt_key)
                self._accepted_receipt_tenants[scope_quad] = trace_id
                self._accepted_receipt_meta[scope_quad] = accepted_outcome
                self._receipt_bound_scopes.setdefault(
                    clean_receipt_key, (tenant_scope, principal_scope, world_scope)
                )

            self.wake_traces.append(
                WakeTraceRecord(
                    trace_id=trace_id,
                    stream=stream_copy,
                    success=True,
                    episode_epoch=episode_epoch,
                    tenant_id=effective_tenant,
                    principal_id=principal_scope,
                    world_id=world_scope,
                    capabilities_used=caps,
                    domain=domain,
                    epistemic_modality=epistemic_modality,
                    non_executable=non_executable,
                    human_reward=human_reward,
                    goal_verified=goal_verified,
                    receipt_key=clean_receipt_key,
                    trial_id=clean_trial_id,
                    dependence_group=clean_dep_group,
                    fence_token=fence_token,
                )
            )
            return accepted_outcome

    def apply_feedback_weight(
        self,
        trace_id: str,
        reward: float,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        world_id: str | None = None,
    ) -> bool:
        """Attach or update a finite human reward weight on a scoped buffered wake trace."""
        if not math.isfinite(float(reward)):
            return False
        tenant_scope, principal_scope, world_scope = self._scope_tuple(
            tenant_id, principal_id, world_id
        )
        with self._lock:
            for rec in self.wake_traces:
                if rec.trace_id != trace_id:
                    continue
                if (str(rec.tenant_id or ""), rec.principal_id, rec.world_id) != (
                    tenant_scope,
                    principal_scope,
                    world_scope,
                ):
                    return False
                rec.human_reward = float(reward)
                if self._inbox_store is not None and rec.receipt_key:
                    self._inbox_store.update_human_reward(
                        trace_id=trace_id,
                        tenant_scope=tenant_scope,
                        principal_scope=principal_scope,
                        world_scope=world_scope,
                        reward=float(reward),
                    )
                return True
            return False

    def revoke_receipt(
        self,
        receipt_key: str,
        *,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        world_id: str | None = None,
        reason: str = "revoked",
    ) -> dict[str, Any]:
        """Revoke a receipt, purge derived wake traces/support, and invalidate dependent skills."""
        clean_rkey = receipt_key.strip() if isinstance(receipt_key, str) else ""
        if not clean_rkey:
            return {"revoked": False, "deleted_traces": [], "invalidated_skills": []}
        tenant_scope, principal_scope, world_scope = self._scope_tuple(
            tenant_id, principal_id, world_id
        )
        scope_quad = (tenant_scope, principal_scope, world_scope, clean_rkey)
        deleted_traces: set[str] = set()
        invalidated_skills: list[str] = []
        with self._lock:
            self._revoked_receipt_keys.add(scope_quad)
            self._accepted_receipt_tenants.pop(scope_quad, None)
            self._accepted_receipt_meta.pop(scope_quad, None)
            kept: list[WakeTraceRecord] = []
            for rec in self.wake_traces:
                if rec.receipt_key == clean_rkey and (
                    str(rec.tenant_id or ""),
                    rec.principal_id,
                    rec.world_id,
                ) == (tenant_scope, principal_scope, world_scope):
                    deleted_traces.add(rec.trace_id)
                else:
                    kept.append(rec)
            self.wake_traces = kept
            if self._inbox_store is not None:
                store_deleted = self._inbox_store.revoke_receipt(
                    tenant_scope=tenant_scope,
                    principal_scope=principal_scope,
                    world_scope=world_scope,
                    receipt_key=clean_rkey,
                    reason=reason,
                )
                deleted_traces.update(store_deleted)
            for sid in list(self._consolidated_trace_ids_by_skill.keys()):
                if self._consolidated_trace_ids_by_skill[sid] & deleted_traces:
                    self._consolidated_trace_ids_by_skill[sid] -= deleted_traces
                    self._skill_evidence_traces.get(sid, set()).difference_update(deleted_traces)
                    if sid in self.promoted_skills:
                        sk = self.promoted_skills.pop(sid)
                        invalidated_skills.append(sk.id)
        return {
            "revoked": True,
            "deleted_traces": sorted(deleted_traces),
            "invalidated_skills": sorted(invalidated_skills),
        }

    def record_receipt(
        self,
        receipt: ExecutionReceipt,
        source_stream: InstructionStream | None = None,
        *,
        episode_epoch: int = 0,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        world_id: str | None = None,
        human_reward: float | None = None,
        goal_verified: bool | None = None,
        require_verified_goal: bool | None = None,
        receipt_lookup: ExecutionReceiptLookup | None = None,
        require_issued_receipt: bool | None = None,
        dependence_group: str | None = None,
    ) -> StreamRecordOutcome | None:
        """Buffer a verified ExecutionReceipt + its InstructionStream from wake phase."""
        eff_lookup = receipt_lookup if receipt_lookup is not None else self._receipt_lookup
        eff_req_goal = (
            self._strict_mode if require_verified_goal is None else bool(require_verified_goal)
        )
        eff_req_issued = (
            self._strict_mode if require_issued_receipt is None else bool(require_issued_receipt)
        )
        tenant_scope, principal_scope, world_scope = self._scope_tuple(
            tenant_id, principal_id, world_id
        )
        if not isinstance(receipt, ExecutionReceipt) or not receipt.execution_id.strip():
            return StreamRecordOutcome(
                disposition="rejected", accepted=False, reason="invalid_receipt"
            )
        rkey = f"{receipt.execution_id}:{receipt.compute_certificate_hash()}"
        if eff_lookup is not None:
            if not isinstance(eff_lookup, ExecutionReceiptLookup) or not eff_lookup.verify_issued(
                receipt
            ):
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason="unissued_or_tampered_receipt",
                    receipt_key=rkey,
                    trial_id=receipt.execution_id,
                )
            rec = eff_lookup.get_issued_record(receipt.execution_id)
            if rec is not None and tenant_scope and rec[1] and rec[1] != tenant_scope:
                return StreamRecordOutcome(
                    disposition="rejected",
                    accepted=False,
                    reason="receipt_not_admissible",
                    receipt_key=rkey,
                    trial_id=receipt.execution_id,
                )
        elif eff_req_issued:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="missing_receipt_lookup",
                receipt_key=rkey,
                trial_id=receipt.execution_id,
            )
        if goal_verified is False:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="goal_not_achieved",
                receipt_key=rkey,
                trial_id=receipt.execution_id,
            )
        if eff_req_goal and goal_verified is not True:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="goal_unverified",
                receipt_key=rkey,
                trial_id=receipt.execution_id,
            )
        if receipt.execution_id in self._seen_receipt_ids:
            return StreamRecordOutcome(
                disposition="already_accepted",
                accepted=True,
                reason="duplicate_execution_id",
                receipt_key=rkey,
                trial_id=receipt.execution_id,
            )
        if receipt.success and receipt.error is None and source_stream is not None:
            return self.record_stream(
                source_stream,
                success=True,
                episode_epoch=episode_epoch,
                tenant_id=tenant_scope or None,
                principal_id=principal_scope,
                world_id=world_scope,
                capabilities_used=receipt.capabilities_used,
                human_reward=human_reward,
                goal_verified=goal_verified,
                receipt_key=rkey,
                trial_id=receipt.execution_id,
                dependence_group=dependence_group or receipt.execution_id,
            )
        return None

    @staticmethod
    def trajectory_to_stream(
        trajectory: Sequence[Any], *, episode_epoch: int = 0, abstract_surface: bool = True
    ) -> InstructionStream | None:
        """Convert a winning episodic trajectory into an allowlisted ISA v2 InstructionStream."""
        from hbllm.hcir.world.episodic.models import compress_action_trajectory

        compressed, _ = compress_action_trajectory(trajectory) if trajectory else ([], [])
        actions = compressed or [
            getattr(step, "action_id", None)
            for step in trajectory
            if getattr(step, "action_id", None) is not None
        ]
        if len(actions) < 2:
            return None

        head = actions[:6]
        instructions = [
            _make_instruction(
                Opcode.UNIFY, 5, pattern={"role": "goal", "id": "?goal_0"}, bind="$r0"
            )
        ]
        for idx, action in enumerate(head):
            capability = "motor.interact" if idx == len(head) - 1 else "motor.navigate"
            target = (
                "?goal_0" if (abstract_surface or idx == len(head) - 1) else f"step_{idx}_{action}"
            )
            instructions.append(
                _make_instruction(
                    Opcode.EXECUTE,
                    10,
                    capability=capability,
                    params={"target": target, "action": str(action)},
                )
            )
        instructions.append(_make_instruction(Opcode.RETURN, 0, **{"yield": ["$r0"]}))
        return InstructionStream(
            author="episodic_wake",
            description=f"Winning episodic trajectory epoch {episode_epoch}",
            instructions=instructions,
        )

    def ingest_episodic_trajectories(
        self,
        trajectories: Sequence[Sequence[Any]],
        *,
        episode_epoch: int = 0,
        abstract_surface: bool = True,
    ) -> int:
        """Ingest newly completed winning trajectories; advance cursor only on accepted ack."""
        added = 0
        while self._ingested_trajectory_count < len(trajectories):
            idx = self._ingested_trajectory_count
            trajectory = trajectories[idx]
            stream = self.trajectory_to_stream(
                trajectory, episode_epoch=episode_epoch, abstract_surface=abstract_surface
            )
            if stream is None:
                # Non-actionable short trajectory: skip cleanly.
                self._ingested_trajectory_count += 1
                continue
            outcome = self.record_stream(
                stream,
                success=True,
                episode_epoch=episode_epoch,
                tenant_id=self._tenant_id,
                principal_id=self._principal_id,
                world_id=self._world_id,
                dependence_group=f"episodic_traj_{episode_epoch}_{idx}",
            )
            if not outcome.accepted:
                if outcome.reason in ("quota_exceeded", "stale_or_invalid_fence"):
                    # Do NOT advance cursor when admission deferred/failed transiently.
                    break
                self._ingested_trajectory_count += 1
                continue
            self._ingested_trajectory_count += 1
            added += 1
        return added

    def _sync_cortex(self) -> None:
        if self._episodic_cortex is not None:
            trajectories = getattr(self._episodic_cortex, "successful_trajectories", None) or []
            self.ingest_episodic_trajectories(trajectories, abstract_surface=True)

    def on_boundary(self, boundary: Any) -> None:
        """Sanitize buffered traces across seeds so surface IDs/colors never poison transfer."""
        from hbllm.hcir.world.percept import resolve_boundary_flags

        if resolve_boundary_flags(boundary)[2]:
            return
        for record in self.wake_traces:
            if not record.sanitized_for_transfer:
                record.stream = sanitize_stream_for_cross_seed(record.stream)[0]
                record.sanitized_for_transfer = True
        self._sync_cortex()
        if self._tiered_workspace is not None:
            self.sleep_consolidation(self._tiered_workspace, tenant_id=self._tenant_id)

    def sleep_consolidation(
        self,
        tiered_workspace: Any | None,
        tenant_id: str | None = None,
        *,
        principal_id: str | None = None,
        world_id: str | None = None,
        max_hierarchy_passes: int = 3,
        max_pair_comparisons: int | None = None,
        deadline_s: float | None = None,
        behavior_validator: Callable[[AntiUnifiedCandidate], tuple[bool, int, int]] | None = None,
        require_behavioral_validation: bool | None = None,
        require_durable_commit: bool | None = None,
        grant: Any | None = None,
    ) -> dict[str, Any]:
        """Fold traces with pre-learned skills, anti-unify bottom-up, and commit via MDL gate."""
        self._sync_cortex()
        tenant_scope, principal_scope, world_scope = self._scope_tuple(
            tenant_id, principal_id, world_id
        )
        eff_tenant = tenant_scope or None
        eff_req_val = (
            self._strict_mode
            if require_behavioral_validation is None
            else bool(require_behavioral_validation)
        )
        eff_req_commit = (
            self._strict_mode if require_durable_commit is None else bool(require_durable_commit)
        )
        pair_budget = (
            self._max_pair_comparisons
            if max_pair_comparisons is None
            else max(1, int(max_pair_comparisons))
        )
        deadline_mono = (
            time.monotonic() + float(deadline_s)
            if deadline_s is not None and deadline_s > 0
            else None
        )

        # Strict scope isolation on wake traces: never leak null-tenant or foreign-principal traces.
        traces = [
            record
            for record in self.wake_traces
            if record.success
            and (record.human_reward is None or record.human_reward >= 0.0)
            and record.goal_verified is not False
            and (not tenant_scope or str(record.tenant_id or "") == tenant_scope)
            and (not principal_scope or record.principal_id == principal_scope)
            and (not world_scope or record.world_id == world_scope)
        ]

        known_skills = _hydrate_existing_skills(
            tiered_workspace,
            eff_tenant,
            principal_id=principal_scope,
            world_id=world_scope,
        )
        for sid, sk in self.promoted_skills.items():
            sk_tid = str(sk.scope.tenant_id or "") if sk.scope is not None else ""
            if tenant_scope and sk_tid != tenant_scope:
                continue
            sk_props = sk.properties if isinstance(sk.properties, dict) else {}
            if not bool(sk_props.get("shared", False)):
                sk_p = str(sk_props.get("principal_id", "") or "")
                sk_w = str(sk_props.get("world_id", "") or "")
                if principal_scope and sk_p and sk_p != principal_scope:
                    continue
                if world_scope and sk_w and sk_w != world_scope:
                    continue
            known_skills[sid] = sk

        newly_promoted: list[SkillNode] = []
        staged_candidates: list[SkillNode] = []
        staged_nodes: dict[str, SkillNode] = {}
        staged_active_ids: set[str] = set()
        staged_trace_ids: dict[str, set[str]] = {}
        staged_dep_groups: dict[str, set[str]] = {}
        total_mdl_gain = 0.0
        ops_by_id: dict[str, TransactionOperation] = {}
        touched_in_call: set[str] = set()
        passes_run = 0
        pairs_checked = 0
        budget_exhausted = False
        deferred_pairs = 0
        validation_rejected_ids: list[str] = []

        for _ in range(max(1, int(max_hierarchy_passes))):
            if budget_exhausted:
                break
            passes_run += 1
            skill_list = list(known_skills.values())
            skill_levels = {
                sid: int((sk.properties or {}).get("hierarchy_level", 1))
                for sid, sk in known_skills.items()
            }
            working_streams = [
                rewrite_stream_with_library(rec.stream, skill_list) if skill_list else rec.stream
                for rec in traces
            ]
            candidates: dict[str, AntiUnifiedCandidate] = {}
            matched_trace_ids: dict[str, set[str]] = {}
            matched_dep_groups: dict[str, set[str]] = {}

            for idx, stream_a in enumerate(working_streams):
                if budget_exhausted:
                    break
                trace_a_id = traces[idx].trace_id
                dep_a = traces[idx].dependence_group or traces[idx].trial_id or trace_a_id
                for j_offset, stream_b in enumerate(working_streams[idx + 1 :]):
                    if pairs_checked >= pair_budget or (
                        deadline_mono is not None and time.monotonic() >= deadline_mono
                    ):
                        budget_exhausted = True
                        total_pairs = len(working_streams) * (len(working_streams) - 1) // 2
                        deferred_pairs = max(0, total_pairs - pairs_checked)
                        break
                    pairs_checked += 1
                    trace_b = traces[idx + 1 + j_offset]
                    trace_b_id = trace_b.trace_id
                    dep_b = trace_b.dependence_group or trace_b.trial_id or trace_b_id
                    cand = anti_unify_streams(
                        stream_a,
                        stream_b,
                        strip_surface_ids=True,
                        support_count=2,
                        skill_levels=skill_levels,
                    )
                    if cand is None:
                        continue
                    cid = cand.candidate_id
                    if cid not in matched_trace_ids:
                        matched_trace_ids[cid] = {trace_a_id, trace_b_id}
                        matched_dep_groups[cid] = {dep_a, dep_b}
                        candidates[cid] = cand
                    else:
                        matched_trace_ids[cid].add(trace_a_id)
                        matched_trace_ids[cid].add(trace_b_id)
                        matched_dep_groups[cid].add(dep_a)
                        matched_dep_groups[cid].add(dep_b)
                    # Count independent dependence groups as support, not raw pair multiplicity (ADLI-005).
                    indep_sup = len(matched_dep_groups[cid])
                    prev = candidates[cid]
                    if indep_sup != prev.support_count:
                        prev.support_count = max(1, indep_sup)
                        prev.raw_cost, prev.compressed_cost, prev.mdl_gain = compute_mdl_gain(
                            prev.stream.instructions, len(prev.parameters), prev.support_count
                        )

            pass_promoted = False
            from hbllm.hcir.stream_verifier import verify_stream

            for cid, cand in candidates.items():
                if cand.mdl_gain < self.min_mdl_gain:
                    continue
                if any(
                    iss.severity == "error"
                    for iss in verify_stream(cand.stream, parameters=cand.parameters)
                ):
                    continue
                skill_id = f"skill_ws_{cid}"
                if skill_id in touched_in_call:
                    continue
                cand_traces = matched_trace_ids.get(cid, set())
                cand_deps = matched_dep_groups.get(cid, set())
                prior_traces = self._consolidated_trace_ids_by_skill.get(skill_id, set())
                new_traces = cand_traces - prior_traces
                if skill_id in self.promoted_skills:
                    if not new_traces:
                        continue
                    existing = self.promoted_skills[skill_id]
                    existing_props = dict(existing.properties or {})
                    new_sup = int(existing_props.get("unique_training_support", 0)) + len(
                        new_traces
                    )
                    existing_props["unique_training_support"] = new_sup
                    existing_props["support_count"] = new_sup
                    existing_props["evidence_trace_ids"] = sorted(
                        set(existing_props.get("evidence_trace_ids", ())) | cand_traces
                    )
                    existing_props["dependence_groups"] = sorted(
                        set(existing_props.get("dependence_groups", ())) | cand_deps
                    )
                    node = existing.model_copy(update={"properties": existing_props})
                    staged_active_ids.add(node.id)
                elif skill_id in known_skills:
                    if not new_traces:
                        continue
                    existing = known_skills[skill_id]
                    existing_props = dict(existing.properties or {})
                    new_sup = int(existing_props.get("unique_training_support", 0)) + len(
                        new_traces
                    )
                    existing_props["unique_training_support"] = new_sup
                    existing_props["support_count"] = new_sup
                    existing_props["evidence_trace_ids"] = sorted(
                        set(existing_props.get("evidence_trace_ids", ())) | cand_traces
                    )
                    existing_props["dependence_groups"] = sorted(
                        set(existing_props.get("dependence_groups", ())) | cand_deps
                    )
                    node = existing.model_copy(update={"properties": existing_props})
                    staged_active_ids.add(node.id)
                    pass_promoted = True
                else:
                    # Behavioral validation gate (ADLI-003)
                    val_ok = False
                    val_pos = 0
                    val_neg = 0
                    if behavior_validator is not None:
                        v_res = behavior_validator(cand)
                        val_ok, val_pos, val_neg = bool(v_res[0]), int(v_res[1]), int(v_res[2])
                        if not val_ok:
                            validation_rejected_ids.append(skill_id)
                    elif not eff_req_val:
                        # Compatibility mode stages ACTIVE only when caller did not mandate strict validation;
                        # still marks behavioral_validated=False and keeps honest Beta posterior.
                        val_ok = False
                    eff_lc = (
                        NodeLifecycle.ACTIVE
                        if (val_ok or (not eff_req_val and behavior_validator is None))
                        else NodeLifecycle.OBSERVED
                    )
                    node = cand.to_skill_node(
                        tenant_id=eff_tenant,
                        principal_id=principal_scope,
                        world_id=world_scope,
                        behavioral_validated=val_ok,
                        validation_positive=val_pos,
                        validation_negative=val_neg,
                        lifecycle=eff_lc,
                        evidence_trace_ids=sorted(cand_traces),
                        dependence_groups=sorted(cand_deps),
                    )
                    if eff_lc == NodeLifecycle.ACTIVE:
                        newly_promoted.append(node)
                        staged_active_ids.add(node.id)
                        total_mdl_gain += cand.mdl_gain
                        pass_promoted = True
                    else:
                        staged_candidates.append(node)

                touched_in_call.add(node.id)
                if node.lifecycle == NodeLifecycle.ACTIVE:
                    known_skills[node.id] = node
                staged_nodes[node.id] = node
                staged_trace_ids[node.id] = set(cand_traces)
                staged_dep_groups[node.id] = set(cand_deps)
                ops_by_id[node.id] = TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=node.id,
                    node_data=node.model_dump(),
                )

            if not pass_promoted:
                break

        ops = list(ops_by_id.values())
        commit_ok = True
        if ops and tiered_workspace is None and eff_req_commit:
            commit_ok = False
        committed_tiers: list[tuple[Any, str]] = []
        failed_rollbacks: list[dict[str, str]] = []
        intent_id = f"pub_{uuid.uuid4().hex[:12]}"
        payload_digest = hashlib.sha256(
            json.dumps(sorted(staged_nodes.keys())).encode()
        ).hexdigest()

        if ops and tiered_workspace is not None:
            if self._inbox_store is not None:
                self._inbox_store.record_publication_intent(
                    intent_id=intent_id,
                    tenant_scope=tenant_scope,
                    principal_scope=principal_scope,
                    world_scope=world_scope,
                    payload_digest=payload_digest,
                    status="pending",
                    skill_ids=sorted(staged_nodes.keys()),
                )
            effective_grant = (
                grant if grant is not None else getattr(tiered_workspace, "system_grant", None)
            )
            brain = getattr(tiered_workspace, "brain", None)
            persistent = getattr(tiered_workspace, "persistent", None)
            targets = (
                (brain, persistent)
                if (brain is not None and persistent is not None)
                else (tiered_workspace,)
            )
            tier_acks: list[str] = []
            for ws in targets:
                if hasattr(ws, "commit_operations"):
                    try:
                        res = ws.commit_operations(
                            ops,
                            author="library_learner",
                            grant=effective_grant,
                            tenant_id=eff_tenant,
                        )
                        if getattr(res, "is_committed", False) is True:
                            tx_id = str(getattr(res, "id", ""))
                            committed_tiers.append((ws, tx_id))
                            tier_acks.append(f"{getattr(ws, 'tier', 'workspace')}:{tx_id}")
                            continue
                        commit_ok = False
                        logger.warning(
                            "LibraryLearner tier commit rejected on %s; rolling back prior tiers",
                            getattr(ws, "tier", "workspace"),
                        )
                    except Exception as exc:
                        commit_ok = False
                        logger.warning(
                            "LibraryLearner tier commit raised on %s (%s); rolling back prior tiers",
                            getattr(ws, "tier", "workspace"),
                            exc,
                        )
                    for prev_ws, prev_tx_id in reversed(committed_tiers):
                        tier_label = str(getattr(prev_ws, "tier", "workspace"))
                        tm_prev = getattr(prev_ws, "transaction_manager", None)
                        if not prev_tx_id or tm_prev is None:
                            reason = f"missing transaction_manager or tx_id on tier {tier_label}"
                            failed_rollbacks.append(
                                {"tx_id": prev_tx_id, "tier": tier_label, "reason": reason}
                            )
                            continue
                        try:
                            rb_res = tm_prev.rollback(
                                prev_tx_id,
                                reason="library_learner_multitier_rollback",
                            )
                            if rb_res is None or getattr(rb_res, "is_committed", False) is not True:
                                status_str = str(getattr(rb_res, "status", "none"))
                                reason = f"rollback of tx {prev_tx_id} on {tier_label} did not commit (status={status_str})"
                                failed_rollbacks.append(
                                    {"tx_id": prev_tx_id, "tier": tier_label, "reason": reason}
                                )
                                logger.error("LibraryLearner %s", reason)
                                mark_q = getattr(tm_prev, "mark_quarantined", None)
                                if callable(mark_q):
                                    mark_q(reason)
                        except Exception as rb_exc:
                            reason = f"rollback of tx {prev_tx_id} on {tier_label} raised: {rb_exc}"
                            failed_rollbacks.append(
                                {"tx_id": prev_tx_id, "tier": tier_label, "reason": reason}
                            )
                            logger.warning(
                                "LibraryLearner rollback of tx %s failed: %s",
                                prev_tx_id,
                                rb_exc,
                            )
                            mark_q = getattr(tm_prev, "mark_quarantined", None)
                            if callable(mark_q):
                                mark_q(reason)
                    break
            if (
                commit_ok
                and brain is not None
                and persistent is not None
                and hasattr(tiered_workspace, "notify_commit")
            ):
                tiered_workspace.notify_commit()
            if self._inbox_store is not None:
                self._inbox_store.record_publication_intent(
                    intent_id=intent_id,
                    tenant_scope=tenant_scope,
                    principal_scope=principal_scope,
                    world_scope=world_scope,
                    payload_digest=payload_digest,
                    status="published"
                    if commit_ok
                    else ("quarantined" if failed_rollbacks else "rolled_back"),
                    skill_ids=sorted(staged_nodes.keys()),
                    tier_acks=tier_acks,
                )

        if commit_ok:
            new_consolidated: list[tuple[str, str, str, str, str, str]] = []
            for sid in staged_nodes:
                tids = self._consolidated_trace_ids_by_skill.get(sid, set())
                dep_label = ",".join(sorted(staged_dep_groups.get(sid, set())))
                for tid in staged_trace_ids.get(sid, set()):
                    if tid not in tids:
                        new_consolidated.append(
                            (sid, tid, tenant_scope, principal_scope, world_scope, dep_label)
                        )
            if self._inbox_store is not None and new_consolidated:
                self._inbox_store.record_consolidated_traces(new_consolidated)
            for sid, node in staged_nodes.items():
                if sid in staged_active_ids:
                    self.promoted_skills[sid] = node
                tids = self._consolidated_trace_ids_by_skill.setdefault(sid, set())
                tids.update(staged_trace_ids.get(sid, set()))
                self._skill_evidence_traces.setdefault(sid, set()).update(
                    staged_trace_ids.get(sid, set())
                )
        else:
            newly_promoted = []
            staged_candidates = []
            total_mdl_gain = 0.0

        self.consolidation_runs += 1
        max_level = max(
            (int((sk.properties or {}).get("hierarchy_level", 1)) for sk in newly_promoted),
            default=1 if self.promoted_skills else 0,
        )
        return {
            "promoted_count": len(newly_promoted),
            "candidate_count": len(staged_candidates),
            "validation_rejected_ids": validation_rejected_ids,
            "total_skills": len(self.promoted_skills),
            "skill_ids": [skill.id for skill in newly_promoted],
            "candidate_skill_ids": [skill.id for skill in staged_candidates],
            "total_mdl_gain": round(total_mdl_gain, 4),
            "traces_processed": len(traces),
            "pairs_checked": pairs_checked,
            "deferred_pairs": deferred_pairs,
            "budget_exhausted": budget_exhausted,
            "max_hierarchy_level": max_level,
            "hierarchy_passes": passes_run,
            "commit_rejected": not commit_ok,
            "rollback_failed": bool(failed_rollbacks),
            "failed_rollbacks": failed_rollbacks,
        }


WakeSleepLibraryLearner = LibraryLearner

__all__ = [
    "AntiUnifiedCandidate",
    "LibraryLearner",
    "StreamRecordDisposition",
    "StreamRecordOutcome",
    "WakeSleepLibraryLearner",
    "WakeTraceRecord",
    "anti_unify_streams",
    "compute_mdl_gain",
    "instruction_dl",
    "rewrite_stream_with_library",
    "sanitize_stream_for_cross_seed",
    "stream_dl",
]
