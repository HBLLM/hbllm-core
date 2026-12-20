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
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.nodes import HCIRNodeType
from hbllm.hcir.receipt import ExecutionReceipt
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import EpistemicModality, Provenance, Scope
from hbllm.persistence.sqlite_profiles import open_connection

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
    capabilities_used: list[str] = field(default_factory=list)
    sanitized_for_transfer: bool = False
    domain: str = ""
    epistemic_modality: EpistemicModality = EpistemicModality.OBSERVED
    non_executable: bool = False
    human_reward: float | None = None
    receipt_key: str | None = None
    trial_id: str | None = None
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

    def to_skill_node(self, tenant_id: str | None = None) -> SkillNode:
        """Materialize candidate as a homoiconic executable `SkillNode`."""
        description = (
            f"Wake-sleep macro '{self.skill_name}' "
            f"(level={self.hierarchy_level}, support={self.support_count}, mdl={self.mdl_gain:.2f})"
        )
        tags = ["wake_sleep_macro", "anti_unified", self.skill_name]
        if self.hierarchy_level > 1:
            tags.append("composed_skill")
        return SkillNode(
            id=f"skill_ws_{self.candidate_id}",
            skill_name=self.skill_name,
            description=description,
            parameters=list(self.parameters),
            precondition_pattern=dict(self.precondition_pattern),
            postcondition_pattern=dict(self.postcondition_pattern),
            bytecode_stream=self.stream.model_dump(),
            alpha_success=1.0 + float(self.support_count),
            beta_failure=1.0,
            success_rate=1.0,
            invocation_count=self.support_count,
            lifecycle=NodeLifecycle.ACTIVE,
            provenance=Provenance(created_by="library_learner"),
            scope=Scope(tenant_id=tenant_id) if tenant_id else Scope(),
            tags=tags,
            properties={
                "candidate_id": self.candidate_id,
                "mdl_gain": self.mdl_gain,
                "support_count": self.support_count,
                "hierarchy_level": self.hierarchy_level,
                "callee_skills": list(self.callee_skills),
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


def _hydrate_existing_skills(
    tiered_workspace: Any | None,
    tenant_id: str | None = None,
) -> dict[str, SkillNode]:
    """Load active consolidated ``SkillNode``s from ``persistent`` and ``brain`` tiers."""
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
            node_tid = node.scope.tenant_id if node.scope is not None else None
            if tenant_id and node_tid is not None and node_tid != tenant_id:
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
        min_mdl_gain: float = 0.01,
        ledger_db_path: str | Path | None = None,
    ) -> None:
        self._tiered_workspace = tiered_workspace
        self._tenant_id = tenant_id
        self.min_mdl_gain = min_mdl_gain
        self._episodic_cortex: Any | None = None
        self._ingested_trajectory_count: int = 0
        self._lock = threading.RLock()
        self.wake_traces: list[WakeTraceRecord] = []
        self.promoted_skills: dict[str, SkillNode] = {}
        self.consolidation_runs: int = 0
        self._seen_receipt_ids: set[str] = set()
        self._seen_receipt_order: deque[str] = deque()
        self._max_seen_receipts: int = 4096
        self._accepted_receipt_tenants: dict[tuple[str, str], str] = {}
        self._accepted_receipt_meta: dict[tuple[str, str], StreamRecordOutcome] = {}
        self._receipt_bound_tenants: dict[str, str] = {}
        self._consolidated_trace_ids_by_skill: dict[str, set[str]] = {}
        self._ledger_db_path: Path | None = (
            Path(ledger_db_path) if ledger_db_path is not None else None
        )
        if self._ledger_db_path is not None:
            self._init_inbox_ledger()
            self.hydrate_inbox()

    def _connect_inbox(self) -> Any:
        assert self._ledger_db_path is not None
        return open_connection(self._ledger_db_path, profile="event_log", isolation_level=None)

    def _init_inbox_ledger(self) -> None:
        if self._ledger_db_path is None:
            return
        self._ledger_db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect_inbox()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learner_wake_inbox (
                    tenant_scope TEXT NOT NULL DEFAULT '',
                    receipt_key TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    trial_id TEXT NOT NULL DEFAULT '',
                    fence_token INTEGER,
                    stream_digest TEXT NOT NULL DEFAULT '',
                    domain TEXT NOT NULL DEFAULT '',
                    episode_epoch INTEGER NOT NULL DEFAULT 0,
                    capabilities_json TEXT NOT NULL DEFAULT '[]',
                    epistemic_modality TEXT NOT NULL DEFAULT 'observed',
                    human_reward REAL,
                    stream_json TEXT NOT NULL,
                    accepted_at REAL NOT NULL,
                    PRIMARY KEY (tenant_scope, receipt_key)
                )
                """
            )
            cols = {
                row[1] for row in conn.execute("PRAGMA table_info(learner_wake_inbox)").fetchall()
            }
            if "stream_digest" not in cols:
                conn.execute(
                    "ALTER TABLE learner_wake_inbox ADD COLUMN stream_digest TEXT NOT NULL DEFAULT ''"
                )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_learner_inbox_receipt "
                "ON learner_wake_inbox (tenant_scope, receipt_key)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learner_consolidated_traces (
                    skill_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    consolidated_at REAL NOT NULL,
                    PRIMARY KEY (skill_id, trace_id)
                )
                """
            )

    def hydrate_inbox(self) -> int:
        """Reload durable wake traces and consolidation state from SQLite after restart."""
        if self._ledger_db_path is None:
            return 0
        loaded = 0
        with self._lock:
            with closing(self._connect_inbox()) as conn:
                rows = conn.execute(
                    "SELECT tenant_scope, receipt_key, trace_id, trial_id, fence_token, domain, "
                    "episode_epoch, capabilities_json, epistemic_modality, human_reward, stream_json, "
                    "stream_digest "
                    "FROM learner_wake_inbox ORDER BY accepted_at ASC, trace_id ASC"
                ).fetchall()
                consolidated_rows = conn.execute(
                    "SELECT skill_id, trace_id FROM learner_consolidated_traces"
                ).fetchall()
            for skill_id, trace_id in consolidated_rows:
                self._consolidated_trace_ids_by_skill.setdefault(str(skill_id), set()).add(
                    str(trace_id)
                )
            for row in rows:
                tenant_scope = str(row[0] or "")
                rkey = str(row[1])
                tid_key = (tenant_scope, rkey)
                if tid_key in self._accepted_receipt_tenants:
                    continue
                trace_id = str(row[2])
                stream = InstructionStream.model_validate_json(str(row[10]))
                s_digest = str(row[11] or "") or hashlib.sha256(str(row[10]).encode()).hexdigest()
                caps = list(json.loads(str(row[7] or "[]")))
                modality = EpistemicModality(str(row[8] or EpistemicModality.OBSERVED.value))
                tenant_val = tenant_scope or None
                fence_val = int(row[4]) if row[4] is not None else None
                trial_val = str(row[3]) if row[3] else None
                self._accepted_receipt_tenants[tid_key] = trace_id
                self._accepted_receipt_meta[tid_key] = StreamRecordOutcome(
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
                self._receipt_bound_tenants.setdefault(rkey, tenant_scope)
                self._seen_receipt_ids.add(rkey)
                self.wake_traces.append(
                    WakeTraceRecord(
                        trace_id=trace_id,
                        stream=stream,
                        success=True,
                        episode_epoch=int(row[6] or 0),
                        tenant_id=tenant_val,
                        capabilities_used=caps,
                        domain=str(row[5] or ""),
                        epistemic_modality=modality,
                        non_executable=False,
                        human_reward=float(row[9]) if row[9] is not None else None,
                        receipt_key=rkey,
                        trial_id=trial_val,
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

    def query_receipt_status(
        self,
        receipt_key: str,
        *,
        tenant_id: str | None = None,
    ) -> StreamRecordOutcome:
        """Query authoritative durable/in-memory acceptance state for a receipt key."""
        clean_rkey = receipt_key.strip() if isinstance(receipt_key, str) else ""
        if not clean_rkey:
            return StreamRecordOutcome(
                disposition="rejected",
                accepted=False,
                reason="empty_receipt_key",
            )
        effective_tenant = tenant_id if tenant_id is not None else self._tenant_id
        tenant_scope = str(effective_tenant or "")
        with self._lock:
            if self._ledger_db_path is not None:
                with closing(self._connect_inbox()) as conn:
                    row = conn.execute(
                        "SELECT trace_id, tenant_scope, trial_id, fence_token, stream_digest, stream_json "
                        "FROM learner_wake_inbox WHERE receipt_key = ?",
                        (clean_rkey,),
                    ).fetchone()
                if row is not None:
                    row_tid = str(row[1] or "")
                    if tenant_scope and row_tid and row_tid != tenant_scope:
                        return StreamRecordOutcome(
                            disposition="rejected",
                            accepted=False,
                            reason="tenant_mismatch_for_receipt",
                            receipt_key=clean_rkey,
                        )
                    s_dig = str(row[4] or "") or hashlib.sha256(str(row[5]).encode()).hexdigest()
                    return StreamRecordOutcome(
                        disposition="already_accepted",
                        accepted=True,
                        reason="durable_inbox_hit",
                        trace_id=str(row[0]),
                        receipt_key=clean_rkey,
                        trial_id=str(row[2] or "") or None,
                        fence_token=int(row[3]) if row[3] is not None else None,
                        durable_persisted=True,
                        stream_digest=s_dig,
                    )
                return StreamRecordOutcome(
                    disposition="unknown",
                    accepted=False,
                    reason="not_present_in_durable_inbox",
                    receipt_key=clean_rkey,
                )
            cached = self._accepted_receipt_meta.get((tenant_scope, clean_rkey))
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
                reason="not_present",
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
        capabilities_used: Sequence[str] = (),
        domain: str = "",
        epistemic_modality: EpistemicModality = EpistemicModality.OBSERVED,
        non_executable: bool = False,
        human_reward: float | None = None,
        receipt_key: str | None = None,
        trial_id: str | None = None,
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
        effective_tenant = tenant_id if tenant_id is not None else self._tenant_id
        tenant_scope = str(effective_tenant or "")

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
                bound_owner_tenant = self._receipt_bound_tenants.get(clean_receipt_key)
                if bound_owner_tenant is not None and bound_owner_tenant != tenant_scope:
                    return StreamRecordOutcome(
                        disposition="rejected",
                        accepted=False,
                        reason="tenant_mismatch_for_receipt",
                        receipt_key=clean_receipt_key,
                        trial_id=clean_trial_id,
                        fence_token=fence_token,
                    )
                cached_meta = self._accepted_receipt_meta.get((tenant_scope, clean_receipt_key))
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

            caps = list(capabilities_used) or [
                str(ins.params["capability"])
                for ins in stream.instructions
                if ins.opcode == Opcode.EXECUTE and "capability" in ins.params
            ]
            trace_id = f"wt_{len(self.wake_traces)}_{uuid.uuid4().hex[:6]}"
            durable_persisted = False

            if self._ledger_db_path is not None and clean_receipt_key:
                now_ts = time.time()
                with closing(self._connect_inbox()) as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        row = conn.execute(
                            "SELECT trace_id, tenant_scope, trial_id, fence_token, stream_digest, stream_json "
                            "FROM learner_wake_inbox WHERE receipt_key = ?",
                            (clean_receipt_key,),
                        ).fetchone()
                        if row is not None:
                            row_trace_id = str(row[0])
                            row_tenant = str(row[1] or "")
                            row_trial = str(row[2] or "") or None
                            row_fence = int(row[3]) if row[3] is not None else None
                            row_digest = (
                                str(row[4] or "")
                                or hashlib.sha256(str(row[5]).encode()).hexdigest()
                            )
                            conn.execute("COMMIT")
                            if row_tenant != tenant_scope:
                                return StreamRecordOutcome(
                                    disposition="rejected",
                                    accepted=False,
                                    reason="tenant_mismatch_for_receipt",
                                    receipt_key=clean_receipt_key,
                                    trial_id=clean_trial_id,
                                    fence_token=fence_token,
                                    durable_persisted=True,
                                    stream_digest=row_digest,
                                )
                            if row_digest != computed_digest:
                                return StreamRecordOutcome(
                                    disposition="rejected",
                                    accepted=False,
                                    reason="stream_digest_mismatch_for_receipt",
                                    receipt_key=clean_receipt_key,
                                    trial_id=row_trial,
                                    fence_token=row_fence,
                                    durable_persisted=True,
                                    stream_digest=row_digest,
                                )
                            stored_meta = StreamRecordOutcome(
                                disposition="already_accepted",
                                accepted=True,
                                reason="duplicate_receipt_key",
                                trace_id=row_trace_id,
                                receipt_key=clean_receipt_key,
                                trial_id=row_trial,
                                fence_token=row_fence,
                                durable_persisted=True,
                                stream_digest=row_digest,
                            )
                            self._accepted_receipt_tenants[(tenant_scope, clean_receipt_key)] = (
                                row_trace_id
                            )
                            self._accepted_receipt_meta[(tenant_scope, clean_receipt_key)] = (
                                stored_meta
                            )
                            self._receipt_bound_tenants.setdefault(clean_receipt_key, tenant_scope)
                            if not any(wt.trace_id == row_trace_id for wt in self.wake_traces):
                                self.wake_traces.append(
                                    WakeTraceRecord(
                                        trace_id=row_trace_id,
                                        stream=InstructionStream.model_validate_json(str(row[5])),
                                        success=True,
                                        episode_epoch=episode_epoch,
                                        tenant_id=effective_tenant,
                                        capabilities_used=caps,
                                        domain=domain,
                                        epistemic_modality=epistemic_modality,
                                        non_executable=non_executable,
                                        human_reward=human_reward,
                                        receipt_key=clean_receipt_key,
                                        trial_id=row_trial,
                                        fence_token=row_fence,
                                    )
                                )
                            return stored_meta

                        if fence_checker is not None:
                            try:
                                fence_valid = bool(fence_checker())
                            except Exception:
                                fence_valid = False
                            if not fence_valid:
                                conn.execute("ROLLBACK")
                                return StreamRecordOutcome(
                                    disposition="rejected",
                                    accepted=False,
                                    reason="stale_or_invalid_fence",
                                    receipt_key=clean_receipt_key,
                                    trial_id=clean_trial_id,
                                    fence_token=fence_token,
                                    durable_persisted=False,
                                )

                        try:
                            conn.execute(
                                "INSERT INTO learner_wake_inbox "
                                "(tenant_scope, receipt_key, trace_id, trial_id, fence_token, stream_digest, "
                                "domain, episode_epoch, capabilities_json, epistemic_modality, human_reward, "
                                "stream_json, accepted_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                (
                                    tenant_scope,
                                    clean_receipt_key,
                                    trace_id,
                                    clean_trial_id or "",
                                    fence_token,
                                    computed_digest,
                                    domain,
                                    int(episode_epoch),
                                    json.dumps(caps),
                                    epistemic_modality.value,
                                    float(human_reward) if human_reward is not None else None,
                                    stream_json_str,
                                    now_ts,
                                ),
                            )
                            conn.execute("COMMIT")
                            durable_persisted = True
                        except sqlite3.IntegrityError:
                            conn.execute("ROLLBACK")
                            return self.query_receipt_status(
                                clean_receipt_key, tenant_id=effective_tenant
                            )
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise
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
                self._accepted_receipt_tenants[(tenant_scope, clean_receipt_key)] = trace_id
                self._accepted_receipt_meta[(tenant_scope, clean_receipt_key)] = accepted_outcome
                self._receipt_bound_tenants.setdefault(clean_receipt_key, tenant_scope)

            self.wake_traces.append(
                WakeTraceRecord(
                    trace_id=trace_id,
                    stream=stream_copy,
                    success=True,
                    episode_epoch=episode_epoch,
                    tenant_id=effective_tenant,
                    capabilities_used=caps,
                    domain=domain,
                    epistemic_modality=epistemic_modality,
                    non_executable=non_executable,
                    human_reward=human_reward,
                    receipt_key=clean_receipt_key,
                    trial_id=clean_trial_id,
                    fence_token=fence_token,
                )
            )
            return accepted_outcome

    def apply_feedback_weight(self, trace_id: str, reward: float) -> bool:
        """Attach or update a human reward weight on a buffered wake trace."""
        with self._lock:
            for rec in self.wake_traces:
                if rec.trace_id == trace_id:
                    rec.human_reward = float(reward)
                    if self._ledger_db_path is not None and rec.receipt_key:
                        with closing(self._connect_inbox()) as conn:
                            conn.execute("BEGIN IMMEDIATE")
                            try:
                                conn.execute(
                                    "UPDATE learner_wake_inbox SET human_reward = ? WHERE trace_id = ?",
                                    (float(reward), trace_id),
                                )
                                conn.execute("COMMIT")
                            except Exception:
                                conn.execute("ROLLBACK")
                                raise
                    return True
            return False

    def record_receipt(
        self,
        receipt: ExecutionReceipt,
        source_stream: InstructionStream | None = None,
        *,
        episode_epoch: int = 0,
        tenant_id: str | None = None,
        human_reward: float | None = None,
    ) -> StreamRecordOutcome | None:
        """Buffer a successful ExecutionReceipt + its InstructionStream from wake phase."""
        if receipt.execution_id in self._seen_receipt_ids:
            return StreamRecordOutcome(
                disposition="already_accepted",
                accepted=True,
                reason="duplicate_execution_id",
                receipt_key=f"{receipt.execution_id}:{receipt.compute_certificate_hash()}",
                trial_id=receipt.execution_id,
            )
        if receipt.success and source_stream is not None:
            rkey = f"{receipt.execution_id}:{receipt.compute_certificate_hash()}"
            return self.record_stream(
                source_stream,
                success=True,
                episode_epoch=episode_epoch,
                tenant_id=tenant_id,
                capabilities_used=receipt.capabilities_used,
                human_reward=human_reward,
                receipt_key=rkey,
                trial_id=receipt.execution_id,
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
        """Ingest newly completed winning trajectories from HippocampalEpisodicCortex."""
        added = 0
        while self._ingested_trajectory_count < len(trajectories):
            trajectory = trajectories[self._ingested_trajectory_count]
            self._ingested_trajectory_count += 1
            stream = self.trajectory_to_stream(
                trajectory, episode_epoch=episode_epoch, abstract_surface=abstract_surface
            )
            if stream is not None:
                self.record_stream(
                    stream, success=True, episode_epoch=episode_epoch, tenant_id=self._tenant_id
                )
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
        max_hierarchy_passes: int = 3,
        grant: Any | None = None,
    ) -> dict[str, Any]:
        """Fold traces with pre-learned skills, anti-unify bottom-up, and commit via MDL gate."""
        self._sync_cortex()
        eff_tenant = tenant_id or self._tenant_id
        traces = [
            record
            for record in self.wake_traces
            if record.success
            and (record.human_reward is None or record.human_reward >= 0.0)
            and (not eff_tenant or record.tenant_id is None or record.tenant_id == eff_tenant)
        ]

        known_skills = _hydrate_existing_skills(tiered_workspace, eff_tenant)
        known_skills.update(self.promoted_skills)

        newly_promoted: list[SkillNode] = []
        staged_nodes: dict[str, SkillNode] = {}
        staged_trace_ids: dict[str, set[str]] = {}
        total_mdl_gain = 0.0
        ops_by_id: dict[str, TransactionOperation] = {}
        touched_in_call: set[str] = set()
        passes_run = 0

        for _ in range(max(1, int(max_hierarchy_passes))):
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

            for idx, stream_a in enumerate(working_streams):
                trace_a_id = traces[idx].trace_id
                for j_offset, stream_b in enumerate(working_streams[idx + 1 :]):
                    trace_b_id = traces[idx + 1 + j_offset].trace_id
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
                        candidates[cid] = cand
                    else:
                        matched_trace_ids[cid].add(trace_a_id)
                        matched_trace_ids[cid].add(trace_b_id)
                        prev = candidates[cid]
                        unique_sup = len(matched_trace_ids[cid])
                        if unique_sup != prev.support_count:
                            prev.support_count = unique_sup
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
                prior_traces = self._consolidated_trace_ids_by_skill.get(skill_id, set())
                new_traces = cand_traces - prior_traces
                if skill_id in self.promoted_skills:
                    if not new_traces:
                        continue
                    existing = self.promoted_skills[skill_id]
                    node = existing.model_copy(
                        update={
                            "alpha_success": existing.alpha_success + float(len(new_traces)),
                            "invocation_count": existing.invocation_count + len(new_traces),
                        }
                    )
                elif skill_id in known_skills:
                    if not new_traces:
                        continue
                    existing = known_skills[skill_id]
                    node = existing.model_copy(
                        update={
                            "alpha_success": existing.alpha_success + float(len(new_traces)),
                            "invocation_count": existing.invocation_count + len(new_traces),
                        }
                    )
                    pass_promoted = True
                else:
                    node = cand.to_skill_node(tenant_id=eff_tenant)
                    newly_promoted.append(node)
                    total_mdl_gain += cand.mdl_gain
                    pass_promoted = True

                touched_in_call.add(node.id)
                known_skills[node.id] = node
                staged_nodes[node.id] = node
                staged_trace_ids[node.id] = set(cand_traces)
                ops_by_id[node.id] = TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=node.id,
                    node_data=node.model_dump(),
                )

            if not pass_promoted:
                break

        ops = list(ops_by_id.values())
        commit_ok = True
        committed_tiers: list[tuple[Any, str]] = []
        failed_rollbacks: list[dict[str, str]] = []
        if ops and tiered_workspace is not None:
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
                            committed_tiers.append((ws, str(getattr(res, "id", ""))))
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

        if commit_ok:
            new_consolidated: list[tuple[str, str]] = []
            for sid in staged_nodes:
                tids = self._consolidated_trace_ids_by_skill.get(sid, set())
                for tid in staged_trace_ids.get(sid, set()):
                    if tid not in tids:
                        new_consolidated.append((sid, tid))
            if self._ledger_db_path is not None and new_consolidated:
                now_c = time.time()
                with closing(self._connect_inbox()) as conn:
                    conn.execute("BEGIN IMMEDIATE")
                    try:
                        conn.executemany(
                            "INSERT OR IGNORE INTO learner_consolidated_traces "
                            "(skill_id, trace_id, consolidated_at) VALUES (?, ?, ?)",
                            [(sid, tid, now_c) for sid, tid in new_consolidated],
                        )
                        conn.execute("COMMIT")
                    except Exception:
                        conn.execute("ROLLBACK")
                        raise
            for sid, node in staged_nodes.items():
                self.promoted_skills[sid] = node
                tids = self._consolidated_trace_ids_by_skill.setdefault(sid, set())
                tids.update(staged_trace_ids.get(sid, set()))
                if len(tids) > 512:
                    self._consolidated_trace_ids_by_skill[sid] = set(sorted(tids)[-512:])
        else:
            newly_promoted = []
            total_mdl_gain = 0.0

        self.consolidation_runs += 1
        max_level = max(
            (int((sk.properties or {}).get("hierarchy_level", 1)) for sk in newly_promoted),
            default=1 if self.promoted_skills else 0,
        )
        return {
            "promoted_count": len(newly_promoted),
            "total_skills": len(self.promoted_skills),
            "skill_ids": [skill.id for skill in newly_promoted],
            "total_mdl_gain": round(total_mdl_gain, 4),
            "traces_processed": len(traces),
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
