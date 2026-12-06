"""Language- and Domain-Independent Process-to-Code Compiler & Closed-Loop Verifier.

Provides:
1. ``ProcessWorkflow`` / ``ProcessStep`` — universal symbolic control-flow & dataflow IR
   derived cleanly from ISA v2 ``SkillNode`` bytecodes, topological ``HCIR`` causal/dependency
   subgraphs, structured schemas, or declarative procedural rules (zero domain priors).
2. ``LanguageEmissionProfile`` — purely declarative, homoiconic syntax/runtime descriptors
   stored inside ``TieredWorkspace`` as ``ConceptNode(domain='language_emission_profile')``.
   Core contains zero hardcoded syntax rules for any programming language.
3. ``ProcessToCodeCompiler`` — lowers any ``ProcessWorkflow`` through any
   ``LanguageEmissionProfile`` using literal-brace-safe ``{{slot}}`` substitution to emit
   complete runnable source artifacts and test harnesses.
4. ``ProcessUnitSynthesizer`` & ``SandboxedProcessVerifier`` — plugs directly into
   ``OutputCompiler`` for closed-loop synthesis, OS-sandboxed execution, and repair.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import tempfile
import threading
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import ConceptNode, ConstraintNode, HCIREdgeType, SkillNode
from hbllm.hcir.kernel.subprocess_sandbox import run_sandboxed_command
from hbllm.hcir.nodes import NodeLifecycle
from hbllm.hcir.planning.contract_registry import ContractKind, ContractViolation
from hbllm.hcir.planning.output_compiler import (
    ArtifactUnitSpec,
    DeterministicArtifactSynthesizer,
    SynthesisContext,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

_SLOT_RE = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")
_SAFE_IDENT_RE = re.compile(r"[^a-zA-Z0-9_]+")
_CLAUSE_IF_RE = re.compile(
    r"^if\s+(.+?)\s+then\s+(.+?)(?:\s+else\s+(.+))?$",
    re.IGNORECASE,
)
_CLAUSE_LOOP_RE = re.compile(
    r"^(?:for\s+each|foreach)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+in\s+(.+?):\s*(.+)$",
    re.IGNORECASE,
)
_CLAUSE_ASSERT_RE = re.compile(r"^(?:ensure|assert|verify)\s+(.+)$", re.IGNORECASE)
_CLAUSE_ASSIGN_RE = re.compile(
    r"^(?:set\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(.+)$",
    re.IGNORECASE,
)
_CLAUSE_RETURN_RE = re.compile(r"^return\s+(.+)$", re.IGNORECASE)


def _sanitize_ident(raw: str, default: str = "step") -> str:
    cleaned = _SAFE_IDENT_RE.sub("_", raw.strip()).strip("_").lower()
    if not cleaned:
        return default
    if cleaned[0].isdigit():
        return f"{default}_{cleaned}"
    return cleaned


def _render_template(template: str, slots: Mapping[str, str]) -> str:
    """Substitute ``{{key}}`` tokens while keeping single ``{`` / ``}`` untouched."""
    if not template:
        return ""
    return _SLOT_RE.sub(lambda m: slots.get(m.group(1), ""), template)


class StepKind(StrEnum):
    """Universal, language-independent operational step primitives."""

    SEQUENCE = "sequence"
    ASSIGN = "assign"
    TRANSFORM = "transform"
    INVOKE = "invoke"
    BRANCH = "branch"
    LOOP = "loop"
    ASSERT_INVARIANT = "assert_invariant"
    PARALLEL = "parallel"
    RETURN = "return"


@dataclass(frozen=True)
class ProcessStep:
    """Single node inside a hierarchical, language-agnostic ``ProcessWorkflow`` AST."""

    step_id: str
    kind: StepKind
    label: str = ""
    target: str = ""
    op: str = ""
    args: tuple[tuple[str, Any], ...] = ()
    condition: str = ""
    collection: str = ""
    item_var: str = "item"
    then_steps: tuple[ProcessStep, ...] = ()
    else_steps: tuple[ProcessStep, ...] = ()
    invariant: str = ""
    source_ref: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "kind": self.kind.value,
            "label": self.label,
            "target": self.target,
            "op": self.op,
            "args": [[k, v] for k, v in self.args],
            "condition": self.condition,
            "collection": self.collection,
            "item_var": self.item_var,
            "then_steps": [s.to_dict() for s in self.then_steps],
            "else_steps": [s.to_dict() for s in self.else_steps],
            "invariant": self.invariant,
            "source_ref": self.source_ref,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProcessStep:
        raw_args = data.get("args") or ()
        if isinstance(raw_args, Mapping):
            args_tup = tuple((str(k), v) for k, v in raw_args.items())
        else:
            args_tup = tuple((str(pair[0]), pair[1]) for pair in raw_args if len(pair) >= 2)
        then_raw = data.get("then_steps") or data.get("then") or ()
        else_raw = data.get("else_steps") or data.get("else") or ()
        return cls(
            step_id=str(data.get("step_id") or "step"),
            kind=StepKind(str(data.get("kind") or StepKind.INVOKE.value)),
            label=str(data.get("label") or ""),
            target=str(data.get("target") or ""),
            op=str(data.get("op") or ""),
            args=args_tup,
            condition=str(data.get("condition") or ""),
            collection=str(data.get("collection") or ""),
            item_var=str(data.get("item_var") or "item"),
            then_steps=tuple(cls.from_dict(s) for s in then_raw),
            else_steps=tuple(cls.from_dict(s) for s in else_raw),
            invariant=str(data.get("invariant") or ""),
            source_ref=str(data.get("source_ref") or ""),
        )


@dataclass(frozen=True)
class ProcessWorkflow:
    """Language- and domain-independent symbolic representation of an executable process."""

    workflow_id: str
    name: str
    tenant_id: str = "default"
    inputs: tuple[tuple[str, str], ...] = ()
    return_type: str = "any"
    steps: tuple[ProcessStep, ...] = ()
    invariants: tuple[str, ...] = ()
    test_cases: tuple[dict[str, Any], ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "workflow_id": self.workflow_id,
            "name": self.name,
            "tenant_id": self.tenant_id,
            "inputs": [[k, t] for k, t in self.inputs],
            "return_type": self.return_type,
            "steps": [s.to_dict() for s in self.steps],
            "invariants": list(self.invariants),
            "test_cases": [dict(tc) for tc in self.test_cases],
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProcessWorkflow:
        raw_inputs = data.get("inputs") or ()
        inputs_tup: tuple[tuple[str, str], ...]
        if isinstance(raw_inputs, Mapping):
            inputs_tup = tuple((str(k), str(v)) for k, v in raw_inputs.items())
        else:
            inputs_tup = tuple(
                (str(item[0]), str(item[1]))
                if isinstance(item, (list, tuple)) and len(item) >= 2
                else (str(item), "any")
                for item in raw_inputs
            )
        return cls(
            workflow_id=str(
                data.get("workflow_id") or _sanitize_ident(str(data.get("name") or "wf"))
            ),
            name=_sanitize_ident(
                str(data.get("name") or "execute_workflow"), default="execute_workflow"
            ),
            tenant_id=str(data.get("tenant_id") or "default"),
            inputs=inputs_tup,
            return_type=str(data.get("return_type") or "any"),
            steps=tuple(ProcessStep.from_dict(s) for s in (data.get("steps") or ())),
            invariants=tuple(str(i) for i in (data.get("invariants") or ())),
            test_cases=tuple(dict(tc) for tc in (data.get("test_cases") or ())),
            metadata=dict(data.get("metadata") or {}),
        )

    @classmethod
    def from_skill_node(
        cls,
        skill: SkillNode,
        *,
        workflow_id: str | None = None,
        inputs: Sequence[tuple[str, str]] | None = None,
    ) -> ProcessWorkflow:
        """Lower a homoiconic ISA v2 ``SkillNode`` bytecode stream into ``ProcessWorkflow`` IR."""
        stream_data = skill.bytecode_stream or {}
        raw_ins = stream_data.get("instructions") or ()
        steps: list[ProcessStep] = []
        inferred_inputs: list[tuple[str, str]] = list(inputs or ())
        if not inferred_inputs:
            for p in skill.parameters or ():
                if isinstance(p, Mapping) and p.get("name"):
                    inferred_inputs.append(
                        (_sanitize_ident(str(p["name"])), str(p.get("type") or "any"))
                    )

        for idx, ins in enumerate(raw_ins):
            if not isinstance(ins, Mapping):
                continue
            opcode = str(ins.get("opcode") or "").upper()
            params = ins.get("params") or {}
            if not isinstance(params, Mapping):
                params = {}
            bind = _sanitize_ident(str(params.get("bind") or ""), default="")
            sid = f"{skill.id}_s{idx}"

            if opcode == Opcode.UNIFY.value:
                steps.append(
                    ProcessStep(
                        step_id=sid,
                        kind=StepKind.ASSIGN,
                        target=bind or f"var_{idx}",
                        op="unify",
                        args=tuple((str(k), v) for k, v in (params.get("pattern") or {}).items())
                        if isinstance(params.get("pattern"), Mapping)
                        else (("pattern", params.get("pattern")),),
                        label=f"unify {bind or f'var_{idx}'}",
                    )
                )
            elif opcode == Opcode.ASSERT.value:
                inv = str(
                    params.get("invariant") or params.get("fact") or params.get("node_id") or ""
                )
                steps.append(
                    ProcessStep(
                        step_id=sid,
                        kind=StepKind.ASSERT_INVARIANT,
                        invariant=inv or "true",
                        label=f"assert {inv}",
                    )
                )
            elif opcode == Opcode.BRANCH.value:
                cond = str(params.get("condition") or params.get("predicate") or "true")
                then_raw = params.get("then_steps") or ()
                else_raw = params.get("else_steps") or ()
                steps.append(
                    ProcessStep(
                        step_id=sid,
                        kind=StepKind.BRANCH,
                        condition=cond,
                        then_steps=tuple(
                            ProcessStep.from_dict(s) for s in then_raw if isinstance(s, Mapping)
                        ),
                        else_steps=tuple(
                            ProcessStep.from_dict(s) for s in else_raw if isinstance(s, Mapping)
                        ),
                        label=f"branch {cond}",
                    )
                )
            elif opcode in (
                Opcode.CALL.value,
                Opcode.EXECUTE.value,
                Opcode.QUERY.value,
                Opcode.WAIT.value,
            ):
                op_name = str(
                    params.get("capability")
                    or params.get("skill_id")
                    or params.get("goal_pattern")
                    or opcode.lower()
                )
                call_args = params.get("params") or params.get("args") or {}
                args_tup = (
                    tuple((str(k), v) for k, v in call_args.items())
                    if isinstance(call_args, Mapping)
                    else ()
                )
                steps.append(
                    ProcessStep(
                        step_id=sid,
                        kind=StepKind.INVOKE,
                        target=bind,
                        op=op_name,
                        args=args_tup,
                        label=f"invoke {op_name}",
                    )
                )
            elif opcode == Opcode.FORK.value:
                branches = params.get("branches") or ()
                steps.append(
                    ProcessStep(
                        step_id=sid,
                        kind=StepKind.PARALLEL,
                        then_steps=tuple(
                            ProcessStep.from_dict(b) for b in branches if isinstance(b, Mapping)
                        ),
                        label="parallel fork",
                    )
                )
            elif opcode == Opcode.RETURN.value:
                ret_vals = params.get("yield") or params.get("value") or ()
                expr = (
                    _sanitize_ident(str(ret_vals[0]))
                    if isinstance(ret_vals, (list, tuple)) and ret_vals
                    else (str(ret_vals) if ret_vals else (bind or "result"))
                )
                steps.append(
                    ProcessStep(
                        step_id=sid,
                        kind=StepKind.RETURN,
                        op=expr,
                        label=f"return {expr}",
                    )
                )

        tenant = skill.scope.tenant_id if skill.scope else "default"
        return cls(
            workflow_id=workflow_id or f"wf_{skill.id}",
            name=_sanitize_ident(skill.skill_name or skill.id, default="skill_workflow"),
            tenant_id=tenant,
            inputs=tuple(inferred_inputs),
            steps=tuple(steps),
            metadata={"source_skill_id": skill.id},
        )

    @classmethod
    def from_hcir_graph(
        cls,
        graph: Any,
        root_ids: Sequence[str],
        *,
        name: str = "graph_process",
        tenant_id: str = "default",
    ) -> ProcessWorkflow:
        """Lower a topological HCIR subgraph (BEFORE/REQUIRES/CAUSES/DEPENDS_ON) into ``ProcessWorkflow``."""
        workflow_edge_types = frozenset(
            {
                HCIREdgeType.BEFORE.value,
                HCIREdgeType.REQUIRES.value,
                HCIREdgeType.DEPENDS_ON.value,
                HCIREdgeType.CAUSES.value,
                HCIREdgeType.SUPPORTS.value,
            }
        )
        visited: set[str] = set()
        queue = deque(str(rid) for rid in root_ids if graph.get_node(str(rid)) is not None)
        while queue:
            nid = queue.popleft()
            if nid in visited:
                continue
            visited.add(nid)
            for edge in (*graph.edges_from(nid), *graph.edges_to(nid)):
                etype = (
                    edge.edge_type.value
                    if hasattr(edge.edge_type, "value")
                    else str(edge.edge_type)
                ).lower()
                if etype not in workflow_edge_types:
                    continue
                for ep in (*edge.sources, *edge.targets):
                    if ep not in visited and graph.get_node(ep) is not None:
                        queue.append(ep)

        indegree: dict[str, int] = {nid: 0 for nid in visited}
        adj: dict[str, list[str]] = defaultdict(list)
        for nid in visited:
            for edge in graph.edges_from(nid):
                etype = (
                    edge.edge_type.value
                    if hasattr(edge.edge_type, "value")
                    else str(edge.edge_type)
                ).lower()
                if etype not in workflow_edge_types:
                    continue
                for tgt in edge.targets:
                    if tgt in visited and tgt != nid:
                        # For REQUIRES/DEPENDS_ON, dependency target runs before source
                        if etype in (HCIREdgeType.REQUIRES.value, HCIREdgeType.DEPENDS_ON.value):
                            adj[tgt].append(nid)
                            indegree[nid] += 1
                        else:
                            adj[nid].append(tgt)
                            indegree[tgt] += 1

        ready = sorted(nid for nid, deg in indegree.items() if deg == 0)
        ordered: list[str] = []
        while ready:
            curr = ready.pop(0)
            ordered.append(curr)
            for nxt in sorted(adj.get(curr, ())):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    ready.append(nxt)
                    ready.sort()
        for remaining in sorted(visited - set(ordered)):
            ordered.append(remaining)

        steps: list[ProcessStep] = []
        invariants: list[str] = []
        for idx, nid in enumerate(ordered):
            node = graph.get_node(nid)
            if node is None:
                continue
            if isinstance(node, ConstraintNode):
                expr = node.expression or node.name
                invariants.append(expr)
                steps.append(
                    ProcessStep(
                        step_id=f"con_{idx}",
                        kind=StepKind.ASSERT_INVARIANT,
                        invariant=expr,
                        label=node.name,
                        source_ref=nid,
                    )
                )
            elif isinstance(node, SkillNode):
                sub = cls.from_skill_node(node)
                steps.append(
                    ProcessStep(
                        step_id=f"sk_{idx}",
                        kind=StepKind.INVOKE,
                        target=f"out_{idx}",
                        op=sub.name,
                        args=tuple((k, k) for k, _ in sub.inputs),
                        label=node.skill_name,
                        source_ref=nid,
                    )
                )
            elif isinstance(node, ConceptNode):
                props = node.properties or {}
                step_kind = StepKind(str(props.get("step_kind") or StepKind.INVOKE.value))
                steps.append(
                    ProcessStep(
                        step_id=f"cn_{idx}",
                        kind=step_kind,
                        target=str(props.get("target") or f"out_{idx}"),
                        op=str(props.get("op") or _sanitize_ident(node.label)),
                        args=tuple((str(k), v) for k, v in (props.get("args") or {}).items())
                        if isinstance(props.get("args"), Mapping)
                        else (),
                        condition=str(props.get("condition") or ""),
                        invariant=str(props.get("invariant") or ""),
                        label=node.label,
                        source_ref=nid,
                    )
                )

        if steps and steps[-1].kind != StepKind.RETURN and steps[-1].target:
            steps.append(
                ProcessStep(
                    step_id="ret_final",
                    kind=StepKind.RETURN,
                    op=steps[-1].target,
                    label="return final output",
                )
            )
        return cls(
            workflow_id=f"wf_{_sanitize_ident(name)}",
            name=_sanitize_ident(name),
            tenant_id=tenant_id,
            steps=tuple(steps),
            invariants=tuple(invariants),
        )

    @classmethod
    def from_procedural_steps(
        cls,
        name: str,
        clauses: Sequence[str],
        *,
        inputs: Sequence[tuple[str, str]] = (),
        tenant_id: str = "default",
        workflow_id: str | None = None,
    ) -> ProcessWorkflow:
        """Lower structured, domain-neutral step clauses into ``ProcessWorkflow`` AST."""
        steps = tuple(
            _parse_clause_to_step(f"s_{i}", cl) for i, cl in enumerate(clauses) if cl.strip()
        )
        invariants = tuple(
            s.invariant for s in steps if s.kind == StepKind.ASSERT_INVARIANT and s.invariant
        )
        return cls(
            workflow_id=workflow_id or f"wf_{_sanitize_ident(name)}",
            name=_sanitize_ident(name),
            tenant_id=tenant_id,
            inputs=tuple((_sanitize_ident(k), t) for k, t in inputs),
            steps=steps,
            invariants=invariants,
        )

    def to_skill_node(self, *, author: str = "process_codegen") -> SkillNode:
        """Compile ``ProcessWorkflow`` back into a homoiconic HCIR ``SkillNode`` bytecode program."""
        instructions: list[Instruction] = []
        for idx, step in enumerate(self.steps):
            if step.kind == StepKind.ASSIGN:
                instructions.append(
                    Instruction(
                        opcode=Opcode.UNIFY,
                        params={"pattern": dict(step.args), "bind": step.target or f"$r{idx % 8}"},
                        cost_estimate=5,
                    )
                )
            elif step.kind == StepKind.ASSERT_INVARIANT:
                instructions.append(
                    Instruction(
                        opcode=Opcode.ASSERT,
                        params={"invariant": step.invariant},
                        cost_estimate=5,
                    )
                )
            elif step.kind == StepKind.BRANCH:
                instructions.append(
                    Instruction(
                        opcode=Opcode.BRANCH,
                        params={
                            "condition": step.condition,
                            "then_steps": [s.to_dict() for s in step.then_steps],
                            "else_steps": [s.to_dict() for s in step.else_steps],
                        },
                        cost_estimate=10,
                    )
                )
            elif step.kind == StepKind.RETURN:
                instructions.append(
                    Instruction(
                        opcode=Opcode.RETURN,
                        params={"yield": [step.op or "$r0"]},
                        cost_estimate=0,
                    )
                )
            else:
                cap = step.op if "." in step.op else f"motor.{_sanitize_ident(step.op or 'step')}"
                instructions.append(
                    Instruction(
                        opcode=Opcode.EXECUTE,
                        params={
                            "capability": cap,
                            "params": dict(step.args),
                            "bind": step.target or f"$r{idx % 8}",
                        },
                        cost_estimate=15,
                    )
                )
        stream = InstructionStream(
            author=author,
            description=f"Compiled workflow skill for {self.name}",
            instructions=instructions
            or [Instruction(opcode=Opcode.RETURN, params={"yield": ["ok"]})],
        )
        return SkillNode(
            id=f"skill_{self.workflow_id}",
            skill_name=self.name,
            description=f"Executable workflow skill: {self.name}",
            parameters=[{"name": k, "type": t, "required": True} for k, t in self.inputs],
            precondition_pattern={"workflow_id": self.workflow_id},
            postcondition_pattern={"workflow": self.name, "status": "completed"},
            bytecode_stream=stream.model_dump(),
            lifecycle=NodeLifecycle.ACTIVE,
            scope=Scope(tenant_id=self.tenant_id),
            provenance=Provenance(
                created_by=author, source_type="inferred", reason="workflow compilation"
            ),
            tags=["process_workflow", self.name],
        )


def _parse_clause_to_step(step_id: str, raw_clause: str) -> ProcessStep:
    clause = raw_clause.strip().rstrip(";")
    if m_if := _CLAUSE_IF_RE.match(clause):
        then_part = m_if.group(2).strip()
        else_part = (m_if.group(3) or "").strip()
        return ProcessStep(
            step_id=step_id,
            kind=StepKind.BRANCH,
            condition=m_if.group(1).strip(),
            then_steps=(_parse_clause_to_step(f"{step_id}_t", then_part),),
            else_steps=((_parse_clause_to_step(f"{step_id}_e", else_part),) if else_part else ()),
            label=clause,
        )
    if m_loop := _CLAUSE_LOOP_RE.match(clause):
        return ProcessStep(
            step_id=step_id,
            kind=StepKind.LOOP,
            item_var=_sanitize_ident(m_loop.group(1), default="item"),
            collection=m_loop.group(2).strip(),
            then_steps=(_parse_clause_to_step(f"{step_id}_b", m_loop.group(3).strip()),),
            label=clause,
        )
    if m_assert := _CLAUSE_ASSERT_RE.match(clause):
        return ProcessStep(
            step_id=step_id,
            kind=StepKind.ASSERT_INVARIANT,
            invariant=m_assert.group(1).strip(),
            label=clause,
        )
    if m_ret := _CLAUSE_RETURN_RE.match(clause):
        return ProcessStep(
            step_id=step_id,
            kind=StepKind.RETURN,
            op=m_ret.group(1).strip(),
            label=clause,
        )
    if m_assign := _CLAUSE_ASSIGN_RE.match(clause):
        return ProcessStep(
            step_id=step_id,
            kind=StepKind.ASSIGN,
            target=_sanitize_ident(m_assign.group(1)),
            op=m_assign.group(2).strip(),
            label=clause,
        )
    parts = clause.split(None, 1)
    op = _sanitize_ident(parts[0])
    arg = parts[1].strip() if len(parts) > 1 else ""
    return ProcessStep(
        step_id=step_id,
        kind=StepKind.INVOKE,
        op=op,
        args=(("arg", arg),) if arg else (),
        label=clause,
    )


@dataclass(frozen=True)
class LanguageEmissionProfile:
    """Declarative syntax, type, template & runtime profile for emitting target code.

    Strictly language-agnostic data stored in HCIR ``ConceptNode``s so core runtime
    never embeds language-specific rules.
    """

    profile_id: str
    language_name: str
    file_extension: str
    templates: dict[str, str]
    indent: str = "    "
    comment_prefix: str = "// "
    arg_separator: str = ", "
    arg_format: str = "{{value}}"
    param_separator: str = ", "
    param_format: str = "{{name}}"
    type_map: dict[str, str] = field(default_factory=dict)
    literal_map: dict[str, str] = field(
        default_factory=lambda: {"true": "true", "false": "false", "null": "null"}
    )
    op_map: dict[str, str] = field(default_factory=dict)
    runtime_command: tuple[str, ...] = ()
    test_command: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "language_name": self.language_name,
            "file_extension": self.file_extension,
            "templates": dict(self.templates),
            "indent": self.indent,
            "comment_prefix": self.comment_prefix,
            "arg_separator": self.arg_separator,
            "arg_format": self.arg_format,
            "param_separator": self.param_separator,
            "param_format": self.param_format,
            "type_map": dict(self.type_map),
            "literal_map": dict(self.literal_map),
            "op_map": dict(self.op_map),
            "runtime_command": list(self.runtime_command),
            "test_command": list(self.test_command),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LanguageEmissionProfile:
        return cls(
            profile_id=str(data["profile_id"]),
            language_name=str(data.get("language_name") or data["profile_id"]),
            file_extension=str(data.get("file_extension") or ".txt"),
            templates={str(k): str(v) for k, v in (data.get("templates") or {}).items()},
            indent=str(data.get("indent") if data.get("indent") is not None else "    "),
            comment_prefix=str(data.get("comment_prefix") or "// "),
            arg_separator=str(data.get("arg_separator") or ", "),
            arg_format=str(data.get("arg_format") or "{{value}}"),
            param_separator=str(data.get("param_separator") or ", "),
            param_format=str(data.get("param_format") or "{{name}}"),
            type_map={str(k): str(v) for k, v in (data.get("type_map") or {}).items()},
            literal_map={
                str(k): str(v)
                for k, v in (
                    data.get("literal_map") or {"true": "true", "false": "false", "null": "null"}
                ).items()
            },
            op_map={str(k): str(v) for k, v in (data.get("op_map") or {}).items()},
            runtime_command=tuple(str(x) for x in (data.get("runtime_command") or ())),
            test_command=tuple(str(x) for x in (data.get("test_command") or ())),
        )

    def to_concept_node(
        self, *, tenant_id: str = "default", author: str = "profile_registry"
    ) -> ConceptNode:
        return ConceptNode(
            id=f"lang_profile::{tenant_id}::{self.profile_id}",
            label=f"LanguageEmissionProfile:{self.language_name}",
            definition=f"Declarative code emission profile for {self.language_name} ({self.file_extension})",
            domain="language_emission_profile",
            scope=Scope(tenant_id=tenant_id),
            provenance=Provenance(
                created_by=author,
                source_type="observed",
                reason="Registered declarative LanguageEmissionProfile",
            ),
            properties=self.to_dict(),
        )

    @classmethod
    def from_concept_node(cls, node: ConceptNode) -> LanguageEmissionProfile:
        return cls.from_dict(node.properties or {})


def register_emission_profile(
    workspace: Any,
    profile: LanguageEmissionProfile,
    *,
    tenant_id: str = "default",
    author: str = "profile_registry",
) -> str:
    """Persist a ``LanguageEmissionProfile`` transactionally as an HCIR ``ConceptNode``."""
    node = profile.to_concept_node(tenant_id=tenant_id, author=author)
    workspace.commit_operations(
        [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=node.id,
                node_data=node.model_dump(),
            )
        ],
        author=author,
        tenant_id=tenant_id,
    )
    return node.id


def resolve_emission_profile(
    workspace: Any,
    profile_id: str,
    *,
    tenant_id: str = "default",
) -> LanguageEmissionProfile | None:
    """Load a registered ``LanguageEmissionProfile`` from ``TieredWorkspace`` graph."""
    graph = getattr(workspace, "graph", workspace)
    exact_id = f"lang_profile::{tenant_id}::{profile_id}"
    node = graph.get_node(exact_id)
    if isinstance(node, ConceptNode) and node.domain == "language_emission_profile":
        return LanguageEmissionProfile.from_concept_node(node)
    for cand in graph.nodes_by_type("concept"):
        if (
            isinstance(cand, ConceptNode)
            and cand.domain == "language_emission_profile"
            and (cand.scope is None or cand.scope.tenant_id == tenant_id)
            and (cand.properties or {}).get("profile_id") == profile_id
        ):
            return LanguageEmissionProfile.from_concept_node(cand)
    return None


@dataclass(frozen=True)
class EmittedArtifact:
    """Compiled source code and optional self-test harness emitted from ``ProcessWorkflow``."""

    workflow_id: str
    profile_id: str
    entry_filename: str
    source_code: str
    content_sha256: str
    test_filename: str = ""
    test_code: str = ""


class ProcessToCodeCompiler:
    """Compiles any ``ProcessWorkflow`` through any declarative ``LanguageEmissionProfile``."""

    def _format_literal(self, val: Any, profile: LanguageEmissionProfile) -> str:
        if isinstance(val, bool):
            return profile.literal_map.get("true" if val else "false", "true" if val else "false")
        if val is None:
            return profile.literal_map.get("null", "null")
        if isinstance(val, (int, float)):
            return str(val)
        return str(val)

    def _emit_step(
        self,
        step: ProcessStep,
        profile: LanguageEmissionProfile,
        depth: int,
    ) -> list[str]:
        ind = profile.indent * depth
        tpl = profile.templates
        lines: list[str] = []

        if step.kind == StepKind.COMMENT if hasattr(StepKind, "COMMENT") else False:
            return lines

        if step.kind == StepKind.ASSIGN:
            expr_val = step.op or (
                self._format_literal(step.args[0][1], profile)
                if step.args
                else profile.literal_map.get("null", "null")
            )
            raw = _render_template(
                tpl.get("assign", "{{indent}}{{target}} = {{expr}}"),
                {
                    "indent": ind,
                    "target": step.target or "tmp",
                    "expr": expr_val,
                    "label": step.label,
                },
            )
            lines.extend(raw.splitlines())
            return lines

        if step.kind in (StepKind.INVOKE, StepKind.TRANSFORM):
            mapped_op = profile.op_map.get(step.op, step.op or "noop")
            arg_parts = [
                _render_template(
                    profile.arg_format,
                    {"key": k, "value": self._format_literal(v, profile)},
                )
                for k, v in step.args
            ]
            args_joined = profile.arg_separator.join(arg_parts)
            key = "invoke_assign" if (step.target and "invoke_assign" in tpl) else "invoke"
            default_tpl = (
                "{{indent}}{{target}} = {{op}}({{args}})"
                if step.target
                else "{{indent}}{{op}}({{args}})"
            )
            raw = _render_template(
                tpl.get(key, default_tpl),
                {
                    "indent": ind,
                    "target": step.target,
                    "op": mapped_op,
                    "args": args_joined,
                    "label": step.label,
                },
            )
            lines.extend(raw.splitlines())
            return lines

        if step.kind == StepKind.ASSERT_INVARIANT:
            raw = _render_template(
                tpl.get("assert_invariant", "{{indent}}assert {{invariant}}"),
                {
                    "indent": ind,
                    "invariant": step.invariant or profile.literal_map.get("true", "true"),
                    "label": step.label,
                },
            )
            lines.extend(raw.splitlines())
            return lines

        if step.kind == StepKind.RETURN:
            raw = _render_template(
                tpl.get("return", "{{indent}}return {{expr}}"),
                {
                    "indent": ind,
                    "expr": step.op or profile.literal_map.get("null", "null"),
                    "label": step.label,
                },
            )
            lines.extend(raw.splitlines())
            return lines

        if step.kind == StepKind.BRANCH:
            lines.extend(
                _render_template(
                    tpl.get("branch_start", "{{indent}}if {{condition}}"),
                    {
                        "indent": ind,
                        "condition": step.condition or profile.literal_map.get("true", "true"),
                    },
                ).splitlines()
            )
            for child in step.then_steps:
                lines.extend(self._emit_step(child, profile, depth + 1))
            if step.else_steps:
                else_line = _render_template(
                    tpl.get("branch_else", "{{indent}}else"), {"indent": ind}
                )
                if else_line:
                    lines.extend(else_line.splitlines())
                for child in step.else_steps:
                    lines.extend(self._emit_step(child, profile, depth + 1))
            end_line = _render_template(tpl.get("branch_end", ""), {"indent": ind})
            if end_line:
                lines.extend(end_line.splitlines())
            return lines

        if step.kind == StepKind.LOOP:
            lines.extend(
                _render_template(
                    tpl.get("loop_start", "{{indent}}for {{item_var}} in {{collection}}"),
                    {"indent": ind, "item_var": step.item_var, "collection": step.collection},
                ).splitlines()
            )
            for child in step.then_steps:
                lines.extend(self._emit_step(child, profile, depth + 1))
            end_line = _render_template(tpl.get("loop_end", ""), {"indent": ind})
            if end_line:
                lines.extend(end_line.splitlines())
            return lines

        if step.kind in (StepKind.SEQUENCE, StepKind.PARALLEL):
            for child in step.then_steps:
                lines.extend(self._emit_step(child, profile, depth))
            return lines

        return lines

    def emit(
        self,
        workflow: ProcessWorkflow,
        profile: LanguageEmissionProfile,
        *,
        entry_filename: str | None = None,
        include_tests: bool = True,
    ) -> EmittedArtifact:
        """Render ``workflow`` cleanly using ``profile`` templates and optional test harness."""
        tpl = profile.templates
        ext = (
            profile.file_extension
            if profile.file_extension.startswith(".")
            else f".{profile.file_extension}"
        )
        entry_name = entry_filename or f"{workflow.name}{ext}"
        stem = Path(entry_name).stem

        params_rendered = profile.param_separator.join(
            _render_template(
                profile.param_format,
                {
                    "name": pname,
                    "type": profile.type_map.get(ptype, ptype),
                },
            )
            for pname, ptype in workflow.inputs
        )
        ret_type = profile.type_map.get(workflow.return_type, workflow.return_type)

        out_lines: list[str] = []
        hdr = _render_template(
            tpl.get("module_header", ""),
            {"workflow_id": workflow.workflow_id, "name": workflow.name, "entry_stem": stem},
        )
        if hdr.strip():
            out_lines.append(hdr.rstrip())

        fn_start = _render_template(
            tpl.get("fn_start", ""),
            {
                "name": workflow.name,
                "params": params_rendered,
                "return_type": ret_type,
                "indent": "",
            },
        )
        if fn_start.strip():
            out_lines.append(fn_start.rstrip())

        body_depth = 1 if fn_start.strip() else 0
        for step in workflow.steps:
            out_lines.extend(self._emit_step(step, profile, body_depth))

        fn_end = _render_template(tpl.get("fn_end", ""), {"name": workflow.name, "indent": ""})
        if fn_end.strip():
            out_lines.append(fn_end.rstrip())

        ftr = _render_template(
            tpl.get("module_footer", ""),
            {"workflow_id": workflow.workflow_id, "name": workflow.name, "entry_stem": stem},
        )
        if ftr.strip():
            out_lines.append(ftr.rstrip())

        source_code = "\n".join(line for line in out_lines if line is not None).rstrip() + "\n"
        digest = hashlib.sha256(source_code.encode("utf-8")).hexdigest()

        test_filename = ""
        test_code = ""
        if include_tests and workflow.test_cases and "test_harness" in tpl:
            test_filename = f"test_{stem}{ext}"
            case_lines: list[str] = []
            case_tpl = tpl.get("test_case_call", "")
            for idx, tc in enumerate(workflow.test_cases):
                inp_vals = tc.get("inputs") or {}
                call_args = profile.arg_separator.join(
                    self._format_literal(inp_vals[pname], profile)
                    if isinstance(inp_vals, Mapping) and pname in inp_vals
                    else self._format_literal(val, profile)
                    for pname, val in (
                        [(k, None) for k, _ in workflow.inputs]
                        if workflow.inputs
                        else list((inp_vals or {}).items())
                    )
                )
                case_lines.append(
                    _render_template(
                        case_tpl,
                        {
                            "index": str(idx),
                            "name": workflow.name,
                            "call_args": call_args,
                            "expected": self._format_literal(tc.get("expected"), profile),
                            "assert_expr": str(tc.get("assert_expr") or ""),
                            "entry_stem": stem,
                            "indent": profile.indent,
                        },
                    )
                )
            test_code = (
                _render_template(
                    tpl["test_harness"],
                    {
                        "name": workflow.name,
                        "entry_file": entry_name,
                        "entry_stem": stem,
                        "cases": "\n".join(c for c in case_lines if c),
                        "source_code": source_code,
                    },
                ).rstrip()
                + "\n"
            )

        return EmittedArtifact(
            workflow_id=workflow.workflow_id,
            profile_id=profile.profile_id,
            entry_filename=entry_name,
            source_code=source_code,
            content_sha256=digest,
            test_filename=test_filename,
            test_code=test_code,
        )


class ProcessUnitSynthesizer:
    """``OutputCompiler`` ``UnitSynthesizer`` synthesizing real code via declarative profiles."""

    def __init__(
        self,
        *,
        workspace: Any | None = None,
        default_profile: LanguageEmissionProfile | None = None,
        compiler: ProcessToCodeCompiler | None = None,
    ) -> None:
        self._workspace = workspace
        self._default_profile = default_profile
        self._compiler = compiler or ProcessToCodeCompiler()
        self._fallback = DeterministicArtifactSynthesizer()

    def _resolve_profile(self, unit: ArtifactUnitSpec) -> LanguageEmissionProfile | None:
        meta = unit.metadata or {}
        raw_prof = meta.get("emission_profile")
        if isinstance(raw_prof, LanguageEmissionProfile):
            return raw_prof
        if isinstance(raw_prof, Mapping):
            return LanguageEmissionProfile.from_dict(raw_prof)
        profile_id = str(meta.get("profile_id") or "")
        if profile_id and self._workspace is not None:
            resolved = resolve_emission_profile(
                self._workspace, profile_id, tenant_id=str(meta.get("tenant_id") or "default")
            )
            if resolved is not None:
                return resolved
        return self._default_profile

    def _resolve_workflow(self, context: SynthesisContext) -> ProcessWorkflow | None:
        unit = context.unit
        meta = unit.metadata or {}
        raw_wf = meta.get("workflow")
        if isinstance(raw_wf, ProcessWorkflow):
            return raw_wf
        if isinstance(raw_wf, Mapping):
            return ProcessWorkflow.from_dict(raw_wf)
        skill_id = str(meta.get("skill_id") or "")
        if skill_id and self._workspace is not None:
            graph = getattr(self._workspace, "graph", self._workspace)
            sk = graph.get_node(skill_id)
            if isinstance(sk, SkillNode):
                return ProcessWorkflow.from_skill_node(sk, workflow_id=f"wf_{unit.unit_id}")
        root_ids = meta.get("graph_root_ids")
        if isinstance(root_ids, Sequence) and root_ids and self._workspace is not None:
            graph = getattr(self._workspace, "graph", self._workspace)
            return ProcessWorkflow.from_hcir_graph(
                graph,
                [str(r) for r in root_ids],
                name=_sanitize_ident(unit.unit_id),
                tenant_id=context.tenant_id,
            )
        clauses = meta.get("clauses")
        if isinstance(clauses, Sequence) and not isinstance(clauses, (str, bytes)):
            return ProcessWorkflow.from_procedural_steps(
                _sanitize_ident(unit.unit_id),
                [str(c) for c in clauses],
                inputs=meta.get("inputs") or (),
                tenant_id=context.tenant_id,
            )
        return None

    def synthesize(self, context: SynthesisContext) -> str:
        profile = self._resolve_profile(context.unit)
        workflow = self._resolve_workflow(context)
        if profile is None or workflow is None:
            return self._fallback.synthesize(context)
        # Allow repair overrides passed through metadata["repair_steps"] on retry attempts.
        if context.prior_violations and isinstance(
            context.unit.metadata.get("repair_workflow"), Mapping
        ):
            workflow = ProcessWorkflow.from_dict(context.unit.metadata["repair_workflow"])
        emitted = self._compiler.emit(
            workflow,
            profile,
            entry_filename=context.unit.file_path or None,
            include_tests=bool(workflow.test_cases),
        )
        return emitted.source_code


def _run_async_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    holder: dict[str, Any] = {}

    def _runner() -> None:
        try:
            holder["result"] = asyncio.run(coro)
        except BaseException as exc:
            holder["error"] = exc

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join()
    if "error" in holder:
        raise holder["error"]
    return holder.get("result")


class SandboxedProcessVerifier:
    """``OutputCompiler`` ``UnitVerifier`` that executes emitted artifacts in Tier-2 sandbox."""

    def __init__(
        self,
        *,
        workspace: Any | None = None,
        default_profile: LanguageEmissionProfile | None = None,
        compiler: ProcessToCodeCompiler | None = None,
        timeout: float = 15.0,
        max_memory_mb: int = 512,
    ) -> None:
        self._workspace = workspace
        self._default_profile = default_profile
        self._compiler = compiler or ProcessToCodeCompiler()
        self._fallback = DeterministicArtifactSynthesizer()
        self._timeout = max(1.0, float(timeout))
        self._max_memory_mb = max(64, int(max_memory_mb))

    def verify(
        self,
        unit: ArtifactUnitSpec,
        content: str,
        context: SynthesisContext,
    ) -> Sequence[ContractViolation]:
        meta = unit.metadata or {}
        raw_prof = meta.get("emission_profile")
        profile: LanguageEmissionProfile | None = None
        if isinstance(raw_prof, LanguageEmissionProfile):
            profile = raw_prof
        elif isinstance(raw_prof, Mapping):
            profile = LanguageEmissionProfile.from_dict(raw_prof)
        elif meta.get("profile_id") and self._workspace is not None:
            profile = resolve_emission_profile(
                self._workspace,
                str(meta["profile_id"]),
                tenant_id=context.tenant_id,
            )
        else:
            profile = self._default_profile

        if profile is None:
            return ()
        raw_wf = meta.get("workflow")
        wf: ProcessWorkflow | None = (
            raw_wf
            if isinstance(raw_wf, ProcessWorkflow)
            else (ProcessWorkflow.from_dict(raw_wf) if isinstance(raw_wf, Mapping) else None)
        )

        with tempfile.TemporaryDirectory(prefix="hbllm_verify_") as tmp_dir:
            tmp_root = Path(tmp_dir).resolve()
            ext = (
                profile.file_extension
                if profile.file_extension.startswith(".")
                else f".{profile.file_extension}"
            )
            entry_rel = unit.file_path or f"{_sanitize_ident(unit.unit_id)}{ext}"
            entry_path = (tmp_root / entry_rel).resolve()
            if entry_path != tmp_root and tmp_root not in entry_path.parents:
                return (
                    ContractViolation(
                        contract_id=f"sbx_path_{unit.unit_id}",
                        kind=ContractKind.INVARIANT,
                        unit_id=unit.unit_id,
                        severity="HARD",
                        reason=f"Unsafe entry file_path outside sandbox: {entry_rel!r}",
                        repair_hint="Use relative path inside sandbox workspace.",
                    ),
                )
            entry_path.parent.mkdir(parents=True, exist_ok=True)
            entry_path.write_text(content, encoding="utf-8")

            test_rel = ""
            cmd_template = profile.runtime_command
            if wf is not None and wf.test_cases and "test_harness" in profile.templates:
                emitted = self._compiler.emit(
                    wf, profile, entry_filename=entry_rel, include_tests=True
                )
                if emitted.test_filename and emitted.test_code:
                    test_rel = emitted.test_filename
                    (tmp_root / test_rel).write_text(emitted.test_code, encoding="utf-8")
                    if profile.test_command:
                        cmd_template = profile.test_command

            if not cmd_template:
                return ()
            argv = [
                _render_template(
                    tok,
                    {
                        "entry_file": entry_rel,
                        "test_file": test_rel or entry_rel,
                        "entry_stem": entry_path.stem,
                    },
                )
                for tok in cmd_template
            ]
            try:
                res = _run_async_sync(
                    run_sandboxed_command(
                        argv,
                        cwd=tmp_root,
                        timeout=self._timeout,
                        max_memory_mb=self._max_memory_mb,
                        max_cpu_seconds=int(self._timeout),
                        allow_network=False,
                    )
                )
            except (FileNotFoundError, OSError) as exc:
                return (
                    ContractViolation(
                        contract_id=f"exec_env_{unit.unit_id}",
                        kind=ContractKind.INVARIANT,
                        unit_id=unit.unit_id,
                        severity="HARD",
                        reason=f"Sandboxed runtime unavailable for {argv[0]!r}: {exc}",
                        repair_hint="Ensure configured profile runtime executable is installed.",
                    ),
                )
            if not res.success:
                return (
                    ContractViolation(
                        contract_id=f"exec_{unit.unit_id}",
                        kind=ContractKind.INVARIANT,
                        unit_id=unit.unit_id,
                        severity="HARD",
                        reason=(
                            f"Sandboxed execution failed (exit={res.exit_code}): "
                            f"{(res.stderr or res.stdout)[:400]}"
                        ),
                        repair_hint=(
                            "Fix logic, syntax, or invariant assertion in generated artifact: "
                            + (res.stderr or res.stdout)[:240]
                        ),
                    ),
                )
        return ()


__all__ = [
    "EmittedArtifact",
    "LanguageEmissionProfile",
    "ProcessStep",
    "ProcessToCodeCompiler",
    "ProcessUnitSynthesizer",
    "ProcessWorkflow",
    "SandboxedProcessVerifier",
    "StepKind",
    "register_emission_profile",
    "resolve_emission_profile",
]
