"""Out-of-Core 1M+ Math Corpus -> Symbolic Discovery & Proof Bridge.

Connects Phases P0–P3 (`ISpanStore`, `ContextNavigatorOperator`, `OutputCompiler`)
to `MathematicalDiscoveryOperator` / `MathematicalTheoryEngine` (`theory_discovery.py`):
- Streams arbitrary 1M+ token corpora via bounded `GLOBAL_ENUMERATION` sweeps.
- Parses syntactic symbolic operator examples, rewrite axioms, and conjectures into
  `SymTerm` ASTs using zero hardcoded math functions.
- Synthesizes recursive operators (`SkillNode` + `LearnedRuleNode`), falsifies invalid
  conjectures with counterexamples, proves new algebraic theorems via structural
  induction, commits provenance-linked `BeliefNode`s transactionally (`tenant_id`-scoped),
  and optionally compiles a verified derivation report via `OutputCompiler`.

Zero LLM dependencies; 100% deterministic CPU execution.
"""

from __future__ import annotations

import ast
import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import HCIREdge, HCIREdgeType
from hbllm.hcir.nodes import BeliefNode
from hbllm.hcir.planning.contract_registry import ContractKind, ContractRegistry, OutputContract
from hbllm.hcir.planning.output_compiler import (
    ArtifactBlueprint,
    ArtifactFormat,
    ArtifactUnitSpec,
    CompiledArtifactResult,
    OutputCompiler,
)
from hbllm.hcir.reasoning.evidence_bundle import NavigatorTaskMode
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    FrozenGraphView,
    ProblemType,
    ReasoningProblem,
)
from hbllm.hcir.reasoning.operators.context_navigator import ContextNavigatorOperator
from hbllm.hcir.reasoning.operators.theory_discovery import (
    MathematicalDiscoveryOperator,
    MathematicalTheoryEngine,
)
from hbllm.hcir.reasoning.term_algebra import (
    RewriteRule,
    SymApp,
    SymTerm,
    format_term,
    peano_term,
    sym_app,
    sym_var,
    term_to_dict,
)
from hbllm.hcir.stores.span_store import ISpanStore, VerbatimSpan
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

_MATH_EXAMPLE_RE = re.compile(
    r"^\s*(?:MATH_EXAMPLE|EXAMPLE)\s*[: ]\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*([0-9,\s]+)\s*\)\s*=\s*(\d+)\s*$"
)
_MATH_AXIOM_RE = re.compile(r"^\s*(?:MATH_AXIOM|AXIOM)\s*[: ]\s*(.+?)\s*=\s*(.+?)\s*$")
_MATH_CONJ_RE = re.compile(r"^\s*(?:MATH_CONJECTURE|CONJECTURE)\s*[: ]\s*(.+?)\s*=\s*(.+?)\s*$")


def parse_sym_expr(expr_text: str, *, zero_op: str = "zero", succ_op: str = "succ") -> SymTerm:
    """Strictly parse a first-order symbolic expression into ``SymTerm`` via Python AST."""
    tree = ast.parse(expr_text.strip(), mode="eval")

    def _convert(node: ast.AST) -> SymTerm:
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ):
            if node.value < 0 or node.value > 64:
                raise ValueError(f"Peano integer out of syntactic bound [0..64]: {node.value}")
            return peano_term(node.value, zero_op=zero_op, succ_op=succ_op)
        if isinstance(node, ast.Name):
            if node.id == zero_op:
                return SymApp(zero_op)
            return sym_var(node.id)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            args = tuple(_convert(a) for a in node.args)
            return sym_app(node.func.id, *args)
        raise ValueError(f"Unsupported symbolic AST construct: {ast.dump(node)}")

    return _convert(tree.body)


@dataclass(frozen=True)
class ExtractedMathSpanRecord:
    """Structured mathematical observation parsed from one verbatim span."""

    kind: str  # "example" | "axiom" | "conjecture"
    span_id: str
    ordinal: int
    op_name: str = ""
    arity: int = 0
    args: tuple[int, ...] = ()
    output: int = 0
    lhs: SymTerm | None = None
    rhs: SymTerm | None = None
    raw_line: str = ""


def extract_math_observations_from_span(span: VerbatimSpan, text: str) -> list[dict[str, Any]]:
    """Domain-blind extractor compatible with ``ContextNavigatorOperator`` ``enum_predicate``."""
    out: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        em = _MATH_EXAMPLE_RE.match(line)
        if em:
            op_name = em.group(1)
            raw_args = [int(tok.strip()) for tok in em.group(2).split(",") if tok.strip()]
            val = int(em.group(3))
            if raw_args:
                out.append(
                    {
                        "kind": "example",
                        "op_name": op_name,
                        "arity": len(raw_args),
                        "args": tuple(raw_args),
                        "output": val,
                        "span_id": span.span_id,
                        "ordinal": span.ordinal,
                        "raw_line": line,
                    }
                )
            continue

        am = _MATH_AXIOM_RE.match(line)
        if am:
            try:
                lhs = parse_sym_expr(am.group(1))
                rhs = parse_sym_expr(am.group(2))
                out.append(
                    {
                        "kind": "axiom",
                        "lhs": term_to_dict(lhs),
                        "rhs": term_to_dict(rhs),
                        "span_id": span.span_id,
                        "ordinal": span.ordinal,
                        "raw_line": line,
                    }
                )
            except (SyntaxError, ValueError):
                continue
            continue

        cm = _MATH_CONJ_RE.match(line)
        if cm:
            try:
                lhs = parse_sym_expr(cm.group(1))
                rhs = parse_sym_expr(cm.group(2))
                out.append(
                    {
                        "kind": "conjecture",
                        "lhs": term_to_dict(lhs),
                        "rhs": term_to_dict(rhs),
                        "span_id": span.span_id,
                        "ordinal": span.ordinal,
                        "raw_line": line,
                    }
                )
            except (SyntaxError, ValueError):
                continue
    return out


@dataclass(frozen=True)
class MathCorpusDiscoveryResult:
    """Summary of large-corpus symbolic induction, verification, and theory discovery."""

    tenant_id: str
    doc_id: str
    examples_scanned: int
    axioms_scanned: int
    conjectures_scanned: int
    synthesized_operators: tuple[str, ...]
    proved_theorems: tuple[dict[str, Any], ...]
    falsified_conjectures: tuple[dict[str, Any], ...]
    empirical_conjectures: tuple[dict[str, Any], ...]
    nodes_committed: int
    report_result: CompiledArtifactResult | None = None


class MathematicalCorpusEngine:
    """Connects out-of-core large corpora (1M+) to ``MathematicalDiscoveryOperator``."""

    def discover_from_corpus(
        self,
        span_store: ISpanStore,
        *,
        tenant_id: str,
        doc_id: str,
        navigator: ContextNavigatorOperator | None = None,
        workspace: Any | None = None,
        discover_theories: bool = True,
        max_proofs: int = 12,
        max_vars: int = 3,
        partition_size: int = 32,
        compile_report: bool = False,
        report_span_store: ISpanStore | None = None,
    ) -> MathCorpusDiscoveryResult:
        """Sweep *doc_id* out-of-core, learn operators, test conjectures, and discover laws."""
        nav = navigator or ContextNavigatorOperator(span_store=span_store)
        bundle, _ = nav.navigate(
            tenant_id=tenant_id,
            doc_id=doc_id,
            mode=NavigatorTaskMode.GLOBAL_ENUMERATION,
            span_store=span_store,
            partition_size=partition_size,
            max_items=24,
            enum_predicate=extract_math_observations_from_span,
        )

        # Group extracted observations by operator / axiom / conjecture
        examples_by_op: dict[tuple[str, int], list[tuple[tuple[int, ...], int]]] = {}
        op_source_spans: dict[str, set[str]] = {}
        axioms: list[tuple[SymTerm, SymTerm, str]] = []
        conjectures: list[tuple[SymTerm, SymTerm, str]] = []
        ex_count = 0

        for rec in bundle.enumerated_records:
            kind = rec.get("kind")
            sid = str(rec.get("span_id", ""))
            if kind == "example":
                ex_count += 1
                op_name = str(rec["op_name"])
                arity = int(rec["arity"])
                args = tuple(int(x) for x in rec["args"])
                out_val = int(rec["output"])
                examples_by_op.setdefault((op_name, arity), []).append((args, out_val))
                if sid:
                    op_source_spans.setdefault(op_name, set()).add(sid)
            elif kind == "axiom":
                lhs = parse_sym_expr_from_dict(rec["lhs"])
                rhs = parse_sym_expr_from_dict(rec["rhs"])
                axioms.append((lhs, rhs, sid))
            elif kind == "conjecture":
                lhs = parse_sym_expr_from_dict(rec["lhs"])
                rhs = parse_sym_expr_from_dict(rec["rhs"])
                conjectures.append((lhs, rhs, sid))

        # 1. Seed axioms + learn operators deterministically via MathematicalDiscoveryOperator / Engine
        math_op = MathematicalDiscoveryOperator()
        engine = (
            math_op._hydrate_engine(FrozenGraphView.from_graph(workspace.graph))
            if workspace is not None
            else MathematicalTheoryEngine()
        )
        for ax_idx, (lhs, rhs, sid) in enumerate(axioms):
            ax_op = lhs.op if isinstance(lhs, SymApp) else "axiom"
            ax_arity = len(lhs.args) if isinstance(lhs, SymApp) else 0
            if ax_op and ax_arity in (1, 2):
                engine.operators.setdefault(ax_op, ax_arity)
            rid = f"ax_{doc_id}_{ax_idx}"
            engine.definitions.append(
                RewriteRule(rule_id=rid, lhs=lhs, rhs=rhs, bidirectional=False, kind="axiom")
            )
            if sid:
                op_source_spans.setdefault(ax_op, set()).add(sid)

        # Learn operators in deterministic order (arity=1 before arity=2 so composite synthesis works)
        ordered_items = sorted(examples_by_op.items(), key=lambda kv: (kv[0][1], kv[0][0]))
        ordered_demos: list[dict[str, Any]] = [
            {"op_name": op_name, "arity": arity, "examples": pairs}
            for (op_name, arity), pairs in ordered_items
        ]

        # Run MathematicalDiscoveryOperator on immutable FrozenGraphView
        empty_or_live_view = (
            FrozenGraphView.from_graph(workspace.graph)
            if workspace is not None
            else FrozenGraphView(nodes={}, edges={})
        )
        # Seed pre-registered axioms cleanly onto engine if operator was defined axiomatically
        tx_ops: list[TransactionOperation] = []
        if ordered_demos:
            prob_learn = ReasoningProblem(
                problem_type=ProblemType.GENERALIZATION,
                description=f"Learn mathematical operators from {doc_id}",
                parameters=(("math_examples", tuple(ordered_demos)),),
            )
            res_learn = math_op.execute(
                prob_learn,
                CognitiveContext(
                    graph_view=empty_or_live_view,
                    problem=prob_learn,
                    scope=Scope(tenant_id=tenant_id),
                ),
            )
            for op in res_learn.proposed_transitions:
                tx_ops.append(_scope_tx_op(op, tenant_id))

        # Refresh engine in fixed-point dependency order so composite ops can reuse learned ops
        synthesized_ops: list[str] = []
        pending_ops = list(ordered_items)
        while pending_ops:
            next_pending: list[tuple[tuple[str, int], list[tuple[tuple[int, ...], int]]]] = []
            progressed = False
            for (op_name, arity), ex_pairs in pending_ops:
                synth = engine.learn_operator(op_name, arity, ex_pairs)
                if synth is not None:
                    synthesized_ops.append(op_name)
                    progressed = True
                else:
                    next_pending.append(((op_name, arity), ex_pairs))
            if not progressed:
                break
            pending_ops = next_pending

        # 2. Discover foundational theories first (populates helper lemmas in engine.trusted_rules),
        #    then formally verify or falsify all corpus conjectures with full lemma context.
        proved_list: list[dict[str, Any]] = []
        falsified_list: list[dict[str, Any]] = []
        empirical_list: list[dict[str, Any]] = []
        seen_claims: set[str] = set()

        def _commit_theorem_record(
            *,
            sid: str,
            lhs_t: SymTerm,
            rhs_t: SymTerm,
            status: str,
            method: str,
            ind_var: str | None,
            used_rules: Sequence[str],
            counterexample: tuple[int, ...] | None,
            source_span_id: str,
        ) -> None:
            claim_str = f"{format_term(lhs_t)} = {format_term(rhs_t)}"
            if claim_str in seen_claims:
                return
            seen_claims.add(claim_str)
            entry = {
                "id": sid,
                "claim": claim_str,
                "status": status,
                "method": method,
                "ind_var": ind_var,
                "used_rules": list(used_rules),
                "counterexample": list(counterexample) if counterexample is not None else None,
                "source_span_id": source_span_id,
            }
            if status == "proved":
                proved_list.append(entry)
                bnode = BeliefNode(
                    id=f"belief_math::{doc_id}::{sid}",
                    claim=claim_str,
                    epistemic_confidence=1.0,
                    belief_type="theorem",
                    scope=Scope(tenant_id=tenant_id),
                    provenance=Provenance(
                        created_by="mathematical_corpus_bridge",
                        source_type="inferred",
                        reason=f"Proved {method} over corpus {doc_id}",
                    ),
                    properties=entry,
                )
                tx_ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=bnode.id,
                        node_data=bnode.model_dump(),
                    )
                )
                if source_span_id and workspace is not None:
                    ev_id = f"ev_{source_span_id}"
                    if workspace.get_node(ev_id) is None:
                        sp_obj = span_store.get_span(tenant_id, source_span_id)
                        if sp_obj is not None:
                            ev = sp_obj.to_evidence_node()
                            tx_ops.append(
                                TransactionOperation(
                                    op=TransactionOp.UPSERT_NODE,
                                    node_id=ev.id,
                                    node_data=ev.model_dump(),
                                )
                            )
                    tx_ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_EDGE,
                            edge_data=HCIREdge(
                                id=f"e::mathdrv::{bnode.id}::{source_span_id}",
                                edge_type=HCIREdgeType.DERIVED_FROM,
                                sources=[bnode.id],
                                targets=[ev_id],
                                provenance=Provenance(
                                    created_by="mathematical_corpus_bridge",
                                    source_type="inferred",
                                    reason="Theorem verified from span examples/conjectures",
                                ),
                            ).model_dump(),
                        )
                    )
            elif status == "falsified":
                falsified_list.append(entry)
            else:
                empirical_list.append(entry)

        if discover_theories and engine.operators:
            discovered = engine.discover_conjectures_and_theorems(
                max_vars=max_vars, max_proofs=max_proofs
            )
            for th in discovered:
                src_sid = ""
                if isinstance(th.lhs, SymApp) and th.lhs.op in op_source_spans:
                    src_sid = sorted(op_source_spans[th.lhs.op])[0]
                _commit_theorem_record(
                    sid=th.statement_id,
                    lhs_t=th.lhs,
                    rhs_t=th.rhs,
                    status=th.status,
                    method=th.proof.method if th.proof else "empirical",
                    ind_var=th.proof.ind_var if th.proof else None,
                    used_rules=th.proof.used_rule_ids if th.proof else (),
                    counterexample=th.counterexample,
                    source_span_id=src_sid,
                )

        for c_idx, (lhs, rhs, sid) in enumerate(conjectures):
            claim_key = f"{format_term(lhs)} = {format_term(rhs)}"
            rev_key = f"{format_term(rhs)} = {format_term(lhs)}"
            if claim_key in seen_claims or rev_key in seen_claims:
                continue
            th = engine.verify_and_commit_conjecture(
                lhs, rhs, statement_id=f"conj_{doc_id}_{c_idx}"
            )
            _commit_theorem_record(
                sid=th.statement_id,
                lhs_t=th.lhs,
                rhs_t=th.rhs,
                status=th.status,
                method=th.proof.method
                if th.proof
                else ("counterexample" if th.counterexample else "empirical"),
                ind_var=th.proof.ind_var if th.proof else None,
                used_rules=th.proof.used_rule_ids if th.proof else (),
                counterexample=th.counterexample,
                source_span_id=sid,
            )

        # Deduplicate node ops before commit
        committed_nodes = 0
        if workspace is not None and tx_ops:
            node_ops: list[TransactionOperation] = []
            edge_ops: list[TransactionOperation] = []
            seen_nids: set[str] = set()
            for op in tx_ops:
                if op.op in (TransactionOp.ADD_NODE, TransactionOp.UPSERT_NODE) and op.node_id:
                    if op.node_id in seen_nids:
                        continue
                    seen_nids.add(op.node_id)
                    node_ops.append(op)
                else:
                    edge_ops.append(op)
            if node_ops:
                tx_n = workspace.commit_operations(
                    node_ops, author="mathematical_corpus_bridge", tenant_id=tenant_id
                )
                if tx_n.is_committed:
                    committed_nodes += len(node_ops)
            if edge_ops:
                # Filter any edge whose endpoints aren't in node_ops or workspace yet
                valid_ids = seen_nids | set(workspace.graph.nodes.keys())
                safe_edges = [
                    e
                    for e in edge_ops
                    if e.edge_data
                    and all(nid in valid_ids for nid in (e.edge_data.get("sources") or ()))
                    and all(nid in valid_ids for nid in (e.edge_data.get("targets") or ()))
                ]
                if safe_edges:
                    workspace.commit_operations(
                        safe_edges, author="mathematical_corpus_bridge", tenant_id=tenant_id
                    )

        report_res: CompiledArtifactResult | None = None
        if compile_report:
            report_res = _compile_math_derivation_report(
                tenant_id=tenant_id,
                doc_id=doc_id,
                synthesized_ops=synthesized_ops,
                proved=proved_list,
                falsified=falsified_list,
                workspace=workspace,
                span_store=report_span_store,
            )

        return MathCorpusDiscoveryResult(
            tenant_id=tenant_id,
            doc_id=doc_id,
            examples_scanned=ex_count,
            axioms_scanned=len(axioms),
            conjectures_scanned=len(conjectures),
            synthesized_operators=tuple(synthesized_ops),
            proved_theorems=tuple(proved_list),
            falsified_conjectures=tuple(falsified_list),
            empirical_conjectures=tuple(empirical_list),
            nodes_committed=committed_nodes,
            report_result=report_res,
        )


def parse_sym_expr_from_dict(data: Any) -> SymTerm:
    from hbllm.hcir.reasoning.term_algebra import term_from_dict

    return term_from_dict(data)


def _scope_tx_op(op: TransactionOperation, tenant_id: str) -> TransactionOperation:
    """Ensure every node created by reasoning operators carries matching tenant scope."""
    if op.node_data is not None:
        ndata = dict(op.node_data)
        scope = dict(ndata.get("scope") or {})
        scope["tenant_id"] = tenant_id
        ndata["scope"] = scope
        return TransactionOperation(op=op.op, node_id=op.node_id, node_data=ndata)
    return op


def _compile_math_derivation_report(
    *,
    tenant_id: str,
    doc_id: str,
    synthesized_ops: Sequence[str],
    proved: Sequence[dict[str, Any]],
    falsified: Sequence[dict[str, Any]],
    workspace: Any | None,
    span_store: ISpanStore | None,
) -> CompiledArtifactResult:
    reg = ContractRegistry()
    reg.register(
        OutputContract(
            contract_id="math_rep_fmt",
            tenant_id=tenant_id,
            kind=ContractKind.FORMAT,
            target_unit_ids=("u_theorems",),
            spec={"format": "markdown", "require_heading": True},
        )
    )
    if proved:
        reg.register(
            OutputContract(
                contract_id="math_rep_inv",
                tenant_id=tenant_id,
                kind=ContractKind.INVARIANT,
                target_unit_ids=("u_theorems",),
                spec={"must_match": [r"Proved Theorems"], "min_chars": 40},
            )
        )

    lines = [
        f"Synthesized operators (zero-hardcoded induction): {', '.join(synthesized_ops) or 'none'}",
        "",
        "## Proved Theorems",
    ]
    for th in proved:
        lines.append(f"- `{th['claim']}` (method={th['method']}, ind_var={th['ind_var']})")
    if falsified:
        lines.extend(["", "## Refuted Conjectures"])
        for fc in falsified:
            lines.append(f"- `{fc['claim']}` falsified at counterexample={fc['counterexample']}")

    digest = hashlib.sha256(f"{tenant_id}|{doc_id}".encode()).hexdigest()[:8]
    bp = ArtifactBlueprint(
        blueprint_id=f"bp_math_{digest}",
        tenant_id=tenant_id,
        doc_id=f"{doc_id}::math_report",
        title=f"Verified Mathematical Theory Discovery Report ({doc_id})",
        target_format=ArtifactFormat.MARKDOWN,
        units=(
            ArtifactUnitSpec(
                unit_id="u_theorems",
                title="Verified Theorems & Counterexamples",
                ordinal=0,
                artifact_format=ArtifactFormat.MARKDOWN,
                spec_text="\n".join(lines),
                file_path="math_theorems.md",
            ),
        ),
    )
    compiler = OutputCompiler(contract_registry=reg)
    return compiler.compile_blueprint(bp, workspace=workspace, span_store=span_store)
