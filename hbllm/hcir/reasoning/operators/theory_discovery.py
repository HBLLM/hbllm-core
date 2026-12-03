"""Autonomous Mathematical Discovery & Theory Consolidation Operator.

Learns mathematical operators from raw input-output experience via MDL-guided
recursive program synthesis, generates algebraic & combinatorial conjectures
via witness-signature equivalence clustering, refutes false hypotheses with
counterexamples, proves universally quantified laws via structural induction,
and commits verified theorems as homoiconic HCIR `SkillNode`s,
`LearnedRuleNode`s, and `BeliefNode`s.

Zero domain math functions (`add`, `mul`, `pow`, `prime`, etc.) are hardcoded.

Independence Level: L1 (100% LLM-free, purely neuro-symbolic HCIR reasoning)
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Literal

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import (
    BeliefNode,
    HCIREdge,
    HCIREdgeType,
    HCIRNodeType,
    LearnedRuleNode,
    SkillNode,
)
from hbllm.hcir.reasoning.operators.base import (
    CognitiveContext,
    CognitiveResult,
    FrozenGraphView,
    ProblemType,
    ProvenanceChain,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
)
from hbllm.hcir.reasoning.term_algebra import (
    ProofTrace,
    RewriteRule,
    SymApp,
    SymTerm,
    SymVar,
    apply_subst,
    decode_peano,
    format_term,
    normalize_term,
    peano_term,
    prove_by_induction,
    prove_equality,
    sym_app,
    sym_var,
    term_size,
    term_variables,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance

# ═══════════════════════════════════════════════════════════════════════════
# Structured Math Theory Discovery Artifacts
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class SynthesizedOperator:
    """An operator learned purely from examples & compressed into rewrite clauses."""

    op_name: str
    arity: int
    rules: tuple[RewriteRule, ...]
    description_length: int


@dataclass(frozen=True)
class DiscoveredTheorem:
    """A conjecture evaluated through falsification and/or formal proof search."""

    statement_id: str
    lhs: SymTerm
    rhs: SymTerm
    status: Literal["proved", "empirical", "falsified"]
    proof: ProofTrace | None = None
    counterexample: tuple[int, ...] | None = None
    description_length: int = 0


@dataclass(frozen=True)
class SetPropertyFinding:
    """A relational or irreducible-subset discovery over learned operators."""

    concept_name: str
    elements: tuple[int, ...]
    conjectures: tuple[dict[str, Any], ...] = field(default_factory=tuple)


# ═══════════════════════════════════════════════════════════════════════════
# Domain-Blind Operator Synthesis & Theory Discovery Engine
# ═══════════════════════════════════════════════════════════════════════════


def compile_operator_skill_stream(
    op_name: str,
    arity: int,
    rules: Sequence[RewriteRule],
    *,
    author: str = "math_theory_discovery",
) -> InstructionStream:
    """Compile a learned operator's rewrite clauses into a homoiconic ISA v2 stream."""
    arg_vars: list[Any] = [{"var": f"?arg{i}"} for i in range(arity)]
    term_payload: dict[str, Any] = {
        "op": op_name,
        "args": arg_vars,
    }
    serialized_rules = [r.to_dict() for r in rules]
    return InstructionStream(
        author=author,
        description=f"Evaluate synthesized symbolic operator {op_name}/{arity}",
        instructions=[
            Instruction(
                opcode=Opcode.QUERY,
                params={"node_type": "learned_rule", "limit": 32, "bind": "$r0"},
                cost_estimate=5,
            ),
            Instruction(
                opcode=Opcode.UNIFY,
                params={"pattern": {"skill_name": f"math.{op_name}"}, "bind": "$r1"},
                cost_estimate=5,
            ),
            Instruction(
                opcode=Opcode.EXECUTE,
                params={
                    "capability": "math.term_eval",
                    "params": {"term": term_payload, "rules": serialized_rules, "fuel": 2048},
                    "bind": "$r2",
                },
                cost_estimate=10,
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r2"]}, cost_estimate=0),
        ],
    )


def _eval_ground(
    term: SymTerm,
    rules: Sequence[RewriteRule],
    *,
    zero_op: str = "zero",
    succ_op: str = "succ",
    fuel: int = 2048,
) -> int | None:
    norm, _ = normalize_term(term, rules, fuel=fuel, max_term_size=384)
    return decode_peano(norm, zero_op=zero_op, succ_op=succ_op)


def synthesize_operator_from_examples(
    op_name: str,
    arity: int,
    examples: Sequence[tuple[tuple[int, ...], int]],
    existing_ops: Mapping[str, int],
    existing_rules: Sequence[RewriteRule],
    *,
    zero_op: str = "zero",
    succ_op: str = "succ",
) -> SynthesizedOperator | None:
    """Synthesize minimal-MDL Peano recursive rules for *op_name* matching *examples*.

    Candidate recursive schemas are enumerated strictly from `{zero, succ}` plus
    already-learned operators in *existing_ops* — zero math formulas are hardcoded.
    """
    if arity not in (1, 2) or not examples:
        return None

    zero_t = SymApp(zero_op)
    one_t = sym_app(succ_op, zero_t)
    two_t = sym_app(succ_op, one_t)
    x_var = sym_var("?x")
    y_var = sym_var("?y")
    rec_term = SymApp(op_name, (x_var, y_var) if arity == 2 else (x_var,))

    base_atoms: list[SymTerm] = [zero_t, one_t]
    if arity == 2:
        base_atoms.append(y_var)
        base_atoms.append(sym_app(succ_op, y_var))

    known_bin = [k for k, a in sorted(existing_ops.items()) if a == 2 and k != op_name]
    known_un = [k for k, a in sorted(existing_ops.items()) if a == 1 and k != op_name]

    # Step-body candidate pool ordered ascending by term_size (MDL preference)
    arg_pool: list[SymTerm] = [x_var, sym_app(succ_op, x_var), zero_t, one_t, two_t]
    if arity == 2:
        arg_pool.append(y_var)
    for g in known_bin:
        arg_pool.append(sym_app(g, two_t, x_var))
        arg_pool.append(sym_app(g, x_var, x_var))
    for u in known_un:
        arg_pool.append(sym_app(u, x_var))

    step_candidates: list[SymTerm] = [
        rec_term,
        sym_app(succ_op, rec_term),
        sym_app(succ_op, sym_app(succ_op, rec_term)),
    ]
    for u in known_un:
        step_candidates.append(sym_app(u, rec_term))
    for g in known_bin:
        for arg in arg_pool:
            step_candidates.append(sym_app(g, rec_term, arg))
            step_candidates.append(sym_app(g, arg, rec_term))
            step_candidates.append(sym_app(g, rec_term, sym_app(succ_op, arg)))
        step_candidates.append(sym_app(succ_op, sym_app(g, rec_term, sym_app(succ_op, x_var))))

    # Deduplicate and sort candidates by AST simplicity (MDL)
    seen_s: set[SymTerm] = set()
    uniq_steps: list[SymTerm] = []
    for cand in step_candidates:
        if cand not in seen_s:
            seen_s.add(cand)
            uniq_steps.append(cand)
    uniq_steps.sort(key=lambda t: (term_size(t), repr(t)))
    base_atoms.sort(key=lambda t: (term_size(t), repr(t)))

    # Evaluate MDL pairs (base_rhs, step_rhs)
    pairs = [(b, s) for b in base_atoms for s in uniq_steps]
    pairs.sort(key=lambda pair: (term_size(pair[0]) + term_size(pair[1]), term_size(pair[0])))

    encoded_examples = [
        (
            SymApp(op_name, tuple(peano_term(v, zero_op=zero_op, succ_op=succ_op) for v in args)),
            target,
        )
        for args, target in examples
    ]

    lhs_base = SymApp(op_name, (zero_t, y_var) if arity == 2 else (zero_t,))
    lhs_step = SymApp(
        op_name,
        (sym_app(succ_op, x_var), y_var) if arity == 2 else (sym_app(succ_op, x_var),),
    )

    for base_rhs, step_rhs in pairs:
        if not set(term_variables(base_rhs)).issubset(set(term_variables(lhs_base))):
            continue
        if not set(term_variables(step_rhs)).issubset(set(term_variables(lhs_step))):
            continue
        r_base = RewriteRule(
            rule_id=f"{op_name}_base", lhs=lhs_base, rhs=base_rhs, kind="definition"
        )
        r_step = RewriteRule(
            rule_id=f"{op_name}_step", lhs=lhs_step, rhs=step_rhs, kind="definition"
        )
        trial_rules = [*existing_rules, r_base, r_step]
        if all(
            _eval_ground(q, trial_rules, zero_op=zero_op, succ_op=succ_op) == ans
            for q, ans in encoded_examples
        ):
            mdl = (
                term_size(lhs_base)
                + term_size(base_rhs)
                + term_size(lhs_step)
                + term_size(step_rhs)
            )
            return SynthesizedOperator(
                op_name=op_name,
                arity=arity,
                rules=(r_base, r_step),
                description_length=mdl,
            )
    return None


class MathematicalTheoryEngine:
    """Domain-blind engine orchestrating operator induction, conjecture generation,
    counterexample falsification, and layered structural-induction theorem proving."""

    def __init__(self, *, zero_op: str = "zero", succ_op: str = "succ") -> None:
        self.zero_op = zero_op
        self.succ_op = succ_op
        self.operators: dict[str, int] = {}
        self.definitions: list[RewriteRule] = []
        self.theorems: list[DiscoveredTheorem] = []
        self.falsified: list[DiscoveredTheorem] = []
        self.empirical: list[DiscoveredTheorem] = []

    @property
    def trusted_rules(self) -> list[RewriteRule]:
        """Definitional rules plus concise, oriented proved theorems."""
        # Keep only compact foundational lemmas sorted by MDL so proof branching stays fast.
        proved_indexed = sorted(
            ((i, th) for i, th in enumerate(self.theorems) if th.status == "proved"),
            key=lambda pair: (pair[1].description_length, pair[0]),
        )
        proved_rules: list[RewriteRule] = []
        for _, th in proved_indexed[:24]:
            is_leaf_rhs = isinstance(th.rhs, SymVar) or (
                isinstance(th.rhs, SymApp) and not th.rhs.args
            )
            if is_leaf_rhs and set(term_variables(th.rhs)).issubset(set(term_variables(th.lhs))):
                # Leaf-reducing identity (e.g. op(x,0)=0, op(x,1)=x): one-way simplification
                proved_rules.append(
                    RewriteRule(
                        rule_id=th.statement_id,
                        lhs=th.lhs,
                        rhs=th.rhs,
                        bidirectional=False,
                        kind="axiom",
                    )
                )
            else:
                proved_rules.append(
                    RewriteRule(
                        rule_id=th.statement_id,
                        lhs=th.lhs,
                        rhs=th.rhs,
                        bidirectional=True,
                        kind="lemma",
                    )
                )
        return [*self.definitions, *proved_rules]

    def register_operator(
        self,
        op_name: str,
        arity: int,
        rules: Sequence[RewriteRule],
    ) -> None:
        """Register an explicitly learned operator and its definitional rewrite rules."""
        self.operators[op_name] = arity
        existing_ids = {r.rule_id for r in self.definitions}
        for r in rules:
            if r.rule_id not in existing_ids:
                self.definitions.append(r)
                existing_ids.add(r.rule_id)

    def learn_operator(
        self,
        op_name: str,
        arity: int,
        examples: Sequence[tuple[tuple[int, ...], int]],
    ) -> SynthesizedOperator | None:
        """Induce a new symbolic operator purely from input-output observations."""
        synth = synthesize_operator_from_examples(
            op_name,
            arity,
            examples,
            self.operators,
            self.definitions,
            zero_op=self.zero_op,
            succ_op=self.succ_op,
        )
        if synth is not None:
            self.register_operator(op_name, arity, synth.rules)
        return synth

    def evaluate(self, term: SymTerm) -> int | None:
        """Evaluate a ground symbolic expression using learned definitions."""
        return _eval_ground(term, self.definitions, zero_op=self.zero_op, succ_op=self.succ_op)

    def _enumerate_candidate_terms(
        self,
        *,
        ops: Sequence[str] | None = None,
        max_vars: int = 3,
        max_size: int = 6,
    ) -> list[SymTerm]:
        """Enumerate compact open terms for conjecture discovery."""
        target_ops = list(ops) if ops is not None else sorted(self.operators)
        var_names = ("?x", "?y", "?z")[:max_vars]
        zero_t = SymApp(self.zero_op)
        one_t = sym_app(self.succ_op, zero_t)

        # Level-0 atoms and level-1 applications
        by_depth: list[list[SymTerm]] = [[sym_var(v) for v in var_names] + [zero_t, one_t]]
        base_args = [sym_var(v) for v in var_names] + [zero_t, one_t]
        for v in var_names:
            base_args.append(sym_app(self.succ_op, sym_var(v)))

        lvl1: list[SymTerm] = []
        for op in target_ops:
            arity = self.operators.get(op, 0)
            if arity == 1:
                for a in base_args:
                    t = SymApp(op, (a,))
                    if term_size(t) <= max_size:
                        lvl1.append(t)
            elif arity == 2:
                for a, b in product(base_args, base_args):
                    t = SymApp(op, (a, b))
                    if term_size(t) <= max_size:
                        lvl1.append(t)
        by_depth.append(lvl1)

        # Level-2 compositional ASTs (captures associativity, distributivity, successor absorption)
        comp_pool = [sym_var(v) for v in var_names] + [
            t for t in lvl1 if term_size(t) <= 3 and len(term_variables(t)) <= 2
        ]
        lvl2: list[SymTerm] = []
        for op in target_ops:
            arity = self.operators.get(op, 0)
            if arity == 1:
                for a in lvl1:
                    t = SymApp(op, (a,))
                    if term_size(t) <= max_size:
                        lvl2.append(t)
            elif arity == 2:
                for a in comp_pool:
                    for b in comp_pool:
                        if term_size(a) == 1 and term_size(b) == 1:
                            continue
                        t = SymApp(op, (a, b))
                        if term_size(t) <= max_size:
                            lvl2.append(t)
        for a in lvl1:
            t_succ = sym_app(self.succ_op, a)
            if term_size(t_succ) <= max_size:
                lvl2.append(t_succ)

        seen: set[SymTerm] = set()
        ordered: list[SymTerm] = []
        for group in (*by_depth, lvl2):
            for t in group:
                if t not in seen:
                    seen.add(t)
                    ordered.append(t)
        ordered.sort(key=lambda t: (term_size(t), len(term_variables(t)), repr(t)))
        return ordered

    @staticmethod
    def _canonicalize_pair(lhs: SymTerm, rhs: SymTerm) -> tuple[SymTerm, SymTerm]:
        """Alpha-rename variables canonically (`?x, ?y, ?z...`) so renamed duplicates collapse."""
        std_names = ("?x", "?y", "?z", "?w", "?u", "?v")

        def _rename(a: SymTerm, b: SymTerm) -> tuple[SymTerm, SymTerm]:
            ordered_vars = tuple(dict.fromkeys([*term_variables(a), *term_variables(b)]))
            mapping: dict[str, SymTerm] = {
                v: SymVar(std_names[i] if i < len(std_names) else f"?v{i}")
                for i, v in enumerate(ordered_vars)
            }
            return apply_subst(a, mapping), apply_subst(b, mapping)

        c1 = _rename(lhs, rhs)
        c2 = _rename(rhs, lhs)
        k1 = (term_size(c1[0]), repr(c1[0]), repr(c1[1]))
        k2 = (term_size(c2[0]), repr(c2[0]), repr(c2[1]))
        # Orient complex = simpler, breaking size ties deterministically via lexicographic form
        if term_size(lhs) > term_size(rhs):
            return c1
        if term_size(rhs) > term_size(lhs):
            return c2
        return c1 if k1 >= k2 else c2

    def _witness_signature(
        self,
        term: SymTerm,
        witnesses: Sequence[tuple[int, int, int]],
    ) -> tuple[int, ...] | None:
        vals: list[int] = []
        for wx, wy, wz in witnesses:
            env = {
                "?x": peano_term(wx, zero_op=self.zero_op, succ_op=self.succ_op),
                "?y": peano_term(wy, zero_op=self.zero_op, succ_op=self.succ_op),
                "?z": peano_term(wz, zero_op=self.zero_op, succ_op=self.succ_op),
            }
            ground = apply_subst(term, env)
            res = self.evaluate(ground)
            if res is None:
                return None
            vals.append(res)
        return tuple(vals)

    def _find_counterexample(
        self,
        lhs: SymTerm,
        rhs: SymTerm,
    ) -> tuple[int, ...] | None:
        all_vars = sorted(set(term_variables(lhs)) | set(term_variables(rhs)))
        if not all_vars:
            lv = self.evaluate(lhs)
            rv = self.evaluate(rhs)
            return () if (lv is not None and rv is not None and lv != rv) else None
        bound = 3 if len(all_vars) <= 2 else 2
        for combo in product(range(bound + 1), repeat=len(all_vars)):
            env = {
                v: peano_term(val, zero_op=self.zero_op, succ_op=self.succ_op)
                for v, val in zip(all_vars, combo, strict=True)
            }
            lv = self.evaluate(apply_subst(lhs, env))
            rv = self.evaluate(apply_subst(rhs, env))
            if lv is not None and rv is not None and lv != rv:
                return tuple(combo)
        return None

    def verify_and_commit_conjecture(
        self,
        lhs: SymTerm,
        rhs: SymTerm,
        *,
        statement_id: str | None = None,
        max_expansions: int = 350,
    ) -> DiscoveredTheorem:
        """Falsify-check, then attempt formal equational + structural induction proof."""
        sid = statement_id or f"thm_{uuid.uuid4().hex[:8]}"
        mdl = term_size(lhs) + term_size(rhs)

        # Already identical or falsified by counterexample?
        cex = self._find_counterexample(lhs, rhs)
        if cex is not None:
            th = DiscoveredTheorem(
                statement_id=sid,
                lhs=lhs,
                rhs=rhs,
                status="falsified",
                counterexample=cex,
                description_length=mdl,
            )
            self.falsified.append(th)
            return th

        rules = self.trusted_rules
        eq_proof = prove_equality(lhs, rhs, rules, max_expansions=max_expansions)
        if eq_proof is not None:
            th = DiscoveredTheorem(
                statement_id=sid,
                lhs=lhs,
                rhs=rhs,
                status="proved",
                proof=eq_proof,
                description_length=mdl,
            )
            self.theorems.append(th)
            return th

        # Try structural induction across candidate quantified variables
        cand_vars = tuple(dict.fromkeys([*term_variables(lhs), *term_variables(rhs)]))
        for ind_v in cand_vars:
            ind_proof = prove_by_induction(
                lhs,
                rhs,
                ind_v,
                rules,
                zero_op=self.zero_op,
                succ_op=self.succ_op,
                max_expansions=max_expansions,
            )
            if ind_proof is not None:
                th = DiscoveredTheorem(
                    statement_id=sid,
                    lhs=lhs,
                    rhs=rhs,
                    status="proved",
                    proof=ind_proof,
                    description_length=mdl,
                )
                self.theorems.append(th)
                return th

        th = DiscoveredTheorem(
            statement_id=sid,
            lhs=lhs,
            rhs=rhs,
            status="empirical",
            description_length=mdl,
        )
        self.empirical.append(th)
        return th

    def discover_conjectures_and_theorems(
        self,
        *,
        ops: Sequence[str] | None = None,
        max_vars: int = 3,
        max_expr_size: int = 6,
        max_proofs: int = 16,
    ) -> list[DiscoveredTheorem]:
        """Enumerate candidate algebraic laws, prune false ones, and layer proofs."""
        candidates = self._enumerate_candidate_terms(
            ops=ops, max_vars=max_vars, max_size=max_expr_size
        )
        # Compact diverse witness tuples testing 0, 1, asymmetry (1,2) vs (2,1), and non-trivial 2s
        witnesses = (
            (0, 0, 0),
            (0, 2, 1),
            (1, 0, 2),
            (1, 2, 1),
            (2, 1, 0),
            (2, 2, 2),
            (1, 2, 2),
            (2, 0, 1),
        )
        sig_buckets: dict[tuple[int, ...], list[SymTerm]] = {}
        for term in candidates:
            # Keep only expressions already in definitional normal form so trivial instances
            # like op(0, ?x) or seq(0) collapse immediately without cluttering theorems.
            norm_t, _ = normalize_term(term, self.definitions, fuel=16)
            if norm_t != term:
                continue
            sig = self._witness_signature(term, witnesses)
            if sig is None:
                continue
            sig_buckets.setdefault(sig, []).append(term)

        # Form candidate pairs (complex = simpler) ranked by simplicity (MDL)
        pairs: list[tuple[int, SymTerm, SymTerm]] = []
        seen_pairs: set[tuple[SymTerm, SymTerm]] = {
            (th.lhs, th.rhs) for th in (*self.theorems, *self.falsified, *self.empirical)
        }
        seen_pairs.update({(b, a) for a, b in seen_pairs})

        for group in sig_buckets.values():
            if len(group) < 2:
                continue
            canonical = group[0]
            # Pair simplest canonical representative against other expressions in its equivalence class
            for alt in group[1:]:
                if alt == canonical:
                    continue
                lhs, rhs = self._canonicalize_pair(alt, canonical)
                if lhs == rhs or (lhs, rhs) in seen_pairs or (rhs, lhs) in seen_pairs:
                    continue
                seen_pairs.add((lhs, rhs))
                pairs.append((term_size(lhs) + term_size(rhs), lhs, rhs))

        pairs.sort(
            key=lambda item: (
                item[0],
                -(len(set(term_variables(item[1])) | set(term_variables(item[2])))),
                repr(item[1]),
            )
        )

        from hbllm.hcir.reasoning.term_algebra import match_term

        def _comm_ops() -> set[str]:
            c_ops: set[str] = set()
            for th in self.theorems:
                if (
                    th.status == "proved"
                    and isinstance(th.lhs, SymApp)
                    and isinstance(th.rhs, SymApp)
                    and th.lhs.op == th.rhs.op
                    and len(th.lhs.args) == 2
                    and len(th.rhs.args) == 2
                    and isinstance(th.lhs.args[0], SymVar)
                    and isinstance(th.lhs.args[1], SymVar)
                    and th.lhs.args == (th.rhs.args[1], th.rhs.args[0])
                ):
                    c_ops.add(th.lhs.op)
            return c_ops

        def _comm_sort(term: SymTerm, comm_set: set[str]) -> SymTerm:
            if isinstance(term, SymVar) or not term.args:
                return term
            new_args = tuple(_comm_sort(a, comm_set) for a in term.args)
            if term.op in comm_set and len(new_args) == 2 and repr(new_args[0]) > repr(new_args[1]):
                new_args = (new_args[1], new_args[0])
            return SymApp(term.op, new_args)

        def _is_subsumed(l_term: SymTerm, r_term: SymTerm) -> bool:
            for th in self.theorems:
                if th.status != "proved":
                    continue
                for pl, pr in ((th.lhs, th.rhs), (th.rhs, th.lhs)):
                    env = match_term(pl, l_term)
                    if env is not None and match_term(pr, r_term, env) is not None:
                        return True
            return False

        def _erased_shape(term: SymTerm) -> SymTerm:
            if isinstance(term, SymVar):
                return SymVar("?")
            return SymApp(term.op, tuple(_erased_shape(a) for a in term.args))

        def _proved_shapes() -> set[tuple[SymTerm, SymTerm, int]]:
            shapes: set[tuple[SymTerm, SymTerm, int]] = set()
            for th in self.theorems:
                if th.status == "proved":
                    nv = len(set(term_variables(th.lhs)) | set(term_variables(th.rhs)))
                    sl, sr = _erased_shape(th.lhs), _erased_shape(th.rhs)
                    shapes.add((sl, sr, nv))
                    shapes.add((sr, sl, nv))
            return shapes

        results: list[DiscoveredTheorem] = []
        proved_count = 0
        tried_count = 0
        seen_comm_keys: set[tuple[SymTerm, SymTerm]] = set()
        max_attempts = max(24, max_proofs * 3)
        for idx, (_, lhs, rhs) in enumerate(pairs):
            if proved_count >= max_proofs or tried_count >= max_attempts:
                break
            nv_pair = len(set(term_variables(lhs)) | set(term_variables(rhs)))
            if (_erased_shape(lhs), _erased_shape(rhs), nv_pair) in _proved_shapes():
                continue
            cset = _comm_ops()
            if cset:
                cl, cr = self._canonicalize_pair(_comm_sort(lhs, cset), _comm_sort(rhs, cset))
                if cl == cr or (cl, cr) in seen_comm_keys or (cr, cl) in seen_comm_keys:
                    continue
                seen_comm_keys.add((cl, cr))
            one_way_rules = [r for r in self.trusted_rules if not r.bidirectional]
            nl, _ = normalize_term(lhs, one_way_rules, fuel=16)
            nr, _ = normalize_term(rhs, one_way_rules, fuel=16)
            if nl != lhs or nr != rhs:
                continue
            if _is_subsumed(lhs, rhs):
                continue
            # Skip pairs already immediately implied by currently trusted definitions & lemmas
            if (
                prove_equality(lhs, rhs, self.trusted_rules, max_expansions=24, max_term_size=36)
                is not None
            ):
                continue
            tried_count += 1
            res = self.verify_and_commit_conjecture(
                lhs, rhs, statement_id=f"law_{len(self.theorems) + idx}", max_expansions=280
            )
            results.append(res)
            if res.status == "proved":
                proved_count += 1

        # Fixed-point pass: retry simplest non-subsumed empirical conjectures with new lemmas
        for _retry_round in range(2):
            if not self.empirical or proved_count >= max_proofs:
                break
            still_empirical: list[DiscoveredTheorem] = []
            progressed = False
            pending = sorted(self.empirical, key=lambda t: (t.description_length, t.statement_id))
            self.empirical.clear()
            retried_budget = 0
            for emp in pending:
                nv_emp = len(set(term_variables(emp.lhs)) | set(term_variables(emp.rhs)))
                if (
                    _erased_shape(emp.lhs),
                    _erased_shape(emp.rhs),
                    nv_emp,
                ) in _proved_shapes() or _is_subsumed(emp.lhs, emp.rhs):
                    continue
                if proved_count >= max_proofs or retried_budget >= 10:
                    still_empirical.append(emp)
                    continue
                retried_budget += 1
                retried = self.verify_and_commit_conjecture(
                    emp.lhs,
                    emp.rhs,
                    statement_id=emp.statement_id,
                    max_expansions=320,
                )
                if retried.status == "proved":
                    proved_count += 1
                    progressed = True
                    # Self.verify_and_commit_conjecture already appended to self.theorems
                    results = [
                        retried if r.statement_id == emp.statement_id else r for r in results
                    ]
                    if all(r.statement_id != retried.statement_id for r in results):
                        results.append(retried)
                elif retried.status == "empirical":
                    # Avoid infinite self.empirical duplication (verify appended it)
                    still_empirical.append(self.empirical.pop())
            self.empirical.extend(still_empirical)
            if not progressed:
                break

        return results

    def discover_irreducible_class(
        self,
        product_op: str,
        sum_op: str | None = None,
        *,
        limit: int = 18,
    ) -> SetPropertyFinding:
        """Discover composite vs. irreducible (prime-like) subsets from a learned binary op."""
        if product_op not in self.operators or self.operators[product_op] != 2:
            return SetPropertyFinding(concept_name="irreducibles", elements=())

        composites: set[int] = set()
        for a in range(2, limit + 1):
            for b in range(2, limit + 1):
                if a * b > limit * 2:
                    break
                val = self.evaluate(
                    SymApp(
                        product_op,
                        (
                            peano_term(a, zero_op=self.zero_op, succ_op=self.succ_op),
                            peano_term(b, zero_op=self.zero_op, succ_op=self.succ_op),
                        ),
                    )
                )
                if val is not None and 2 <= val <= limit:
                    composites.add(val)

        irreducibles = tuple(n for n in range(2, limit + 1) if n not in composites)
        conjectures: list[dict[str, Any]] = []

        # Probe universal parity hypothesis over discovered irreducibles (e.g., divisibility by 2)
        even_set = set()
        for k in range(1, limit // 2 + 1):
            val = self.evaluate(
                SymApp(
                    product_op,
                    (
                        peano_term(2, zero_op=self.zero_op, succ_op=self.succ_op),
                        peano_term(k, zero_op=self.zero_op, succ_op=self.succ_op),
                    ),
                )
            )
            if val is not None:
                even_set.add(val)

        even_irred = [p for p in irreducibles if p in even_set]
        conjectures.append(
            {
                "claim": "all_irreducibles_non_even",
                "status": "falsified" if even_irred else "empirical",
                "counterexample": even_irred[0] if even_irred else None,
            }
        )
        gt2_irred_even = [p for p in irreducibles if p > 2 and p in even_set]
        if len(irreducibles) >= 3 and not gt2_irred_even:
            conjectures.append(
                {
                    "claim": "irreducibles_gt2_are_odd",
                    "status": "empirical",
                    "support_count": sum(1 for p in irreducibles if p > 2),
                }
            )

        # If additive operator is also learned, check Goldbach-like pairwise decomposition on evens >= 4
        if sum_op is not None and sum_op in self.operators and self.operators[sum_op] == 2:
            target_evens = [e for e in sorted(even_set) if 4 <= e <= limit]
            irred_sums: set[int] = set()
            for i, p in enumerate(irreducibles):
                for q in irreducibles[i:]:
                    s_val = self.evaluate(
                        SymApp(
                            sum_op,
                            (
                                peano_term(p, zero_op=self.zero_op, succ_op=self.succ_op),
                                peano_term(q, zero_op=self.zero_op, succ_op=self.succ_op),
                            ),
                        )
                    )
                    if s_val is not None:
                        irred_sums.add(s_val)
            missed = [e for e in target_evens if e not in irred_sums]
            conjectures.append(
                {
                    "claim": "even_gt2_sum_of_two_irreducibles",
                    "status": "falsified" if missed else "empirical",
                    "support_count": len(target_evens) - len(missed),
                    "total_tested": len(target_evens),
                    "counterexample": missed[0] if missed else None,
                }
            )

        return SetPropertyFinding(
            concept_name=f"irreducible_under_{product_op}",
            elements=irreducibles,
            conjectures=tuple(conjectures),
        )


# ═══════════════════════════════════════════════════════════════════════════
# HCIR Reasoning Operator Integration (Zero-Direct-Mutation Contract)
# ═══════════════════════════════════════════════════════════════════════════


class MathematicalDiscoveryOperator:
    """ReasoningOperator synthesizing symbolic math operators and proving algebraic theorems."""

    @property
    def operator_id(self) -> str:
        return "mathematical_discovery"

    @property
    def operator_name(self) -> str:
        return "Symbolic Mathematical Discovery & Prover"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        params = dict(problem.parameters)
        if (
            "math_examples" in params
            or "math_conjecture" in params
            or params.get("discover_theories")
        ):
            return 0.98
        view = context.graph_view
        rules = view.nodes_by_type(HCIRNodeType.LEARNED_RULE)
        has_math_rules = any(
            isinstance(r, LearnedRuleNode) and r.domain == "math_theory" for r in rules
        )
        if has_math_rules and problem.problem_type in (
            ProblemType.GENERALIZATION,
            ProblemType.CONSTRAINT,
            ProblemType.CUSTOM,
        ):
            return 0.75
        return 0.0

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        return ResourceCost(wall_clock_ms=25.0, nodes_read=max(1, context.graph_view.node_count))

    def _hydrate_engine(self, view: FrozenGraphView) -> MathematicalTheoryEngine:
        engine = MathematicalTheoryEngine()
        for node in view.nodes_by_type(HCIRNodeType.SKILL):
            if not isinstance(node, SkillNode):
                continue
            meta = node.precondition_pattern
            if isinstance(meta, Mapping) and meta.get("domain") == "math_theory":
                op_name = str(meta.get("op", ""))
                arity = int(meta.get("arity", 0))
                raw_rules = meta.get("rewrite_rules", ())
                if op_name and arity in (1, 2) and isinstance(raw_rules, Sequence):
                    parsed = [RewriteRule.from_dict(r) for r in raw_rules]
                    engine.register_operator(op_name, arity, parsed)
        return engine

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        start = time.perf_counter()
        params = dict(problem.parameters)
        engine = self._hydrate_engine(context.graph_view)
        ops: list[TransactionOperation] = []
        created_ids: list[str] = []
        synthesized_ops: list[str] = []
        proved_theorems: list[dict[str, Any]] = []
        falsified_claims: list[dict[str, Any]] = []

        # 1. Induce operators in fixed-point passes so composite ops wait for helper ops
        raw_demos = params.get("math_examples")
        if isinstance(raw_demos, Sequence):
            pending_demos = list(raw_demos)
            while pending_demos:
                next_pending: list[Any] = []
                progressed = False
                for demo in pending_demos:
                    op_name = str(demo["op_name"])
                    arity = int(demo["arity"])
                    ex_pairs = [
                        (tuple(int(x) for x in pair[0]), int(pair[1])) for pair in demo["examples"]
                    ]
                    synth = engine.learn_operator(op_name, arity, ex_pairs)
                    if synth is None:
                        next_pending.append(demo)
                        continue
                    progressed = True
                    synthesized_ops.append(op_name)
                    skill_id = f"skill_math_{op_name}"
                    rule_dicts = [r.to_dict() for r in synth.rules]
                    stream = compile_operator_skill_stream(op_name, arity, list(engine.definitions))
                    skill_node = SkillNode(
                        id=skill_id,
                        skill_name=f"math.{op_name}",
                        description=f"Experience-learned symbolic operator {op_name}/{arity}",
                        precondition_pattern={
                            "domain": "math_theory",
                            "op": op_name,
                            "arity": arity,
                            "rewrite_rules": rule_dicts,
                        },
                        postcondition_pattern={
                            "domain": "math_theory",
                            "op": op_name,
                            "arity": arity,
                        },
                        bytecode_stream=stream.model_dump(),
                        provenance=Provenance(
                            created_by=self.operator_id,
                            source_type="observed",
                            reason=f"Synthesized symbolic operator {op_name}/{arity} from examples",
                        ),
                    )
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=skill_id,
                            node_data=skill_node.model_dump(),
                        )
                    )
                    created_ids.append(skill_id)
                    for rr in synth.rules:
                        rn = LearnedRuleNode(
                            id=f"rule_{rr.rule_id}",
                            condition=format_term(rr.lhs),
                            prediction=format_term(rr.rhs),
                            confidence=1.0,
                            domain="math_theory",
                            precondition_pattern={"rule": rr.to_dict()},
                            provenance=Provenance(
                                created_by=self.operator_id,
                                source_type="observed",
                                reason=f"Synthesized rewrite clause {rr.rule_id}",
                            ),
                        )
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.UPSERT_NODE,
                                node_id=rn.id,
                                node_data=rn.model_dump(),
                            )
                        )
                        edge = HCIREdge(
                            sources=[skill_id],
                            targets=[rn.id],
                            edge_type=HCIREdgeType.DERIVED_FROM,
                        )
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge_id=edge.id,
                                edge_data=edge.model_dump(),
                            )
                        )
                        created_ids.append(rn.id)
                if not progressed:
                    break
                pending_demos = next_pending

        # 2. Prove or falsify explicit conjecture if provided
        explicit_conj = params.get("math_conjecture")
        if isinstance(explicit_conj, Mapping):
            from hbllm.hcir.reasoning.term_algebra import term_from_dict

            lhs = term_from_dict(explicit_conj["lhs"])
            rhs = term_from_dict(explicit_conj["rhs"])
            th = engine.verify_and_commit_conjecture(lhs, rhs)
            if th.status == "proved":
                proved_theorems.append(
                    {
                        "id": th.statement_id,
                        "claim": f"{format_term(th.lhs)} = {format_term(th.rhs)}",
                        "method": th.proof.method if th.proof else "equational",
                    }
                )
            elif th.status == "falsified":
                falsified_claims.append(
                    {
                        "id": th.statement_id,
                        "claim": f"{format_term(th.lhs)} = {format_term(th.rhs)}",
                        "counterexample": th.counterexample,
                    }
                )

        # 3. Discover new theories over currently known operators
        if params.get("discover_theories"):
            max_proofs = int(params.get("max_proofs", 12))
            max_vars = int(params.get("max_vars", 3))
            discovered = engine.discover_conjectures_and_theorems(
                max_vars=max_vars,
                max_proofs=max_proofs,
            )
            for th in discovered:
                claim_str = f"{format_term(th.lhs)} = {format_term(th.rhs)}"
                if th.status == "proved":
                    proved_theorems.append(
                        {
                            "id": th.statement_id,
                            "claim": claim_str,
                            "method": th.proof.method if th.proof else "equational",
                            "ind_var": th.proof.ind_var if th.proof else None,
                        }
                    )
                    bnode = BeliefNode(
                        id=f"belief_thm_{th.statement_id}",
                        claim=claim_str,
                        epistemic_confidence=1.0,
                        belief_type="theorem",
                        properties={
                            "domain": "math_theory",
                            "status": "proved",
                            "method": th.proof.method if th.proof else "equational",
                            "ind_var": th.proof.ind_var if th.proof else None,
                            "used_rules": list(th.proof.used_rule_ids) if th.proof else [],
                        },
                        provenance=Provenance(
                            created_by=self.operator_id,
                            source_type="inferred",
                            reason=f"Formally proved theorem ({th.proof.method if th.proof else 'equational'})",
                        ),
                    )
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=bnode.id,
                            node_data=bnode.model_dump(),
                        )
                    )
                    created_ids.append(bnode.id)
                elif th.status == "falsified":
                    falsified_claims.append(
                        {
                            "id": th.statement_id,
                            "claim": claim_str,
                            "counterexample": th.counterexample,
                        }
                    )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        status = (
            ResultStatus.SUCCESS
            if (synthesized_ops or proved_theorems or falsified_claims)
            else ResultStatus.NO_RESULT
        )
        return CognitiveResult(
            status=status,
            operator_id=self.operator_id,
            conclusions={
                "synthesized_operators": synthesized_ops,
                "proved_theorems": proved_theorems,
                "falsified_claims": falsified_claims,
            },
            proposed_transitions=ops,
            confidence=1.0 if proved_theorems else 0.85,
            provenance_chains=[
                ProvenanceChain(
                    conclusion=f"math_theory:synthesized={len(synthesized_ops)},proved={len(proved_theorems)}",
                    evidence_node_ids=created_ids,
                    operator_id=self.operator_id,
                    reasoning_steps=[
                        f"synthesized={len(synthesized_ops)}",
                        f"proved={len(proved_theorems)}",
                        f"falsified={len(falsified_claims)}",
                    ],
                    confidence=1.0 if proved_theorems else 0.85,
                )
            ],
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                operators_invoked=1,
                nodes_read=max(1, context.graph_view.node_count),
            ),
        )


__all__ = [
    "DiscoveredTheorem",
    "MathematicalDiscoveryOperator",
    "MathematicalTheoryEngine",
    "SetPropertyFinding",
    "SynthesizedOperator",
    "compile_operator_skill_stream",
    "synthesize_operator_from_examples",
]
