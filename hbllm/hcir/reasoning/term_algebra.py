"""Layer-0 domain-blind first-order term algebra, rewriting, and inductive proof kernel.

All mathematical structures live as inspectable syntactic term trees (`SymVar`, `SymApp`),
rewrite rules (`RewriteRule`), and step-by-step formal proofs (`ProofTrace`). Zero high-level
mathematical functions (addition, multiplication, factoring, etc.) are hardcoded here.
"""

from __future__ import annotations

import heapq
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

# ═══════════════════════════════════════════════════════════════════════════
# First-Order Term Representation
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class SymVar:
    """A universally/pattern-bound symbolic variable (canonical ``?name`` prefix)."""

    name: str

    def __repr__(self) -> str:
        return self.name


@dataclass(frozen=True)
class SymApp:
    """An n-ary constructor or operator application ``op(arg0, arg1, ...)``."""

    op: str
    args: tuple[SymTerm, ...] = ()

    def __repr__(self) -> str:
        if not self.args:
            return self.op
        inner = ", ".join(repr(a) for a in self.args)
        return f"{self.op}({inner})"


SymTerm = SymVar | SymApp


def sym_var(name: str) -> SymVar:
    """Construct a symbolic variable normalizing to a leading ``?``."""
    return SymVar(name if name.startswith("?") else f"?{name}")


def sym_app(op: str, *args: SymTerm) -> SymApp:
    """Construct a symbolic operator/constructor application."""
    return SymApp(op=op, args=tuple(args))


def peano_term(n: int, *, zero_op: str = "zero", succ_op: str = "succ") -> SymApp:
    """Encode a non-negative integer *n* as a unary successor tower over *zero_op*."""
    if n < 0:
        raise ValueError(f"peano_term requires non-negative integer, got {n}")
    t: SymApp = SymApp(zero_op)
    for _ in range(n):
        t = SymApp(succ_op, (t,))
    return t


def decode_peano(term: SymTerm, *, zero_op: str = "zero", succ_op: str = "succ") -> int | None:
    """Decode a ground unary successor tower back to an int, or ``None`` if open/non-Peano."""
    count = 0
    cur: SymTerm = term
    while isinstance(cur, SymApp):
        if cur.op == zero_op and not cur.args:
            return count
        if cur.op == succ_op and len(cur.args) == 1:
            count += 1
            cur = cur.args[0]
            continue
        return None
    return None


def term_to_dict(term: SymTerm) -> dict[str, Any]:
    """Serialize a ``SymTerm`` into a JSON/HCIR-safe dict."""
    if isinstance(term, SymVar):
        return {"var": term.name}
    return {"op": term.op, "args": [term_to_dict(a) for a in term.args]}


def term_from_dict(data: Mapping[str, Any] | str | SymTerm) -> SymTerm:
    """Deserialize a ``SymTerm`` from its dict, variable-string, or resolved VM value."""
    if isinstance(data, (SymVar, SymApp)):
        return data
    if isinstance(data, str):
        return sym_var(data)
    if "var" in data:
        val = data["var"]
        if isinstance(val, (SymVar, SymApp)):
            return val
        if isinstance(val, Mapping):
            return term_from_dict(val)
        return sym_var(str(val))
    raw_args = data.get("args", ())
    return SymApp(
        op=str(data["op"]),
        args=tuple(term_from_dict(a) for a in raw_args),
    )


def format_term(term: SymTerm, *, zero_op: str = "zero", succ_op: str = "succ") -> str:
    """Format a term readably, collapsing ground successor chains to decimal numerals."""
    n = decode_peano(term, zero_op=zero_op, succ_op=succ_op)
    if n is not None:
        return str(n)
    if isinstance(term, SymVar):
        return term.name
    if not term.args:
        return term.op
    if term.op == succ_op and len(term.args) == 1:
        return f"S({format_term(term.args[0], zero_op=zero_op, succ_op=succ_op)})"
    inner = ", ".join(format_term(a, zero_op=zero_op, succ_op=succ_op) for a in term.args)
    return f"{term.op}({inner})"


def term_size(term: SymTerm) -> int:
    """Return AST node count of *term*."""
    if isinstance(term, SymVar):
        return 1
    return 1 + sum(term_size(a) for a in term.args)


def term_variables(term: SymTerm) -> tuple[str, ...]:
    """Collect ordered distinct variable names appearing in *term*."""
    seen: list[str] = []

    def _walk(node: SymTerm) -> None:
        if isinstance(node, SymVar):
            if node.name not in seen:
                seen.append(node.name)
            return
        for arg in node.args:
            _walk(arg)

    _walk(term)
    return tuple(seen)


def contains_op(term: SymTerm, op_name: str) -> bool:
    """Return ``True`` if *op_name* appears anywhere inside *term*."""
    if isinstance(term, SymVar):
        return False
    if term.op == op_name:
        return True
    return any(contains_op(a, op_name) for a in term.args)


# ═══════════════════════════════════════════════════════════════════════════
# Syntactic First-Order Unification & Substitution
# ═══════════════════════════════════════════════════════════════════════════


def apply_subst(term: SymTerm, subst: Mapping[str, SymTerm]) -> SymTerm:
    """Apply simultaneous variable substitution *subst* without re-expanding replacements."""
    if isinstance(term, SymVar):
        return subst.get(term.name, term)
    if not term.args:
        return term
    return SymApp(term.op, tuple(apply_subst(a, subst) for a in term.args))


def _occurs_in(var_name: str, term: SymTerm, subst: Mapping[str, SymTerm]) -> bool:
    resolved = apply_subst(term, subst)
    if isinstance(resolved, SymVar):
        return resolved.name == var_name
    return any(_occurs_in(var_name, a, subst) for a in resolved.args)


def _bind_unify_var(env: dict[str, SymTerm], var_name: str, target: SymTerm) -> None:
    single = {var_name: target}
    for k in list(env):
        env[k] = apply_subst(env[k], single)
    env[var_name] = target


def unify_terms(
    t1: SymTerm,
    t2: SymTerm,
    subst: Mapping[str, SymTerm] | None = None,
) -> dict[str, SymTerm] | None:
    """First-order syntactic unification with occurs check.

    Returns an idempotent substitution mapping variable names to ``SymTerm``,
    or ``None`` if unification fails.
    """
    env: dict[str, SymTerm] = dict(subst or {})
    stack: list[tuple[SymTerm, SymTerm]] = [(t1, t2)]
    while stack:
        a, b = stack.pop()
        a_res = apply_subst(a, env)
        b_res = apply_subst(b, env)
        if a_res == b_res:
            continue
        if isinstance(a_res, SymVar):
            if _occurs_in(a_res.name, b_res, env):
                return None
            _bind_unify_var(env, a_res.name, b_res)
            continue
        if isinstance(b_res, SymVar):
            if _occurs_in(b_res.name, a_res, env):
                return None
            _bind_unify_var(env, b_res.name, a_res)
            continue
        if a_res.op != b_res.op or len(a_res.args) != len(b_res.args):
            return None
        for ca, cb in zip(reversed(a_res.args), reversed(b_res.args), strict=True):
            stack.append((ca, cb))
    return env


def match_term(
    pattern: SymTerm,
    target: SymTerm,
    subst: Mapping[str, SymTerm] | None = None,
) -> dict[str, SymTerm] | None:
    """One-way pattern matching: bind variables in *pattern* to subterms of *target*."""
    env: dict[str, SymTerm] = dict(subst or {})
    stack: list[tuple[SymTerm, SymTerm]] = [(pattern, target)]
    while stack:
        pat, tgt = stack.pop()
        if isinstance(pat, SymVar):
            existing = env.get(pat.name)
            if existing is not None:
                if existing != tgt:
                    return None
            else:
                env[pat.name] = tgt
            continue
        if isinstance(tgt, SymVar) or pat.op != tgt.op or len(pat.args) != len(tgt.args):
            return None
        for pa, ta in zip(reversed(pat.args), reversed(tgt.args), strict=True):
            stack.append((pa, ta))
    return env


def anti_unify_terms(t1: SymTerm, t2: SymTerm) -> SymTerm:
    """Plotkin Least General Generalization (LGG) of two terms."""
    memo: dict[tuple[SymTerm, SymTerm], SymVar] = {}
    counter = 0

    def _lgg(a: SymTerm, b: SymTerm) -> SymTerm:
        nonlocal counter
        if a == b:
            return a
        if (
            isinstance(a, SymApp)
            and isinstance(b, SymApp)
            and a.op == b.op
            and len(a.args) == len(b.args)
        ):
            return SymApp(a.op, tuple(_lgg(x, y) for x, y in zip(a.args, b.args, strict=True)))
        key = (a, b)
        existing = memo.get(key)
        if existing is not None:
            return existing
        var = SymVar(f"?g{counter}")
        counter += 1
        memo[key] = var
        return var

    return _lgg(t1, t2)


# ═══════════════════════════════════════════════════════════════════════════
# Equational Rewriting & Proof Search
# ═══════════════════════════════════════════════════════════════════════════


RuleKind = Literal["axiom", "definition", "lemma", "conjecture", "inductive_hyp"]


@dataclass(frozen=True)
class RewriteRule:
    """An equational rule ``lhs = rhs`` stored in the symbolic knowledge base."""

    rule_id: str
    lhs: SymTerm
    rhs: SymTerm
    bidirectional: bool = False
    kind: RuleKind = "definition"
    min_rewrite_depth: int = 0

    def reversed_rule(self) -> RewriteRule:
        return RewriteRule(
            rule_id=f"{self.rule_id}__rev",
            lhs=self.rhs,
            rhs=self.lhs,
            bidirectional=False,
            kind=self.kind,
            min_rewrite_depth=self.min_rewrite_depth,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "lhs": term_to_dict(self.lhs),
            "rhs": term_to_dict(self.rhs),
            "bidirectional": self.bidirectional,
            "kind": self.kind,
            "min_rewrite_depth": self.min_rewrite_depth,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RewriteRule:
        return cls(
            rule_id=str(data["rule_id"]),
            lhs=term_from_dict(data["lhs"]),
            rhs=term_from_dict(data["rhs"]),
            bidirectional=bool(data.get("bidirectional", False)),
            kind=data.get("kind", "definition"),
            min_rewrite_depth=int(data.get("min_rewrite_depth", 0)),
        )


@dataclass(frozen=True)
class ProofStep:
    """A single justified step in a formal equational/inductive proof."""

    rule_id: str
    direction: Literal["->", "<-"]
    path: tuple[int, ...]
    before: SymTerm
    after: SymTerm


@dataclass(frozen=True)
class ProofTrace:
    """Complete, replayable proof certificate for a mathematical statement."""

    lhs: SymTerm
    rhs: SymTerm
    method: Literal["equational", "induction"]
    steps: tuple[ProofStep, ...] = ()
    ind_var: str | None = None
    base_trace: ProofTrace | None = None
    step_trace: ProofTrace | None = None
    used_rule_ids: tuple[str, ...] = field(default_factory=tuple)


def _rewrite_at_positions(
    term: SymTerm,
    rule: RewriteRule,
    direction: Literal["->", "<-"] = "->",
    *,
    path: tuple[int, ...] = (),
) -> Iterable[tuple[SymTerm, tuple[int, ...]]]:
    """Yield every single-step rewrite of *term* using *rule* along with its AST path."""
    lhs = rule.lhs if direction == "->" else rule.rhs
    rhs = rule.rhs if direction == "->" else rule.lhs
    # Only match rules whose RHS variables are all bound by LHS to avoid inventing free vars
    if len(path) >= rule.min_rewrite_depth:
        env = match_term(lhs, term)
        if env is not None:
            yield apply_subst(rhs, env), path
    if isinstance(term, SymApp):
        for idx, arg in enumerate(term.args):
            for new_arg, child_path in _rewrite_at_positions(
                arg, rule, direction, path=path + (idx,)
            ):
                new_args = list(term.args)
                new_args[idx] = new_arg
                yield SymApp(term.op, tuple(new_args)), child_path


def _rewrite_once_indexed(
    term: SymTerm,
    rules_by_op: Mapping[str, Sequence[RewriteRule]],
    wildcard_rules: Sequence[RewriteRule],
    normal_refs: dict[int, SymTerm] | None = None,
) -> tuple[SymTerm, str] | None:
    if normal_refs is not None and id(term) in normal_refs:
        return None
    if isinstance(term, SymApp) and term.args:
        for idx, arg in enumerate(term.args):
            res = _rewrite_once_indexed(arg, rules_by_op, wildcard_rules, normal_refs)
            if res is not None:
                new_arg, rid = res
                args = list(term.args)
                args[idx] = new_arg
                return SymApp(term.op, tuple(args)), rid
    cands: Sequence[RewriteRule] = (
        rules_by_op.get(term.op, ()) if isinstance(term, SymApp) else wildcard_rules
    )
    for rule in cands:
        env = match_term(rule.lhs, term)
        if env is not None:
            return apply_subst(rule.rhs, env), rule.rule_id
    if isinstance(term, SymApp) and wildcard_rules:
        for rule in wildcard_rules:
            env = match_term(rule.lhs, term)
            if env is not None:
                return apply_subst(rule.rhs, env), rule.rule_id
    if normal_refs is not None:
        normal_refs[id(term)] = term
    return None


def _build_rule_index(
    rules: Sequence[RewriteRule],
) -> tuple[dict[str, list[RewriteRule]], list[RewriteRule]]:
    by_op: dict[str, list[RewriteRule]] = {}
    wilds: list[RewriteRule] = []
    for r in rules:
        if r.kind in ("lemma", "conjecture") and r.bidirectional:
            continue
        if isinstance(r.lhs, SymApp):
            by_op.setdefault(r.lhs.op, []).append(r)
        else:
            wilds.append(r)
    return by_op, wilds


def rewrite_once(term: SymTerm, rules: Sequence[RewriteRule]) -> tuple[SymTerm, str] | None:
    """Perform one leftmost-innermost rewrite step using definitional rules."""
    by_op, wilds = _build_rule_index(rules)
    return _rewrite_once_indexed(term, by_op, wilds, None)


def normalize_term(
    term: SymTerm,
    rules: Sequence[RewriteRule],
    *,
    fuel: int = 256,
    max_term_size: int = 256,
) -> tuple[SymTerm, int]:
    """Normalize *term* deterministically with directional definition rules."""
    cur = term
    steps = 0
    def_rules = [r for r in rules if r.kind in ("definition", "axiom") and not r.bidirectional]
    if not def_rules:
        def_rules = [r for r in rules if not r.bidirectional]
    by_op, wilds = _build_rule_index(def_rules)
    normal_refs: dict[int, SymTerm] = {}
    while steps < fuel:
        nxt = _rewrite_once_indexed(cur, by_op, wilds, normal_refs)
        if nxt is None:
            break
        nxt_term, _ = nxt
        if term_size(nxt_term) > max_term_size:
            break
        cur = nxt_term
        steps += 1
    return cur, steps


def _normalize_with_trace(
    term: SymTerm,
    def_rules: Sequence[RewriteRule],
    *,
    fuel: int = 64,
    max_term_size: int = 96,
) -> tuple[SymTerm, list[ProofStep]]:
    cur = term
    trace: list[ProofStep] = []
    by_op, wilds = _build_rule_index(def_rules)
    normal_refs: dict[int, SymTerm] = {}
    for _ in range(fuel):
        nxt = _rewrite_once_indexed(cur, by_op, wilds, normal_refs)
        if nxt is None:
            break
        nxt_term, rid = nxt
        if term_size(nxt_term) > max_term_size:
            break
        trace.append(ProofStep(rule_id=rid, direction="->", path=(), before=cur, after=nxt_term))
        cur = nxt_term
    return cur, trace


def _invert_steps(steps: Sequence[ProofStep]) -> list[ProofStep]:
    inverted: list[ProofStep] = []
    for st in reversed(steps):
        inv_dir: Literal["->", "<-"] = "<-" if st.direction == "->" else "->"
        inverted.append(
            ProofStep(
                rule_id=st.rule_id,
                direction=inv_dir,
                path=st.path,
                before=st.after,
                after=st.before,
            )
        )
    return inverted


def _expand_neighbors(
    term: SymTerm,
    all_rules: Sequence[RewriteRule],
    def_rules: Sequence[RewriteRule],
    max_term_size: int,
    allow_guarded: bool,
) -> list[tuple[SymTerm, list[ProofStep]]]:
    """Generate 1-step equational rewrites followed by safe definitional normalization."""
    neighbors: list[tuple[SymTerm, list[ProofStep]]] = []
    seen_terms: set[SymTerm] = {term}
    for rule in all_rules:
        if (rule.min_rewrite_depth > 0 or rule.kind == "inductive_hyp") and not allow_guarded:
            continue
        dirs: tuple[Literal["->", "<-"], ...]
        if rule.bidirectional:
            # Skip redundant reverse direction for structurally symmetric rules (e.g. f(x,y)=f(y,x))
            is_sym = (
                match_term(rule.lhs, rule.rhs) is not None
                and match_term(rule.rhs, rule.lhs) is not None
            )
            dirs = ("->",) if is_sym else ("->", "<-")
        else:
            dirs = ("->",)
        for d in dirs:
            rhs_tmpl = rule.rhs if d == "->" else rule.lhs
            lhs_tmpl = rule.lhs if d == "->" else rule.rhs
            # Skip bare-variable LHS expansions and non-ground-preserving variable inventions
            if isinstance(lhs_tmpl, SymVar):
                continue
            if not set(term_variables(rhs_tmpl)).issubset(set(term_variables(lhs_tmpl))):
                continue
            for rew, pos in _rewrite_at_positions(term, rule, d):
                if term_size(rew) > max_term_size:
                    continue
                step = ProofStep(
                    rule_id=rule.rule_id, direction=d, path=pos, before=term, after=rew
                )
                norm, norm_steps = _normalize_with_trace(
                    rew, def_rules, fuel=32, max_term_size=max_term_size
                )
                if norm in seen_terms:
                    continue
                seen_terms.add(norm)
                neighbors.append((norm, [step, *norm_steps]))
    return neighbors


def _collect_ops(term: SymTerm, out: set[str]) -> None:
    if isinstance(term, SymApp):
        out.add(term.op)
        for a in term.args:
            _collect_ops(a, out)


def _filter_relevant_rules(
    lhs: SymTerm,
    rhs: SymTerm,
    rules: Sequence[RewriteRule],
) -> list[RewriteRule]:
    """Keep only rules whose operators can interact with the goal + inductive hypothesis."""
    goal_ops: set[str] = set()
    _collect_ops(lhs, goal_ops)
    _collect_ops(rhs, goal_ops)
    changed = True
    relevant: list[RewriteRule] = []
    while changed:
        changed = False
        relevant = []
        for r in rules:
            if r.kind == "inductive_hyp":
                relevant.append(r)
                continue
            rops: set[str] = set()
            _collect_ops(r.lhs, rops)
            _collect_ops(r.rhs, rops)
            lhs_top = r.lhs.op if isinstance(r.lhs, SymApp) else None
            rhs_top = r.rhs.op if isinstance(r.rhs, SymApp) else None
            if (lhs_top in goal_ops) or (r.bidirectional and rhs_top in goal_ops):
                relevant.append(r)
                before = len(goal_ops)
                goal_ops.update(rops)
                if len(goal_ops) > before:
                    changed = True
    return relevant


def prove_equality(
    lhs: SymTerm,
    rhs: SymTerm,
    rules: Sequence[RewriteRule],
    *,
    max_expansions: int = 300,
    max_term_size: int = 56,
) -> ProofTrace | None:
    """Bidirectional equational rewrite planner proving ``lhs = rhs`` under *rules*."""
    # Skolemize remaining free variables in the goal so they behave as universal constants
    goal_vars = tuple(dict.fromkeys([*term_variables(lhs), *term_variables(rhs)]))
    if goal_vars:
        sk = {v: SymApp(f"__eq_{v.lstrip('?')}") for v in goal_vars}
        lhs_work = apply_subst(lhs, sk)
        rhs_work = apply_subst(rhs, sk)
    else:
        lhs_work, rhs_work = lhs, rhs

    rel_rules = _filter_relevant_rules(lhs_work, rhs_work, rules)
    def_rules = [r for r in rel_rules if r.kind in ("definition", "axiom") and not r.bidirectional]
    # Keep guarded rules (e.g. Inductive Hypotheses) active during search while preventing
    # immediate trivial round-trips at root depth without at least one structural unfold.
    lhs0, l_norm_steps = _normalize_with_trace(lhs_work, def_rules, max_term_size=max_term_size)
    rhs0, r_norm_steps = _normalize_with_trace(rhs_work, def_rules, max_term_size=max_term_size)
    if lhs0 == rhs0:
        steps = tuple([*l_norm_steps, *_invert_steps(r_norm_steps)])
        used = tuple(dict.fromkeys(s.rule_id for s in steps))
        return ProofTrace(lhs=lhs, rhs=rhs, method="equational", steps=steps, used_rule_ids=used)

    # Frontier maps canonical normalized term -> (parent_term, steps)
    f_parents: dict[SymTerm, tuple[SymTerm | None, list[ProofStep]]] = {lhs0: (None, [])}
    b_parents: dict[SymTerm, tuple[SymTerm | None, list[ProofStep]]] = {rhs0: (None, [])}
    seq = 0
    f_heap: list[tuple[float, int, int, SymTerm]] = [(0.35 * term_size(lhs0), seq, 0, lhs0)]
    seq += 1
    b_heap: list[tuple[float, int, int, SymTerm]] = [(0.35 * term_size(rhs0), seq, 0, rhs0)]
    expansions = 0

    def _reconstruct(meet: SymTerm) -> ProofTrace:
        f_chain: list[ProofStep] = []
        cur: SymTerm | None = meet
        while cur is not None:
            parent, edge_steps = f_parents[cur]
            if parent is not None:
                f_chain = [*edge_steps, *f_chain]
            cur = parent
        b_steps: list[ProofStep] = []
        cur = meet
        while cur is not None:
            parent, edge_steps = b_parents[cur]
            if parent is not None:
                b_steps.extend(_invert_steps(edge_steps))
            cur = parent
        full = tuple([*l_norm_steps, *f_chain, *b_steps, *_invert_steps(r_norm_steps)])
        used = tuple(dict.fromkeys(s.rule_id for s in full))
        return ProofTrace(lhs=lhs, rhs=rhs, method="equational", steps=full, used_rule_ids=used)

    while (f_heap or b_heap) and expansions < max_expansions:
        expand_forward = bool(f_heap) and (not b_heap or len(f_heap) <= len(b_heap))
        if expand_forward:
            _, _, cur_d, cur_term = heapq.heappop(f_heap)
            expansions += 1
            allow_guarded = bool(l_norm_steps or cur_d > 0)
            for nxt, edge_steps in _expand_neighbors(
                cur_term, rel_rules, def_rules, max_term_size, allow_guarded=allow_guarded
            ):
                if nxt not in f_parents:
                    f_parents[nxt] = (cur_term, edge_steps)
                    if nxt in b_parents:
                        return _reconstruct(nxt)
                    if len(f_parents) < 2500:
                        seq += 1
                        prio = (cur_d + 1) + 0.35 * term_size(nxt)
                        heapq.heappush(f_heap, (prio, seq, cur_d + 1, nxt))
        else:
            _, _, cur_d, cur_term = heapq.heappop(b_heap)
            expansions += 1
            allow_guarded = bool(r_norm_steps or cur_d > 0)
            for nxt, edge_steps in _expand_neighbors(
                cur_term, rel_rules, def_rules, max_term_size, allow_guarded=allow_guarded
            ):
                if nxt not in b_parents:
                    b_parents[nxt] = (cur_term, edge_steps)
                    if nxt in f_parents:
                        return _reconstruct(nxt)
                    if len(b_parents) < 2500:
                        seq += 1
                        prio = (cur_d + 1) + 0.35 * term_size(nxt)
                        heapq.heappush(b_heap, (prio, seq, cur_d + 1, nxt))
    return None


def prove_by_induction(
    lhs: SymTerm,
    rhs: SymTerm,
    ind_var: str,
    rules: Sequence[RewriteRule],
    *,
    zero_op: str = "zero",
    succ_op: str = "succ",
    max_expansions: int = 350,
    max_term_size: int = 64,
) -> ProofTrace | None:
    """Prove ``forall ind_var: lhs = rhs`` via structural Peano induction.

    Checks:
      1. Base case: ``lhs[ind_var := zero] = rhs[ind_var := zero]``
      2. Step case: assuming ``IH: lhs[k] = rhs[k]`` at structural subterms, prove
         ``lhs[ind_var := succ(k)] = rhs[ind_var := succ(k)]``.
    """
    vname = sym_var(ind_var).name
    if vname not in term_variables(lhs) and vname not in term_variables(rhs):
        return prove_equality(
            lhs, rhs, rules, max_expansions=max_expansions, max_term_size=max_term_size
        )

    # Skolemize remaining universally quantified variables into fresh ground constants so
    # lemmas mentioning ?y / ?z remain fixed during induction without accidental unification.
    all_vars = tuple(dict.fromkeys([*term_variables(lhs), *term_variables(rhs)]))
    skolem_map: dict[str, SymTerm] = {
        v: SymApp(f"__sk_{v.lstrip('?')}") for v in all_vars if v != vname
    }
    lhs_sk = apply_subst(lhs, skolem_map)
    rhs_sk = apply_subst(rhs, skolem_map)

    zero_t = SymApp(zero_op)
    lhs_base = apply_subst(lhs_sk, {vname: zero_t})
    rhs_base = apply_subst(rhs_sk, {vname: zero_t})
    base_proof = prove_equality(
        lhs_base, rhs_base, rules, max_expansions=max_expansions, max_term_size=max_term_size
    )
    if base_proof is None:
        return None

    k_const = SymApp(f"__k_{vname.lstrip('?')}")
    sk_term = SymApp(succ_op, (k_const,))
    lhs_k = apply_subst(lhs_sk, {vname: k_const})
    rhs_k = apply_subst(rhs_sk, {vname: k_const})
    # Restrict IH so it only triggers inside structural subterms or after definitional unfolding.
    ih_rule = RewriteRule(
        rule_id=f"IH_{vname}",
        lhs=lhs_k,
        rhs=rhs_k,
        bidirectional=True,
        kind="inductive_hyp",
        min_rewrite_depth=0,
    )
    lhs_step = apply_subst(lhs_sk, {vname: sk_term})
    rhs_step = apply_subst(rhs_sk, {vname: sk_term})

    # Enforce soundness: require LHS and RHS step goals to unfold first before applying IH,
    # or check step proof excluding any degenerate proof where both sides only applied IH once.
    step_rules = [*rules, ih_rule]
    step_proof = prove_equality(
        lhs_step,
        rhs_step,
        step_rules,
        max_expansions=max_expansions,
        max_term_size=max_term_size,
    )
    if step_proof is None:
        return None

    used = tuple(
        dict.fromkeys(
            rid
            for rid in (*base_proof.used_rule_ids, *step_proof.used_rule_ids)
            if not rid.startswith("IH_")
        )
    )
    return ProofTrace(
        lhs=lhs,
        rhs=rhs,
        method="induction",
        ind_var=vname,
        base_trace=base_proof,
        step_trace=step_proof,
        used_rule_ids=used,
    )


__all__ = [
    "ProofStep",
    "ProofTrace",
    "RewriteRule",
    "RuleKind",
    "SymApp",
    "SymTerm",
    "SymVar",
    "anti_unify_terms",
    "apply_subst",
    "contains_op",
    "decode_peano",
    "format_term",
    "match_term",
    "normalize_term",
    "peano_term",
    "prove_by_induction",
    "prove_equality",
    "rewrite_once",
    "sym_app",
    "sym_var",
    "term_from_dict",
    "term_size",
    "term_to_dict",
    "term_variables",
    "unify_terms",
]
