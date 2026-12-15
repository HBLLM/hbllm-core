"""Dynamic Compositional Planning Engine unified with Wake-Sleep Library Learning.

Models planning capabilities as Level-1 homoiconic ``SkillNode`` micro-plans with
symbolic preconditions, postconditions, and executable ISA v2 ``InstructionStream``s
that dynamically compose into Level-2+ / Level-3+ macro-plan ``SkillNode``s via
``Opcode.CALL`` and ``LibraryLearner``, ranked by empirical context-scoped Beta
posteriors.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, TypeVar

from hbllm.hcir.bytecode import Instruction, InstructionStream, Opcode
from hbllm.hcir.graph import NodeLifecycle, SkillNode
from hbllm.hcir.nodes import compute_executable_skill_closure, skill_revision
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

T = TypeVar("T")

_CONTEXT_KEY_ORDER: tuple[str, ...] = (
    "has_ego",
    "has_perceptual_graph",
    "has_explicit_goals",
    "has_var_alignment",
    "has_actuator_bounds",
    "has_non_ego_active",
)
_MAX_COMPOSITE_SKILLS = 32
_EXECUTABLE_COMPOSER_LIFECYCLES: frozenset[NodeLifecycle] = frozenset(
    {NodeLifecycle.ACTIVE, NodeLifecycle.VALIDATED}
)


def _composer_skill_revision_key(skill: SkillNode) -> tuple[float, int, int, float]:
    return (
        float(skill.provenance.timestamp),
        skill_revision(skill),
        int(skill.invocation_count),
        float(skill.alpha_success),
    )


@dataclass(frozen=True)
class MicroPlanSpec:
    """Declarative descriptor for an irreducible Level-1 planning micro-skill."""

    name: str
    tier: int
    base_priority: float
    precondition_predicates: tuple[str, ...]
    postcondition_effect: str
    description: str
    unmet_prereq_for: tuple[str, ...] = ()
    achieves_effects: tuple[str, ...] = ()


@dataclass(frozen=True)
class PlanCompositionStats:
    """Summary metrics emitted when consolidating compositional plan hierarchies."""

    l1_micro_plans: int
    l2_composite_plans: int
    promoted_this_pass: int
    active_chain: tuple[str, ...] = ()


DEFAULT_MICRO_PLAN_SPECS: tuple[MicroPlanSpec, ...] = (
    MicroPlanSpec(
        name="belief_mcts_goal",
        tier=2,
        base_priority=100.0,
        precondition_predicates=("has_explicit_goals",),
        postcondition_effect="goal_progress",
        description="Search belief tree under explicit symbolic goal specifications.",
    ),
    MicroPlanSpec(
        name="symbolic_rule_search",
        tier=2,
        base_priority=90.0,
        precondition_predicates=("has_rules",),
        postcondition_effect="goal_progress",
        description="Forward symbolic search over induced transition rules.",
    ),
    MicroPlanSpec(
        name="subgoal_backchain",
        tier=2,
        base_priority=85.0,
        precondition_predicates=("has_rules",),
        postcondition_effect="precondition_unlocked",
        description="Backward-chain unmet symbolic rule preconditions into active subgoals.",
        achieves_effects=("precondition_unlocked", "unlocked_region"),
    ),
    MicroPlanSpec(
        name="continuous_control",
        tier=2,
        base_priority=80.0,
        precondition_predicates=("always",),
        postcondition_effect="goal_progress",
        description="Synthesize SE(2) or continuous manifold control actions.",
    ),
    MicroPlanSpec(
        name="perceptual_topology",
        tier=2,
        base_priority=75.0,
        precondition_predicates=("has_perceptual_graph",),
        postcondition_effect="topology_navigated",
        description="Navigate topological cut-sets and interactable entity structures.",
        achieves_effects=(
            "topology_navigated",
            "resource_restored",
            "unlocked_region",
            "state_transformed",
        ),
    ),
    MicroPlanSpec(
        name="causal_precondition_act",
        tier=2,
        base_priority=70.0,
        precondition_predicates=("has_causal_precondition",),
        postcondition_effect="precondition_unlocked",
        description="Trigger non-locomotion actions whose causal preconditions are satisfied.",
        achieves_effects=("precondition_unlocked", "state_transformed"),
    ),
    MicroPlanSpec(
        name="non_ego_global_dynamics",
        tier=2,
        base_priority=65.0,
        precondition_predicates=("has_non_ego_active",),
        postcondition_effect="non_ego_progressed",
        description="Plan actions over factored non-ego entity dynamics.",
        achieves_effects=("non_ego_progressed",),
    ),
    MicroPlanSpec(
        name="counterfactual_var_align",
        tier=2,
        base_priority=60.0,
        precondition_predicates=("has_var_alignment",),
        postcondition_effect="var_aligned",
        description="Run bounded counterfactual search to align symbolic state slots.",
        achieves_effects=("var_aligned", "state_transformed"),
    ),
    MicroPlanSpec(
        name="goal_descent_search",
        tier=2,
        base_priority=55.0,
        precondition_predicates=("has_any_goal", "has_goal_distance"),
        postcondition_effect="goal_progress",
        description="Descend empirical goal distance over observed transition graphs.",
        achieves_effects=("goal_progress",),
    ),
    MicroPlanSpec(
        name="belief_mcts_explore",
        tier=3,
        base_priority=40.0,
        precondition_predicates=("always",),
        postcondition_effect="info_gained",
        description="Explore uncertain transitions via belief-tree simulation when no explicit goal exists.",
    ),
    MicroPlanSpec(
        name="frontier_discovery",
        tier=3,
        base_priority=30.0,
        precondition_predicates=("always",),
        postcondition_effect="info_gained",
        description="Select high-information unprobed candidate actions on the epistemic frontier.",
    ),
    MicroPlanSpec(
        name="safe_fallback_step",
        tier=3,
        base_priority=10.0,
        precondition_predicates=("always",),
        postcondition_effect="safe_step",
        description="Select minimum-risk non-looping action avoiding known hazards and dead ends.",
    ),
)


def extract_planning_predicates(
    *,
    has_perceptual_graph: bool,
    has_ego: bool,
    has_explicit_goals: bool,
    has_induced_goal: bool,
    has_goal_distance: bool,
    has_state_vars: bool,
    has_target_vars: bool,
    has_rules: bool,
    has_consolidated_skills: bool,
    has_actuator_bounds: bool,
    has_causal_precondition: bool,
    has_non_ego_active: bool,
    has_low_resource: bool = False,
    has_state_transform_dependency: bool = False,
    has_separated_target: bool = False,
    has_stalled_precondition: bool = False,
) -> dict[str, bool]:
    """Compute O(1) symbolic context predicates governing micro-plan applicability."""
    return {
        "always": True,
        "has_perceptual_graph": has_perceptual_graph,
        "has_ego": has_ego,
        "has_explicit_goals": has_explicit_goals,
        "has_any_goal": has_explicit_goals or has_induced_goal,
        "has_goal_distance": has_goal_distance,
        "has_var_alignment": has_state_vars and has_target_vars,
        "has_rules": has_rules,
        "has_consolidated_skills": has_consolidated_skills,
        "has_actuator_bounds": has_actuator_bounds,
        "has_causal_precondition": has_causal_precondition,
        "has_non_ego_active": has_non_ego_active,
        "has_low_resource": has_low_resource,
        "has_state_transform_dependency": has_state_transform_dependency,
        "has_separated_target": has_separated_target,
        "has_stalled_precondition": has_stalled_precondition,
    }


def structural_context_key(predicates: Mapping[str, bool]) -> str:
    """Return a stable canonical context signature from active structural predicates."""
    active = [k for k in _CONTEXT_KEY_ORDER if predicates.get(k, False)]
    return "|".join(active) if active else "minimal"


def build_level1_micro_plan_skill(spec: MicroPlanSpec, *, tenant_id: str = "default") -> SkillNode:
    """Construct a Level-1 homoiconic `SkillNode` wrapping a single planning micro-strategy."""
    pre_pattern = {pred: True for pred in spec.precondition_predicates}
    stream = InstructionStream(
        author="compositional_plan_seed",
        description=f"Level-1 planning micro-skill for {spec.name}",
        instructions=[
            Instruction(
                opcode=Opcode.UNIFY,
                cost_estimate=5,
                params={"pattern": dict(pre_pattern), "bind": "$r0"},
            ),
            Instruction(
                opcode=Opcode.CALL,
                cost_estimate=10,
                params={
                    "goal_pattern": {"intent": "micro_plan", "primitive": spec.name},
                    "bind": "$r1",
                },
            ),
            Instruction(opcode=Opcode.RETURN, params={"yield": ["$r1"]}),
        ],
    )
    return SkillNode(
        id=f"skill_plan_l1_{spec.name}",
        skill_name=f"plan_{spec.name}",
        description=spec.description,
        parameters=[
            {"name": "context", "role": "state_predicates", "required": True, "default": None}
        ],
        precondition_pattern=pre_pattern,
        postcondition_pattern={
            "intent": "micro_plan",
            "primitive": spec.name,
            "effect": spec.postcondition_effect,
        },
        bytecode_stream=stream.model_dump(),
        alpha_success=3.0,
        beta_failure=1.0,
        success_rate=0.75,
        invocation_count=0,
        lifecycle=NodeLifecycle.ACTIVE,
        provenance=Provenance(created_by="compositional_plan_seed"),
        scope=Scope(tenant_id=tenant_id),
        properties={
            "hierarchy_level": 1,
            "primitive": spec.name,
            "tier": spec.tier,
            "base_priority": spec.base_priority,
        },
        tags=["plan_l1_micro", spec.name],
    )


def build_composite_plan_skill(
    chain: Sequence[str],
    *,
    context_predicates: Mapping[str, bool],
    context_key: str,
    hierarchy_level: int = 2,
    child_skill_ids: Sequence[str] = (),
    alpha_init: float = 3.0,
    tenant_id: str = "default",
) -> SkillNode:
    """Construct a Level-2+ / Level-3+ composite `SkillNode` chaining micro-plans via CALL."""
    clean_chain = [str(step) for step in chain if step]
    chain_str = "->".join(clean_chain)
    digest = hashlib.sha256(f"{context_key}:{chain_str}".encode()).hexdigest()[:10]
    pre_pattern = {
        str(k): True for k, v in sorted(context_predicates.items()) if v and k != "always"
    }
    instructions: list[Instruction] = [
        Instruction(
            opcode=Opcode.UNIFY,
            cost_estimate=5,
            params={"pattern": dict(pre_pattern), "bind": "$r0"},
        )
    ]
    call_targets: list[dict[str, Any]] = (
        [{"intent": "composite_plan", "skill_id": str(sid)} for sid in child_skill_ids]
        if child_skill_ids
        else [{"intent": "micro_plan", "primitive": step} for step in clean_chain]
    )
    for goal_pat in call_targets:
        instructions.append(
            Instruction(
                opcode=Opcode.CALL,
                cost_estimate=10,
                params={"goal_pattern": goal_pat, "bind": "$r1"},
            )
        )
    instructions.append(Instruction(opcode=Opcode.RETURN, params={"yield": ["$r1"]}))
    stream = InstructionStream(
        author="compositional_plan_learner",
        description=f"Level-{hierarchy_level} composite plan ({chain_str})",
        instructions=instructions,
    )
    return SkillNode(
        id=f"skill_plan_l{hierarchy_level}_{digest}",
        skill_name=f"composite_plan_l{hierarchy_level}_{digest}",
        description=f"Composed plan chain: {chain_str} [ctx={context_key}]",
        parameters=[
            {"name": "context", "role": "state_predicates", "required": True, "default": None}
        ],
        precondition_pattern=pre_pattern,
        postcondition_pattern={
            "intent": "composite_plan",
            "produces": "goal_progress",
            "chain_len": len(clean_chain),
        },
        bytecode_stream=stream.model_dump(),
        alpha_success=alpha_init,
        beta_failure=1.0,
        success_rate=alpha_init / (alpha_init + 1.0),
        invocation_count=1,
        lifecycle=NodeLifecycle.ACTIVE,
        provenance=Provenance(created_by="compositional_plan_learner"),
        scope=Scope(tenant_id=tenant_id),
        properties={
            "hierarchy_level": hierarchy_level,
            "plan_chain": clean_chain,
            "context_key": context_key,
            "child_skill_ids": list(child_skill_ids),
        },
        tags=["plan_composite_skill", "auto_composed"],
    )


def _predicates_match(pattern: Mapping[str, Any] | None, predicates: Mapping[str, bool]) -> bool:
    if not pattern:
        return True
    return all(bool(predicates.get(str(k), False)) == bool(v) for k, v in pattern.items())


def _find_child_folding(
    chain: tuple[str, ...], composite_skills: Mapping[str, SkillNode]
) -> tuple[int, tuple[str, ...]]:
    """Detect whether `chain` strictly contains an existing promoted composite sub-chain."""
    best_level = 1
    children: list[str] = []
    # Greedily check longest matching existing sub-chains first
    sorted_existing = sorted(
        composite_skills.values(),
        key=lambda sk: (
            int((sk.properties or {}).get("hierarchy_level", 2)),
            len((sk.properties or {}).get("plan_chain") or ()),
        ),
        reverse=True,
    )
    matched_intervals: list[tuple[int, int, SkillNode]] = []
    n = len(chain)
    for sk in sorted_existing:
        sub = tuple(str(x) for x in ((sk.properties or {}).get("plan_chain") or ()))
        m = len(sub)
        if m < 2 or m >= n:
            continue
        lvl = int((sk.properties or {}).get("hierarchy_level", 2))
        for start in range(0, n - m + 1):
            if chain[start : start + m] == sub and not any(
                not (start + m <= a or start >= b) for a, b, _ in matched_intervals
            ):
                matched_intervals.append((start, start + m, sk))
                best_level = max(best_level, lvl)
                break
    if not matched_intervals:
        return 2, ()
    matched_intervals.sort(key=lambda item: item[0])
    cursor = 0
    for start, end, sk in matched_intervals:
        while cursor < start:
            children.append(f"skill_plan_l1_{chain[cursor]}")
            cursor += 1
        children.append(sk.id)
        cursor = end
    while cursor < n:
        children.append(f"skill_plan_l1_{chain[cursor]}")
        cursor += 1
    return best_level + 1, tuple(children)


class CompositionalPlanEngine:
    """Goal-directed dynamic composer for Level-1 micro-plans and Level-2+ macro-plans."""

    def __init__(
        self,
        specs: Sequence[MicroPlanSpec] = DEFAULT_MICRO_PLAN_SPECS,
        *,
        tenant_id: str = "default",
    ) -> None:
        self._tenant_id = tenant_id
        self._specs: dict[str, MicroPlanSpec] = {s.name: s for s in specs}
        self.micro_skills: dict[str, SkillNode] = {
            s.name: build_level1_micro_plan_skill(s, tenant_id=tenant_id) for s in specs
        }
        self.composite_skills: dict[str, SkillNode] = {}
        self.subgoal_skills: dict[str, SkillNode] = {}
        self._context_beta: dict[tuple[str, str], list[float]] = {}
        self._episode_phases: list[str] = []
        self._episode_context_preds: dict[str, bool] = {}
        self._episode_context_key: str = "minimal"
        self._last_selected_primitive: str | None = None
        self._last_selected_composite_id: str | None = None
        self._last_context_key: str = "minimal"
        self._active_composite_id: str | None = None
        self._active_stage_idx: int = 0
        self._active_stage_stalls: int = 0
        self.no_progress_streak: int = 0
        self._completed_traces: list[tuple[str, dict[str, bool], tuple[str, ...]]] = []
        self._pending_streams: list[InstructionStream] = []

    def _beta_pair(self, ctx_key: str, item_key: str) -> list[float]:
        key = (ctx_key, item_key)
        pair = self._context_beta.get(key)
        if pair is None:
            pair = [2.0, 2.0]
            self._context_beta[key] = pair
        return pair

    def _context_beta_mean(self, ctx_key: str, item_key: str) -> float:
        pair = self._context_beta.get((ctx_key, item_key))
        if pair is None:
            return 0.5
        return pair[0] / max(1e-6, pair[0] + pair[1])

    def _priority_boost(self, ctx_key: str, prim_name: str) -> float:
        pair = self._context_beta.get((ctx_key, prim_name))
        if pair is None:
            return 0.0
        a, b = pair[0], pair[1]
        if (a + b - 4.0) < 3.0:
            return 0.0
        return max(-12.0, min(18.0, 30.0 * ((a / max(1e-6, a + b)) - 0.5)))

    def _is_valid_tier2_chain(self, chain: Sequence[Any]) -> bool:
        """Return True iff `chain` has >= 2 stages and every stage is a Tier-2 model-based skill."""
        if len(chain) < 2:
            return False
        return all((spec := self._specs.get(str(p))) is not None and spec.tier == 2 for p in chain)

    def remove_skill(self, skill_id: str) -> set[str]:
        """Remove a skill and transitively invalidate dependent composite/subgoal skills."""
        removed: set[str] = set()
        pending: list[str] = [skill_id]
        while pending:
            target = pending.pop()
            if target in removed:
                continue
            removed.add(target)
            self.composite_skills.pop(target, None)
            if self._active_composite_id == target:
                self._active_composite_id = None
                self._active_stage_idx = 0
                self._active_stage_stalls = 0
            if self._last_selected_composite_id == target:
                self._last_selected_composite_id = None
            for eff in list(self.subgoal_skills):
                sub_sk = self.subgoal_skills[eff]
                props = sub_sk.properties if isinstance(sub_sk.properties, Mapping) else {}
                deps = {
                    str(d)
                    for d in (
                        list(props.get("child_skill_ids") or ())
                        + list(props.get("composed_from") or ())
                    )
                }
                if sub_sk.id == target or (deps & removed):
                    self.subgoal_skills.pop(eff, None)
                    if sub_sk.id not in removed:
                        pending.append(sub_sk.id)
            for comp_id, comp_sk in list(self.composite_skills.items()):
                props = comp_sk.properties if isinstance(comp_sk.properties, Mapping) else {}
                deps = {
                    str(d)
                    for d in (
                        list(props.get("child_skill_ids") or ())
                        + list(props.get("composed_from") or ())
                    )
                }
                if deps & removed:
                    pending.append(comp_id)
        return removed

    def builtin_micro_skill_ids(self) -> frozenset[str]:
        """Return the IDs of all built-in Level-1 micro-plan skills."""
        return frozenset(sk.id for sk in self.micro_skills.values())

    def reconcile_with_executable_skills(
        self,
        executable_skills: Mapping[str, SkillNode],
        *,
        archived_ids: AbstractSet[str] = frozenset(),
    ) -> None:
        """Drop composer composite/subgoal skills whose dependency closure is broken."""
        pool: dict[str, SkillNode] = {
            sid: sk
            for sid, sk in executable_skills.items()
            if sk.lifecycle in _EXECUTABLE_COMPOSER_LIFECYCLES and sid not in archived_ids
        }
        for cid, comp_sk in self.composite_skills.items():
            if comp_sk.lifecycle in _EXECUTABLE_COMPOSER_LIFECYCLES and cid not in archived_ids:
                pool.setdefault(cid, comp_sk)
        for sub_sk in self.subgoal_skills.values():
            if (
                sub_sk.lifecycle in _EXECUTABLE_COMPOSER_LIFECYCLES
                and sub_sk.id not in archived_ids
            ):
                pool.setdefault(sub_sk.id, sub_sk)

        closed, _ = compute_executable_skill_closure(
            pool,
            builtin_ids=self.builtin_micro_skill_ids(),
            archived_ids=archived_ids,
        )
        for cid in list(self.composite_skills):
            if cid not in closed:
                self.composite_skills.pop(cid, None)
        if self._active_composite_id and self._active_composite_id not in self.composite_skills:
            self._active_composite_id = None
            self._active_stage_idx = 0
            self._active_stage_stalls = 0
        if (
            self._last_selected_composite_id
            and self._last_selected_composite_id not in self.composite_skills
        ):
            self._last_selected_composite_id = None
        for eff in list(self.subgoal_skills):
            if self.subgoal_skills[eff].id not in closed:
                self.subgoal_skills.pop(eff, None)

    def hydrate_composite_skill(self, skill: SkillNode, *, force: bool = False) -> bool:
        """Merge a persisted composite planning `SkillNode` from workspace storage."""
        if skill.lifecycle not in _EXECUTABLE_COMPOSER_LIFECYCLES:
            return False
        if "plan_composite_skill" not in (skill.tags or ()):
            return False
        chain = (skill.properties or {}).get("plan_chain")
        if not isinstance(chain, list) or not self._is_valid_tier2_chain(chain):
            return False
        existing = self.composite_skills.get(skill.id)
        if not force and existing is not None:
            if _composer_skill_revision_key(existing) >= _composer_skill_revision_key(skill):
                return False
        self.composite_skills[skill.id] = skill
        return True

    def hydrate_subgoal_skill(self, skill: SkillNode, *, force: bool = False) -> bool:
        """Merge a persisted mid-episode subgoal milestone `SkillNode` from workspace storage."""
        if skill.lifecycle not in _EXECUTABLE_COMPOSER_LIFECYCLES:
            return False
        if "plan_subgoal_skill" not in (skill.tags or ()):
            return False
        props = skill.properties or {}
        eff = str(props.get("milestone_effect") or "")
        chain = props.get("plan_chain")
        if not eff or not isinstance(chain, list) or not chain:
            return False
        if not all((spec := self._specs.get(str(p))) is not None and spec.tier == 2 for p in chain):
            return False
        existing = self.subgoal_skills.get(eff)
        if not force and existing is not None:
            if _composer_skill_revision_key(existing) >= _composer_skill_revision_key(skill):
                return False
        self.subgoal_skills[eff] = skill
        return True

    def record_subgoal_milestone(
        self,
        *,
        effect: str,
        workspace: Any | None = None,
        tenant_id: str = "default",
    ) -> SkillNode | None:
        """Promote recent Tier-2 phases into an immediately reusable subgoal `SkillNode`."""
        eff_clean = str(effect).strip()
        if not eff_clean:
            return None
        recent = [
            p
            for p in self._episode_phases[-3:]
            if (spec := self._specs.get(p)) is not None and spec.tier == 2
        ]
        if not recent:
            return None
        ctx_preds = dict(self._episode_context_preds)
        ctx_key = self._episode_context_key or structural_context_key(ctx_preds)
        chain_str = "->".join(recent)
        digest = hashlib.sha256(f"{eff_clean}:{ctx_key}".encode()).hexdigest()[:10]
        pre_pattern = {str(k): True for k, v in sorted(ctx_preds.items()) if v and k != "always"}
        instructions = [
            Instruction(
                opcode=Opcode.UNIFY,
                cost_estimate=5,
                params={"pattern": dict(pre_pattern), "bind": "$r0"},
            )
        ] + [
            Instruction(
                opcode=Opcode.CALL,
                cost_estimate=10,
                params={"goal_pattern": {"intent": "micro_plan", "primitive": step}, "bind": "$r1"},
            )
            for step in recent
        ]
        instructions.append(Instruction(opcode=Opcode.RETURN, params={"yield": ["$r1"]}))
        stream = InstructionStream(
            author="compositional_plan_subgoal",
            description=f"Subgoal milestone {eff_clean} ({chain_str})",
            instructions=instructions,
        )
        eff_tenant = getattr(workspace, "tenant_id", None) or tenant_id or self._tenant_id
        existing = self.subgoal_skills.get(eff_clean)
        if existing is not None:
            a_new = existing.alpha_success + 1.0
            node = existing.model_copy(
                update={
                    "precondition_pattern": pre_pattern,
                    "bytecode_stream": stream.model_dump(),
                    "alpha_success": a_new,
                    "invocation_count": existing.invocation_count + 1,
                    "success_rate": a_new / max(1e-9, a_new + existing.beta_failure),
                    "properties": {
                        "hierarchy_level": 2,
                        "plan_chain": recent,
                        "context_key": ctx_key,
                        "milestone_effect": eff_clean,
                    },
                }
            )
        else:
            node = SkillNode(
                id=f"skill_plan_subgoal_{eff_clean}_{digest}",
                skill_name=f"subgoal_{eff_clean}",
                description=f"Mid-episode subgoal plan for {eff_clean}: {chain_str}",
                parameters=[
                    {
                        "name": "context",
                        "role": "state_predicates",
                        "required": True,
                        "default": None,
                    }
                ],
                precondition_pattern=pre_pattern,
                postcondition_pattern={
                    "intent": "subgoal_plan",
                    "effect": eff_clean,
                    "chain_len": len(recent),
                },
                bytecode_stream=stream.model_dump(),
                alpha_success=3.0,
                beta_failure=1.0,
                success_rate=0.75,
                invocation_count=1,
                lifecycle=NodeLifecycle.ACTIVE,
                provenance=Provenance(created_by="compositional_plan_subgoal"),
                scope=Scope(tenant_id=eff_tenant),
                properties={
                    "hierarchy_level": 2,
                    "plan_chain": recent,
                    "context_key": ctx_key,
                    "milestone_effect": eff_clean,
                },
                tags=["plan_subgoal_skill", eff_clean],
            )
        self.subgoal_skills[eff_clean] = node
        self._pending_streams.append(stream)
        if len(self._pending_streams) > 16:
            self._pending_streams = self._pending_streams[-16:]
        self._persist_composite_skills([node], workspace, eff_tenant)
        return node

    def check_and_record_milestones(
        self,
        *,
        unlocked_features: bool,
        rep_targets_before: bool,
        depleting_keys: Sequence[str] | set[str],
        prev_facts: Mapping[str, Any],
        curr_facts: Mapping[str, Any],
        prev_mode_tx: bool,
        curr_mode_tx: bool,
        workspace: Any | None = None,
    ) -> None:
        """Promote verified intermediate breakthroughs immediately into subgoal `SkillNode`s."""
        if unlocked_features:
            self.record_subgoal_milestone(effect="unlocked_region", workspace=workspace)
        if rep_targets_before and any(
            isinstance(prev_facts.get(k), (int, float))
            and isinstance(curr_facts.get(k), (int, float))
            and float(curr_facts[k]) > float(prev_facts[k])
            for k in depleting_keys
        ):
            self.record_subgoal_milestone(effect="resource_restored", workspace=workspace)
        if (not prev_mode_tx) and curr_mode_tx:
            self.record_subgoal_milestone(effect="state_transformed", workspace=workspace)

    def backward_chain_plan(
        self,
        predicates: Mapping[str, bool],
        *,
        target_effect: str = "goal_progress",
        max_depth: int = 3,
    ) -> tuple[str, ...]:
        """Compose a zero-shot prerequisite chain via HTN backward-chaining when dependencies hold."""
        req_effects: list[str] = []
        if predicates.get("has_low_resource", False):
            req_effects.append("resource_restored")
        if predicates.get("has_state_transform_dependency", False):
            req_effects.append("state_transformed")
        if predicates.get("has_separated_target", False):
            req_effects.append("unlocked_region")
        if predicates.get("has_stalled_precondition", False):
            if "state_transformed" not in req_effects:
                req_effects.append("state_transformed")
            if "unlocked_region" not in req_effects:
                req_effects.append("unlocked_region")
        if not req_effects:
            return ()

        ctx_key = structural_context_key(predicates)
        chain: list[str] = []

        def _append_step(name: str) -> None:
            if name and (not chain or chain[-1] != name):
                chain.append(name)

        def _eligible_tier2(effect_filter: str) -> list[MicroPlanSpec]:
            cands = [
                spec
                for spec in self._specs.values()
                if spec.tier == 2
                and effect_filter in spec.achieves_effects
                and all(predicates.get(p, False) for p in spec.precondition_predicates)
            ]
            cands.sort(
                key=lambda s: (
                    s.base_priority + self._priority_boost(ctx_key, s.name),
                    s.base_priority,
                ),
                reverse=True,
            )
            return cands

        for req_eff in req_effects:
            sub_sk = self.subgoal_skills.get(req_eff)
            used_sub = False
            if sub_sk is not None and _predicates_match(sub_sk.precondition_pattern, predicates):
                sub_chain = [str(x) for x in ((sub_sk.properties or {}).get("plan_chain") or ())]
                if sub_chain and all(
                    (sp := self._specs.get(p)) is not None
                    and sp.tier == 2
                    and all(predicates.get(pr, False) for pr in sp.precondition_predicates)
                    for p in sub_chain
                ):
                    for p in sub_chain:
                        _append_step(p)
                    used_sub = True
            if not used_sub:
                cands = _eligible_tier2(req_eff)
                if cands:
                    _append_step(cands[0].name)

        if not chain:
            return ()

        closers = _eligible_tier2(target_effect) or _eligible_tier2("var_aligned")
        if closers:
            _append_step(closers[0].name)
        return tuple(chain[: max_depth + 1])

    def _record_selection(
        self,
        *,
        prim_name: str,
        composite_id: str | None,
        ctx_key: str,
        predicates: Mapping[str, bool],
    ) -> None:
        self._last_selected_primitive = prim_name
        self._last_selected_composite_id = composite_id
        self._last_context_key = ctx_key
        self._episode_context_key = ctx_key
        for k, v in predicates.items():
            if v:
                self._episode_context_preds[str(k)] = True
        spec = self._specs.get(prim_name)
        if spec is not None and spec.tier == 2:
            if not self._episode_phases or self._episode_phases[-1] != prim_name:
                self._episode_phases.append(prim_name)

    def select_and_execute(
        self,
        predicates: Mapping[str, bool],
        handlers: Mapping[str, Callable[[], T | None]],
    ) -> tuple[T | None, str | None, str | None]:
        """Compose & execute matching composite skills first, then Tier 2 -> Tier 3 micro-plans."""
        ctx_key = structural_context_key(predicates)
        tried_prims: set[str] = set()

        # Phase A (Tier 1): Resume active composite plan or select highest-utility matching composite
        candidate_composites: list[SkillNode] = []
        if self._active_composite_id is not None:
            active_sk = self.composite_skills.get(self._active_composite_id)
            if (
                active_sk is not None
                and active_sk.alpha_success >= 3.0
                and active_sk.reliability_mean >= 0.60
                and self._is_valid_tier2_chain((active_sk.properties or {}).get("plan_chain") or ())
                and _predicates_match(active_sk.precondition_pattern, predicates)
            ):
                candidate_composites.append(active_sk)
            else:
                self._active_composite_id = None
                self._active_stage_idx = 0
                self._active_stage_stalls = 0

        if not candidate_composites and self.composite_skills:
            matching = [
                sk
                for sk in self.composite_skills.values()
                if sk.alpha_success >= 3.0
                and sk.reliability_mean >= 0.60
                and self._is_valid_tier2_chain((sk.properties or {}).get("plan_chain") or ())
                and _predicates_match(sk.precondition_pattern, predicates)
            ]
            matching.sort(
                key=lambda sk: (
                    self._context_beta_mean(ctx_key, sk.id),
                    sk.reliability_mean,
                    len((sk.properties or {}).get("plan_chain") or ()),
                ),
                reverse=True,
            )
            candidate_composites = matching

        for comp_sk in candidate_composites:
            chain = [str(s) for s in ((comp_sk.properties or {}).get("plan_chain") or ())]
            start_idx = self._active_stage_idx if comp_sk.id == self._active_composite_id else 0
            for idx in range(start_idx, len(chain)):
                prim_name = chain[idx]
                if prim_name in tried_prims:
                    continue
                spec = self._specs.get(prim_name)
                fn = handlers.get(prim_name)
                if spec is None or fn is None:
                    continue
                if not all(predicates.get(p, False) for p in spec.precondition_predicates):
                    continue
                tried_prims.add(prim_name)
                result = fn()
                if result is not None:
                    if comp_sk.id != self._active_composite_id or idx != self._active_stage_idx:
                        self._active_stage_stalls = 0
                    self._active_composite_id = comp_sk.id
                    self._active_stage_idx = idx
                    self._record_selection(
                        prim_name=prim_name,
                        composite_id=comp_sk.id,
                        ctx_key=ctx_key,
                        predicates=predicates,
                    )
                    return result, prim_name, comp_sk.id
            if comp_sk.id == self._active_composite_id:
                self._active_composite_id = None
                self._active_stage_idx = 0
                self._active_stage_stalls = 0

        # Zero-shot HTN backward-chaining over active unmet dependencies & subgoal skills
        if self._active_composite_id is None:
            for prim_name in self.backward_chain_plan(predicates):
                if prim_name in tried_prims:
                    continue
                spec = self._specs.get(prim_name)
                fn = handlers.get(prim_name)
                if spec is None or fn is None:
                    continue
                if not all(predicates.get(p, False) for p in spec.precondition_predicates):
                    continue
                tried_prims.add(prim_name)
                result = fn()
                if result is not None:
                    self._record_selection(
                        prim_name=prim_name,
                        composite_id=None,
                        ctx_key=ctx_key,
                        predicates=predicates,
                    )
                    return result, prim_name, None

        # Phase B (Tier 2 -> Tier 3): Dynamic context-scored micro-plan execution
        for tier in (2, 3):
            eligible = [
                spec
                for spec in self._specs.values()
                if spec.tier == tier
                and spec.name in handlers
                and all(predicates.get(p, False) for p in spec.precondition_predicates)
            ]
            eligible.sort(
                key=lambda s: (
                    s.base_priority + self._priority_boost(ctx_key, s.name),
                    s.base_priority,
                ),
                reverse=True,
            )
            for spec in eligible:
                if spec.name in tried_prims:
                    continue
                tried_prims.add(spec.name)
                result = handlers[spec.name]()
                if result is not None:
                    self._record_selection(
                        prim_name=spec.name,
                        composite_id=None,
                        ctx_key=ctx_key,
                        predicates=predicates,
                    )
                    return result, spec.name, None

        return None, None, None

    def record_outcome(
        self,
        *,
        progressed: bool,
        is_success: bool,
        is_failure: bool,
        was_noop: bool,
    ) -> None:
        """Update empirical context-scoped Beta posteriors and capture winning chains."""
        self.no_progress_streak = 0 if (progressed or is_success) else self.no_progress_streak + 1
        prim = self._last_selected_primitive
        if prim is None:
            return
        ctx_key = self._last_context_key
        pair = self._beta_pair(ctx_key, prim)
        if is_success:
            pair[0] += 1.5
        elif progressed:
            pair[0] += 0.5
        elif is_failure:
            pair[1] += 1.5
        elif was_noop:
            pair[1] += 0.35

        comp_id = self._last_selected_composite_id
        if comp_id is not None and comp_id in self.composite_skills:
            comp_pair = self._beta_pair(ctx_key, comp_id)
            if is_success:
                comp_pair[0] += 1.5
            elif progressed:
                comp_pair[0] += 0.5
            elif is_failure:
                comp_pair[1] += 1.5
            elif was_noop:
                comp_pair[1] += 0.35

        if is_success or is_failure:
            micro = self.micro_skills.get(prim)
            if micro is not None:
                a_new = micro.alpha_success + (1.0 if is_success else 0.0)
                b_new = micro.beta_failure + (1.0 if is_failure else 0.0)
                self.micro_skills[prim] = micro.model_copy(
                    update={
                        "alpha_success": a_new,
                        "beta_failure": b_new,
                        "invocation_count": micro.invocation_count + 1,
                        "success_rate": a_new / max(1e-9, a_new + b_new),
                    }
                )
            if comp_id is not None and comp_id in self.composite_skills:
                csk = self.composite_skills[comp_id]
                ca_new = csk.alpha_success + (1.0 if is_success else 0.0)
                cb_new = csk.beta_failure + (1.0 if is_failure else 0.0)
                self.composite_skills[comp_id] = csk.model_copy(
                    update={
                        "alpha_success": ca_new,
                        "beta_failure": cb_new,
                        "invocation_count": csk.invocation_count + 1,
                        "success_rate": ca_new / max(1e-9, ca_new + cb_new),
                    }
                )
            if is_failure and self._active_composite_id is not None:
                self._active_composite_id = None
                self._active_stage_idx = 0
                self._active_stage_stalls = 0

        if self._active_composite_id is not None and not is_failure:
            active_sk = self.composite_skills.get(self._active_composite_id)
            active_chain = (
                (active_sk.properties or {}).get("plan_chain") or ()
                if active_sk is not None
                else ()
            )
            if progressed or is_success:
                self._active_stage_stalls = 0
            elif was_noop or not progressed:
                self._active_stage_stalls += 1
                if self._active_stage_stalls >= 2:
                    self._active_stage_idx += 1
                    self._active_stage_stalls = 0
                    if self._active_stage_idx >= len(active_chain):
                        self._active_composite_id = None
                        self._active_stage_idx = 0

        if is_success and len(self._episode_phases) >= 2:
            chain = tuple(self._episode_phases[:6])
            self._completed_traces.append(
                (self._episode_context_key, dict(self._episode_context_preds), chain)
            )
            if len(self._completed_traces) > 32:
                self._completed_traces = self._completed_traces[-32:]
            stream = InstructionStream(
                author="compositional_plan_wake",
                description=f"Winning multi-phase plan chain: {'->'.join(chain)}",
                instructions=[
                    Instruction(
                        opcode=Opcode.CALL,
                        cost_estimate=10,
                        params={
                            "goal_pattern": {"intent": "micro_plan", "primitive": phase},
                            "bind": "$r0",
                        },
                    )
                    for phase in chain
                ]
                + [Instruction(opcode=Opcode.RETURN, params={"yield": ["$r0"]})],
            )
            self._pending_streams.append(stream)
            if len(self._pending_streams) > 16:
                self._pending_streams = self._pending_streams[-16:]

    def _persist_composite_skills(
        self, skills: Sequence[SkillNode], workspace: Any | None, tenant_id: str
    ) -> None:
        if workspace is None or not skills:
            return
        from hbllm.hcir.workspace import HCIRWorkspaceState
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        target_ws: Any | None
        grant: Any | None = None
        eff_tenant = getattr(workspace, "tenant_id", None) or tenant_id or "default"
        if isinstance(workspace, TieredWorkspace):
            target_ws = workspace.brain
            grant = workspace.system_grant
        elif isinstance(workspace, HCIRWorkspaceState):
            target_ws = workspace
        else:
            target_ws = getattr(workspace, "brain", None)
        if not isinstance(target_ws, HCIRWorkspaceState):
            return
        ops: list[TransactionOperation] = []
        for sk in skills:
            data = sk.model_dump()
            scope_d = data.get("scope")
            if not isinstance(scope_d, dict):
                scope_d = {}
                data["scope"] = scope_d
            scope_d["tenant_id"] = eff_tenant
            ops.append(
                TransactionOperation(op=TransactionOp.UPSERT_NODE, node_id=sk.id, node_data=data)
            )
        target_ws.commit_operations(
            ops,
            author="compositional_plan_learner",
            grant=grant,
            tenant_id=eff_tenant,
        )

    def consolidate_composite_plans(
        self,
        *,
        library_learner: Any | None = None,
        workspace: Any | None = None,
        tenant_id: str = "default",
    ) -> PlanCompositionStats:
        """Promote winning multi-phase traces into Level-2+ / Level-3+ composite `SkillNode`s."""
        eff_tenant = getattr(workspace, "tenant_id", None) or tenant_id or self._tenant_id
        if library_learner is not None and self._pending_streams:
            for stream in self._pending_streams:
                library_learner.record_stream(stream, success=True, tenant_id=eff_tenant)
            self._pending_streams.clear()

        promoted = 0
        touched: list[SkillNode] = []
        for ctx_key, ctx_preds, chain in self._completed_traces:
            if not self._is_valid_tier2_chain(chain):
                continue
            level, child_ids = _find_child_folding(chain, self.composite_skills)
            candidate = build_composite_plan_skill(
                chain,
                context_predicates=ctx_preds,
                context_key=ctx_key,
                hierarchy_level=level,
                child_skill_ids=child_ids,
                tenant_id=eff_tenant,
            )
            existing = self.composite_skills.get(candidate.id)
            if existing is not None:
                a_new = existing.alpha_success + 1.0
                updated = existing.model_copy(
                    update={
                        "alpha_success": a_new,
                        "invocation_count": existing.invocation_count + 1,
                        "success_rate": a_new / max(1e-9, a_new + existing.beta_failure),
                    }
                )
                self.composite_skills[candidate.id] = updated
                touched.append(updated)
            else:
                if len(self.composite_skills) >= _MAX_COMPOSITE_SKILLS:
                    weakest = min(
                        self.composite_skills.values(),
                        key=lambda s: (s.reliability_mean, s.invocation_count),
                    )
                    self.composite_skills.pop(weakest.id, None)
                self.composite_skills[candidate.id] = candidate
                touched.append(candidate)
                promoted += 1
        self._completed_traces.clear()
        self._persist_composite_skills(touched, workspace, eff_tenant)
        return PlanCompositionStats(
            l1_micro_plans=len(self.micro_skills),
            l2_composite_plans=len(self.composite_skills),
            promoted_this_pass=promoted,
            active_chain=tuple(self._episode_phases),
        )

    def reset_episode(self, *, retain_knowledge: bool = True, is_same_context: bool = True) -> None:
        """Reset transient per-episode chains; optionally clear learned composite plans."""
        self._episode_phases.clear()
        self._episode_context_preds.clear()
        self._episode_context_key = "minimal"
        self._last_selected_primitive = None
        self._last_selected_composite_id = None
        self._last_context_key = "minimal"
        self._active_composite_id = None
        self._active_stage_idx = 0
        self._active_stage_stalls = 0
        self.no_progress_streak = 0
        if not retain_knowledge:
            self.composite_skills.clear()
            self.subgoal_skills.clear()
            self._context_beta.clear()
            self._completed_traces.clear()
            self._pending_streams.clear()
            self.micro_skills = {
                s.name: build_level1_micro_plan_skill(s, tenant_id=self._tenant_id)
                for s in self._specs.values()
            }


def is_proven_inert_candidate(
    action_id: str | int,
    metadata: Mapping[str, Any] | None,
    attr_sig: bytes | None,
    lifted_class_stats: Mapping[tuple[str | int, bytes], list[float]],
    causal_affordance: Any,
    param_key: str,
) -> bool:
    """Return True when an action's attribute class or control group is empirically inert."""
    if attr_sig is not None:
        lstats = lifted_class_stats.get((action_id, attr_sig))
        if lstats is not None and lstats[0] >= 2.0 and lstats[1] == 0.0:
            return True
    if param_key and isinstance(metadata, Mapping):
        b_attrs = metadata.get("binding_attributes")
        if isinstance(b_attrs, Mapping):
            raw_attr = b_attrs.get(f"{action_id}:{param_key}") or b_attrs.get(param_key)
            if isinstance(raw_attr, Mapping) and raw_attr.get("control_group") is not None:
                _, _, suppress = causal_affordance.score_control_group(
                    action_id,
                    str(raw_attr["control_group"]),
                    float(raw_attr.get("affordance_prior", 0.0) or 0.0),
                )
                if suppress:
                    return True
    return False


def score_param_exploration_adjustments(
    *,
    action_id: str | int,
    pkey: str,
    global_attempts: int,
    lstats: Sequence[float] | None,
    delta_stats: Sequence[float] | None,
    episode_trajectory: Sequence[tuple[Any, ...]],
) -> tuple[float, float, bool]:
    """Compute `(recency_penalty, lifted_bonus, suppress_first_try)` without oscillation traps."""
    recency_penalty = 0.0
    improved_binding = bool(
        delta_stats is not None and len(delta_stats) >= 3 and delta_stats[2] > 0.0
    )
    if pkey and episode_trajectory:
        recent_same = sum(
            1 for item in episode_trajectory[-16:] if item[1] == action_id and item[2] == pkey
        )
        ep_tries = sum(1 for item in episode_trajectory if item[1] == action_id and item[2] == pkey)
        if not improved_binding:
            if ep_tries >= 1:
                recency_penalty += 0.55 * float(min(4, ep_tries))
            if recent_same >= 1:
                recency_penalty += 0.45 * float(recent_same)
        elif recent_same >= 2:
            recency_penalty = 0.55 * float(recent_same - 1)

    lifted_bonus = 0.0
    suppress_first_try = False
    if lstats is not None and lstats[0] >= 1.0:
        mut_rate = float(lstats[1]) / float(lstats[0])
        mean_gd = float(lstats[2]) / float(lstats[0])
        if lstats[0] >= 2.0 and lstats[1] == 0.0:
            suppress_first_try = True
            lifted_bonus = -2.50
        elif mut_rate > 0.0:
            if mean_gd > 1e-6:
                lifted_bonus = 0.40 * mut_rate + 0.50 * mean_gd
            elif global_attempts == 0 and lstats[0] < 4.0:
                lifted_bonus = 0.25 * mut_rate
    return recency_penalty, lifted_bonus, suppress_first_try
