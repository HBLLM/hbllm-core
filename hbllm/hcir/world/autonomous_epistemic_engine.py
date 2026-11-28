"""Autonomous Epistemic Engine — Clean Domain-Blind Core Orchestrator.

Boots from seeded symbolic skills, knowledge, memories, and available actions,
induces bottom-up transition rules & multi-step `SkillNode`s from experience,
and plans executable ISA v2 `InstructionStream`s toward any symbolic goal.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from hbllm.hcir.planning.universal import (
    ActionSchema,
    GoalSpec,
    PlannedExecution,
    SymbolicObservation,
    UniversalSymbolicPlanner,
    canonical_state_signature,
)
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.world.causal import HCIRSymbolicWorldTheory, TransitionOutcome
from hbllm.hcir.world.percept import (
    EmbodiedObservation,
    EpisodeBoundaryKind,
    EpistemicPhase,
    TerminalSignal,
    hash_payload_signature,
    resolve_boundary_flags,
)
from hbllm.hcir.world.surprise_engine import SurpriseEngine

logger = logging.getLogger(__name__)


def _normalize_facts_and_sig(
    obs: Any,
) -> tuple[dict[str, Any], bytes, tuple[Any, ...], dict[str, Any] | None]:
    """Convert either `SymbolicObservation` or `EmbodiedObservation` into symbolic facts."""
    if isinstance(obs, SymbolicObservation):
        return (
            dict(obs.facts),
            obs.resolved_signature(),
            tuple(obs.available_actions),
            obs.metadata,
        )

    raw_facts = dict(getattr(obs, "facts", {}) or {})
    lattice = getattr(obs, "lattice", None)
    sig = getattr(obs, "state_signature", None)
    if sig is None:
        sig = (
            hash_payload_signature(lattice)
            if lattice is not None
            else canonical_state_signature(raw_facts)
        )
    if not raw_facts and lattice is not None:
        raw_facts = {"payload_sig": sig.hex()}
    avail = tuple(getattr(obs, "available_actions", ()) or ())
    meta = dict(getattr(obs, "metadata", {}) or {})
    return raw_facts, sig, avail, meta


@dataclass
class _WorkingMemoryView:
    """Minimal transient working memory housing the UniversalSymbolicPlanner."""

    universal_planner: UniversalSymbolicPlanner = field(default_factory=UniversalSymbolicPlanner)

    @property
    def symbolic_rule_planner(self) -> UniversalSymbolicPlanner:
        return self.universal_planner


class AutonomousEpistemicEngine:
    """Domain-blind cognitive loop: Seed -> Observe -> Plan -> Execute -> Induce Skills."""

    def __init__(
        self,
        *,
        exploration_budget: int = 150,
        enable_logging: bool = True,
        instructions: Sequence[str] | str | None = None,
        services: Any | None = None,
        world_id: str = "default",
        seed: int | None = None,
        tiered_workspace: Any | None = None,
    ) -> None:
        self.exploration_budget = exploration_budget
        self.enable_logging = enable_logging
        self.instructions = instructions
        self.services = services
        self.world_id = world_id
        self.seed = seed
        self.tiered_workspace = tiered_workspace
        self.grounding_bridge: Any | None = None

        self.planner = UniversalSymbolicPlanner()
        self.working_memory = _WorkingMemoryView(universal_planner=self.planner)
        self.symbolic_theory = HCIRSymbolicWorldTheory(world_id=world_id)
        self.surprise_engine = SurpriseEngine()
        self.library_learner = LibraryLearner(tiered_workspace=tiered_workspace)
        self.episodic_cortex: Any | None = None
        self.hydrated_constraints: dict[str, dict[str, Any]] = {}

        self.step_counter: int = 0
        self.step_limit: int | None = None
        self.phase: EpistemicPhase = EpistemicPhase.EPISTEMIC_EXPLORATION
        self.current_context_id: str = "0"
        self.prev_facts: dict[str, Any] | None = None
        self.prev_sig: bytes | None = None
        self.last_action_id: Any | None = None
        self.last_action_params: dict[str, Any] | None = None
        self.last_execution: PlannedExecution | None = None
        self.last_action: Any | None = None
        self.last_surprise: Any | None = None

        if self.tiered_workspace is not None:
            self.hydrate_from_workspace(self.tiered_workspace)

    def set_environmental_step_limit(self, limit: int | None) -> None:
        self.step_limit = int(limit) if limit is not None else None

    @property
    def transaction_manager(self) -> Any | None:
        return self.services.transaction_manager if self.services is not None else None

    @property
    def current_level(self) -> int:
        try:
            return int(self.current_context_id)
        except (TypeError, ValueError):
            return 0

    @current_level.setter
    def current_level(self, val: int) -> None:
        self.current_context_id = str(val)

    def attach_tiered_workspace(self, tiered: Any) -> None:
        self.tiered_workspace = tiered
        self.hydrate_from_workspace(tiered)

    def attach_kernel_services(self, services: Any) -> None:
        self.services = services

    def attach_grounding_bridge(self, bridge: Any) -> None:
        self.grounding_bridge = bridge

    def hydrate_from_workspace(self, workspace: Any | None) -> int:
        if workspace is None:
            return 0
        from hbllm.hcir.graph import ConstraintNode, GoalNode
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        count = self.planner.hydrate_from_workspace(workspace)
        count += self.symbolic_theory.hydrate_from_workspace(workspace)
        graphs: Sequence[Any] = (
            [workspace.persistent.graph, workspace.brain.graph, workspace.working_state.graph]
            if isinstance(workspace, TieredWorkspace)
            else ([workspace.graph] if getattr(workspace, "graph", None) is not None else [])
        )
        for g in graphs:
            for node in g.nodes.values():
                if isinstance(node, ConstraintNode) and node.id not in self.hydrated_constraints:
                    self.hydrated_constraints[node.id] = dict(node.properties or {})
                    count += 1
                elif isinstance(node, GoalNode) and node.id not in self.planner.goals:
                    self.planner.goals[node.id] = GoalSpec(
                        goal_id=node.id,
                        target_facts=dict((node.properties or {}).get("target_facts") or {}),
                        description=node.description,
                    )
                    count += 1
        return count

    def to_transaction_operations(self) -> list[Any]:
        """Implement `Consolidatable` protocol over planner rules, skills, and causal theory."""
        ops: list[Any] = []
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation

        for r in self.planner.rules.values():
            rn = r.to_learned_rule_node()
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=rn.id, node_data=rn.model_dump()
                )
            )
        for s in self.planner.consolidated_skills.values():
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=s.id, node_data=s.model_dump()
                )
            )
        ops.extend(self.symbolic_theory.to_transaction_operations())
        return ops

    def persist_to_workspace(self) -> int:
        if self.tiered_workspace is None:
            return 0
        count = self.planner.sync_to_workspace(self.tiered_workspace)
        count += self.symbolic_theory.sync_to_workspace(self.tiered_workspace)
        return count

    def assimilate_feedback(
        self,
        observation: SymbolicObservation | EmbodiedObservation | Any,
        available_actions: Any = None,
        *,
        is_failure: bool = False,
        is_success: bool = False,
        action: Any = None,
        action_data: Any = None,
        **_: Any,
    ) -> None:
        """Record transition outcome from the last executed action and induce rules/skills."""
        if action is not None and self.last_action_id is None:
            self.last_action_id = action
        if isinstance(action_data, Mapping) and self.last_action_params is None:
            self.last_action_params = dict(action_data)
        if self.prev_facts is None or self.last_action_id is None:
            return
        if not isinstance(observation, (SymbolicObservation, EmbodiedObservation)):
            observation = EmbodiedObservation(lattice=observation)
        curr_facts, curr_sig, _, _ = _normalize_facts_and_sig(observation)
        goals = tuple(
            g if isinstance(g, GoalSpec) else GoalSpec(goal_id="goal", target_facts=dict(g))
            for g in (getattr(observation, "goals", ()) or ())
            if isinstance(g, (GoalSpec, Mapping))
        )
        expected_state = dict(self.prev_facts)
        if self.last_execution and self.last_execution.steps:
            expected_state.update(self.last_execution.steps[0].expected_effects)
        pred_conf = float(self.last_execution.confidence) if self.last_execution else 0.5
        self.last_surprise = self.surprise_engine.evaluate_surprise(
            prediction_id=f"step_{self.step_counter}",
            expected_state=expected_state,
            actual_state=curr_facts,
            confidence=pred_conf,
            prediction_source="universal_symbolic_planner",
            context_signature=self.current_context_id,
        )
        if (
            self.last_surprise.is_surprising
            and self.last_execution is not None
            and self.last_execution.steps
            and self.last_execution.steps[0].expected_effects
            and self.planner.active_plan_queue
        ):
            self.planner.active_plan_queue.clear()
            self.planner.replan_count += 1

        self.planner.record_transition(
            prev_facts=self.prev_facts,
            action_id=self.last_action_id,
            params=self.last_action_params,
            curr_facts=curr_facts,
            prev_sig=self.prev_sig,
            curr_sig=curr_sig,
            goals=goals,
            goal_distance=getattr(observation, "goal_distance", None),
            is_failure=is_failure
            or getattr(observation, "terminal", None) == TerminalSignal.FAILURE,
            is_success=is_success
            or getattr(observation, "terminal", None) == TerminalSignal.SUCCESS,
            workspace=self.tiered_workspace,
        )
        if is_success:
            if (
                self.last_execution is not None
                and self.last_execution.instruction_stream is not None
            ):
                self.library_learner.record_stream(
                    self.last_execution.instruction_stream,
                    success=True,
                    tenant_id=self.world_id,
                )
            for sk in list(self.planner.consolidated_skills.values())[-2:]:
                raw_stream = getattr(sk, "bytecode_stream", None)
                if raw_stream:
                    from hbllm.hcir.bytecode import InstructionStream

                    self.library_learner.record_stream(
                        InstructionStream.model_validate(raw_stream),
                        success=True,
                        tenant_id=self.world_id,
                    )
        outcome = (
            TransitionOutcome.TERMINAL_WIN
            if is_success
            else (
                TransitionOutcome.TERMINAL_FAIL if is_failure else TransitionOutcome.MUTATED_STATE
            )
        )
        self.symbolic_theory.record_outcome(
            self.last_action_id, outcome, context_key=self.current_context_id
        )

    def consolidate_skills(self) -> dict[str, Any]:
        """Generalize recurring rules and anti-unify wake streams via `LibraryLearner`."""
        generalized_rules = self.planner.generalize_rules(workspace=self.tiered_workspace)
        summary: dict[str, Any] = {"generalized_rules": generalized_rules, "promoted_count": 0}
        if len(self.library_learner.wake_traces) >= 2:
            lib_summary = self.library_learner.sleep_consolidation(
                self.tiered_workspace, tenant_id=self.world_id
            )
            for sid, skill in self.library_learner.promoted_skills.items():
                self.planner.consolidated_skills[sid] = skill
            summary.update(lib_summary)
        return summary

    def step(
        self,
        observation: SymbolicObservation | EmbodiedObservation | Any,
        *,
        last_action: Any | None = None,
        **_: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Run one Observe -> Record -> Plan -> Emit InstructionStream cognitive tick."""
        if last_action is not None and self.last_action_id is None:
            self.last_action_id = last_action
        if isinstance(observation, Mapping) and "facts" in observation:
            observation = SymbolicObservation(**dict(observation))
        elif not isinstance(observation, (SymbolicObservation, EmbodiedObservation)):
            observation = EmbodiedObservation(lattice=observation)

        # Normalize into SymbolicObservation
        facts, sig, avail, meta = _normalize_facts_and_sig(observation)
        goals = tuple(
            g if isinstance(g, GoalSpec) else GoalSpec(goal_id="goal", target_facts=dict(g))
            for g in (getattr(observation, "goals", ()) or ())
            if isinstance(g, (GoalSpec, Mapping))
        )
        bindings = tuple(getattr(observation, "candidate_bindings", ()) or ())
        sym_obs = SymbolicObservation(
            facts=facts,
            available_actions=tuple(a if isinstance(a, ActionSchema) else a for a in avail),
            candidate_bindings=bindings,
            goals=goals,
            goal_distance=getattr(observation, "goal_distance", None),
            state_signature=sig,
            context_id=str(getattr(observation, "context_id", self.current_context_id)),
            metadata=dict(meta or {}),
        )

        # Assimilate outcome from previous action automatically on sequential steps
        terminal = getattr(observation, "terminal", None)
        if self.prev_facts is not None and self.last_action_id is not None:
            self.assimilate_feedback(
                sym_obs,
                is_failure=(terminal == TerminalSignal.FAILURE),
                is_success=(terminal == TerminalSignal.SUCCESS),
            )

        ws_for_vm = (
            self.services.workspace
            if (self.services is not None and getattr(self.services, "workspace", None) is not None)
            else (
                self.tiered_workspace.working_state if self.tiered_workspace is not None else None
            )
        )
        plan_exec = self.planner.plan(
            sym_obs,
            workspace=ws_for_vm,
            services=self.services,
            execute_in_vm=True,
        )

        if plan_exec is None or not plan_exec.steps:
            fallback_acts = sym_obs.resolved_action_ids()
            chosen_id = fallback_acts[0] if fallback_acts else None
            chosen_params = None
            branch = "no_available_actions"
            stream = None
            steps_out: list[dict[str, Any]] = []
            conf = 0.0
        else:
            first_step = plan_exec.steps[0]
            chosen_id = first_step.action_id
            chosen_params = dict(first_step.params) if first_step.params else None
            branch = plan_exec.branch
            stream = plan_exec.instruction_stream
            steps_out = [{"action_id": s.action_id, "params": s.params} for s in plan_exec.steps]
            conf = plan_exec.confidence

        self.phase = (
            EpistemicPhase.EXPLOITATION
            if branch in ("consolidated_skill", "multi_step_symbolic_plan", "active_skill_queue")
            else EpistemicPhase.EPISTEMIC_EXPLORATION
        )
        self.prev_facts = facts
        self.prev_sig = sig
        self.last_action_id = chosen_id
        self.last_action_params = chosen_params
        self.last_execution = plan_exec
        self.step_counter += 1

        result_meta: dict[str, Any] = {
            "branch": branch,
            "phase": str(self.phase),
            "confidence": conf,
            "params": chosen_params,
            "plan": steps_out,
            "plan_source": plan_exec.source_skill_id if plan_exec else None,
            "instruction_stream": stream,
        }
        return chosen_id, result_meta

    def decide(
        self,
        observation: SymbolicObservation | EmbodiedObservation | Any,
        available_actions: Sequence[Any] = (),
        **kwargs: Any,
    ) -> tuple[Any, dict[str, Any] | None, dict[str, Any]]:
        """Legacy helper signature returning `(action_id, params_dict, metadata)`."""
        if not isinstance(observation, (SymbolicObservation, EmbodiedObservation)):
            observation = EmbodiedObservation(
                lattice=observation,
                available_actions=tuple(available_actions),
                metadata=kwargs,
            )
        elif available_actions and not getattr(observation, "available_actions", ()):
            observation = EmbodiedObservation(
                lattice=getattr(observation, "lattice", None),
                facts=getattr(observation, "facts", {}),
                available_actions=tuple(available_actions),
                candidate_bindings=getattr(observation, "candidate_bindings", ()),
                goals=getattr(observation, "goals", ()),
                goal_distance=getattr(observation, "goal_distance", None),
                state_signature=getattr(observation, "state_signature", None),
                terminal=getattr(observation, "terminal", None),
                metadata=getattr(observation, "metadata", {}),
            )
        act, meta = self.step(observation)
        return act, meta.get("params"), meta

    def on_boundary(self, boundary: Any) -> None:
        kind, retain_dyn, _ = resolve_boundary_flags(boundary)
        if retain_dyn:
            self.consolidate_skills()
        if self.tiered_workspace is not None:
            self.persist_to_workspace()
        self.planner.reset_episode(retain_knowledge=bool(retain_dyn))
        self.prev_facts = None
        self.prev_sig = None
        self.last_action_id = None
        self.last_action_params = None
        self.last_execution = None
        if kind == EpisodeBoundaryKind.CONTEXT_RESET and not retain_dyn:
            self.surprise_engine.reset_ledger()

    def reset_episode(
        self,
        *,
        retain_dynamics: bool = True,
        retain_knowledge: bool | None = None,
    ) -> None:
        keep = retain_dynamics if retain_knowledge is None else retain_knowledge
        if keep:
            self.consolidate_skills()
        if self.tiered_workspace is not None:
            self.persist_to_workspace()
        self.planner.reset_episode(retain_knowledge=bool(keep))
        self.prev_facts = None
        self.prev_sig = None
        self.last_action_id = None
        self.last_action_params = None
        self.last_execution = None
        self.last_action = None


__all__ = ["AutonomousEpistemicEngine"]
