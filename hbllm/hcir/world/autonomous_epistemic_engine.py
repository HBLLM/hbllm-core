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

import numpy as np

from hbllm.hcir.planning.universal import (
    ActionSchema,
    GoalSpec,
    PlannedExecution,
    SymbolicObservation,
    UniversalSymbolicPlanner,
    canonical_state_signature,
)
from hbllm.hcir.skills.library_learner import LibraryLearner
from hbllm.hcir.snn.eligibility import SpikingEligibilityTracker
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.causal import HCIRSymbolicWorldTheory, TransitionOutcome
from hbllm.hcir.world.percept import (
    EmbodiedObservation,
    EpisodeBoundaryKind,
    EpistemicPhase,
    TerminalSignal,
    hash_payload_signature,
    resolve_boundary_flags,
)
from hbllm.hcir.world.predictive_reality import PredictiveRealityModel
from hbllm.hcir.world.surprise_engine import SurpriseEngine
from hbllm.hcir.world.world_state_snapshot import WorldStateSnapshot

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

    if isinstance(obs, EmbodiedObservation):
        raw_facts = dict(obs.facts)
        lattice = obs.lattice
        sig = obs.state_signature
        avail = tuple(obs.available_actions)
        meta = dict(obs.metadata)
    else:
        try:
            obs_ns: Mapping[str, Any] = vars(obs)
        except TypeError:
            obs_ns = {}
        raw_facts = dict(obs_ns.get("facts") or {})
        lattice = obs_ns.get("lattice")
        sig = obs_ns.get("state_signature")
        avail = tuple(obs_ns.get("available_actions") or ())
        meta = dict(obs_ns.get("metadata") or {})

    if sig is None:
        sig = (
            hash_payload_signature(lattice)
            if lattice is not None
            else canonical_state_signature(raw_facts)
        )
    if not raw_facts and lattice is not None:
        raw_facts = {"payload_sig": sig.hex()}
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

        self.symbolic_theory = HCIRSymbolicWorldTheory(world_id=world_id)
        self.planner = UniversalSymbolicPlanner(transition_kb=self.symbolic_theory.transition_kb)
        self.working_memory = _WorkingMemoryView(universal_planner=self.planner)
        self.predictive_reality = PredictiveRealityModel()
        self.surprise_engine = SurpriseEngine()
        self.eligibility_tracker = SpikingEligibilityTracker()
        self.library_learner = LibraryLearner(tiered_workspace=tiered_workspace)
        self.episodic_cortex: Any | None = None
        self.hydrated_constraints: dict[str, dict[str, Any]] = {}

        self.step_counter: int = 0
        self.step_limit: int | None = None
        self.phase: EpistemicPhase = EpistemicPhase.EPISTEMIC_EXPLORATION
        self.current_context_id: str = "0"
        self.prev_facts: dict[str, Any] | None = None
        self.prev_sig: bytes | None = None
        self.prev_meta: dict[str, Any] | None = None
        self.prev_lattice: Any | None = None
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
            else ([workspace.graph] if isinstance(workspace, HCIRWorkspaceState) else [])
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
        """Implement `Consolidatable` protocol over planner memory and causal theory."""
        ops: list[Any] = list(self.planner.to_transaction_operations())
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
        raw_lattice: Any = None,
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
        curr_facts, curr_sig, _, curr_meta = _normalize_facts_and_sig(observation)
        obs_goals = (
            observation.goals
            if isinstance(observation, (SymbolicObservation, EmbodiedObservation))
            else ()
        )
        goals = tuple(
            g if isinstance(g, GoalSpec) else GoalSpec(goal_id="goal", target_facts=dict(g))
            for g in obs_goals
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
            exp_eff = self.last_execution.steps[0].expected_effects
            if any(curr_facts.get(k, "__MISSING__") != v for k, v in exp_eff.items()):
                self.planner.active_plan_queue.clear()
                self.planner.replan_count += 1

        obs_terminal = (
            observation.terminal
            if isinstance(observation, EmbodiedObservation)
            else (
                observation.metadata.get("terminal")
                if isinstance(observation.metadata, Mapping)
                else None
            )
        )
        obs_goal_dist = (
            observation.goal_distance
            if isinstance(observation, (SymbolicObservation, EmbodiedObservation))
            else None
        )
        obs_lattice = observation.lattice if isinstance(observation, EmbodiedObservation) else None
        eff_failure = bool(is_failure or obs_terminal == TerminalSignal.FAILURE)
        eff_success = bool(is_success or obs_terminal == TerminalSignal.SUCCESS)
        self.planner.record_transition(
            prev_facts=self.prev_facts,
            action_id=self.last_action_id,
            params=self.last_action_params,
            curr_facts=curr_facts,
            prev_sig=self.prev_sig,
            curr_sig=curr_sig,
            goals=goals,
            goal_distance=obs_goal_dist,
            is_failure=eff_failure,
            is_success=eff_success,
            prev_metadata=self.prev_meta,
            curr_metadata=curr_meta,
            curr_lattice=raw_lattice if raw_lattice is not None else obs_lattice,
            workspace=self.tiered_workspace,
        )
        for sf in self.planner._terminal_success_features:
            self.symbolic_theory.induce_goal(sf, evidence="terminal_success")
        for ff in self.planner._fatal_features:
            self.symbolic_theory.lethal_features.add(ff)
        curr_lattice = raw_lattice if raw_lattice is not None else obs_lattice
        if (
            (eff_success or eff_failure)
            and self.prev_lattice is not None
            and curr_lattice is not None
        ):
            import numpy as np

            p_arr = np.asarray(self.prev_lattice)
            c_arr = np.asarray(curr_lattice)
            if p_arr.shape == c_arr.shape and p_arr.size > 0:
                p_vals, p_cnts = np.unique(p_arr, return_counts=True)
                c_vals, c_cnts = np.unique(c_arr, return_counts=True)
                p_map = {int(v): int(c) for v, c in zip(p_vals, p_cnts, strict=False)}
                c_map = {int(v): int(c) for v, c in zip(c_vals, c_cnts, strict=False)}
                bg_val = int(p_vals[int(np.argmax(p_cnts))])
                # Feature value whose count dropped on terminal step (entered/consumed entity)
                for fv, cnt in p_map.items():
                    if fv != bg_val and c_map.get(fv, 0) < cnt:
                        if eff_success:
                            self.symbolic_theory.induce_goal(fv, evidence="terminal_diff")
                            self.planner._terminal_success_features.add(fv)
                if eff_failure:
                    changed_mask = p_arr != c_arr
                    for fv in np.unique(c_arr[changed_mask]):
                        fi = int(fv)
                        if fi != bg_val and p_map.get(fi, 0) > 0:
                            self.symbolic_theory.lethal_features.add(fi)
                            self.planner._fatal_features.add(fi)
        eff_tenant = (
            self.tiered_workspace.tenant_id
            if self.tiered_workspace is not None and self.tiered_workspace.tenant_id
            else "default"
        )
        if eff_success:
            if (
                self.last_execution is not None
                and self.last_execution.instruction_stream is not None
            ):
                self.library_learner.record_stream(
                    self.last_execution.instruction_stream,
                    success=True,
                    tenant_id=eff_tenant,
                )
        outcome = (
            TransitionOutcome.TERMINAL_WIN
            if eff_success
            else (
                TransitionOutcome.TERMINAL_FAIL if eff_failure else TransitionOutcome.MUTATED_STATE
            )
        )
        self.symbolic_theory.record_outcome(
            self.last_action_id, outcome, context_key=self.current_context_id
        )

        # Track 2: continuous-time spiking eligibility traces for delayed causal attribution
        self.eligibility_tracker.record_action(str(self.last_action_id), step=self.step_counter)
        if eff_success or (
            self.prev_sig is not None
            and curr_sig != self.prev_sig
            and self.last_surprise is not None
            and self.last_surprise.is_surprising
        ):
            eff_tag = "terminal_win" if eff_success else f"state_shift:{curr_sig.hex()[:8]}"
            self.eligibility_tracker.attribute_effect(
                eff_tag,
                step=self.step_counter,
                transition_kb=self.symbolic_theory.transition_kb,
            )

        # Track 3: closed-loop neuromodulation updates from surprise/reward/progress
        neuromod = self.services.neuromodulation if self.services is not None else None
        if neuromod is not None:
            if self.last_surprise is not None and self.last_surprise.is_surprising:
                neuromod.signal_novelty(
                    min(1.0, 0.55 + 0.45 * float(self.last_surprise.surprise_score))
                )
            if eff_success:
                neuromod.signal_reward(0.4)
                neuromod.signal_stress(0.1)
            elif eff_failure:
                neuromod.signal_reward(-0.5)
                neuromod.signal_stress(0.85)
            elif (
                obs_goal_dist is not None
                and self.planner._prev_goal_dist < float("inf")
                and float(obs_goal_dist) < self.planner._prev_goal_dist
            ):
                neuromod.signal_reward(0.15)
                neuromod.signal_attention_focus(0.65)

        if self.grounding_bridge is not None:
            try:
                if self.grounding_bridge.state.active_predictions:
                    self.grounding_bridge.process_assimilation(
                        current_entity_states=self.grounding_bridge.state.last_entity_states,
                        terminal=obs_terminal,
                    )
                    if len(self.grounding_bridge.state.pending_epistemic_goals) > 8:
                        self.grounding_bridge.state.pending_epistemic_goals = (
                            self.grounding_bridge.state.pending_epistemic_goals[-8:]
                        )
                self.grounding_bridge.sync_theory_roles(
                    self.symbolic_theory,
                    hazard_features=self.planner._fatal_features,
                )
            except Exception as exc:
                logger.debug("grounding_bridge assimilation sync error: %s", exc)

    def consolidate_skills(self) -> dict[str, Any]:
        """Generalize recurring rules and anti-unify wake streams via `LibraryLearner`."""
        eff_tenant = (
            self.tiered_workspace.tenant_id
            if self.tiered_workspace is not None and self.tiered_workspace.tenant_id
            else "default"
        )
        generalized_rules = self.planner.generalize_rules(workspace=self.tiered_workspace)
        comp_stats = self.planner._plan_composer.consolidate_composite_plans(
            library_learner=self.library_learner,
            workspace=self.tiered_workspace,
            tenant_id=eff_tenant,
        )
        summary: dict[str, Any] = {
            "generalized_rules": generalized_rules,
            "promoted_count": 0,
            "composite_plans_promoted": comp_stats.promoted_this_pass,
        }
        if len(self.library_learner.wake_traces) >= 2:
            if len(self.library_learner.wake_traces) > 16:
                self.library_learner.wake_traces = self.library_learner.wake_traces[-16:]
            lib_summary = self.library_learner.sleep_consolidation(
                self.tiered_workspace, tenant_id=eff_tenant
            )
            for sid, skill in list(self.library_learner.promoted_skills.items())[-32:]:
                self.planner.consolidated_skills[sid] = skill
            summary.update(lib_summary)
        return summary

    def _build_world_model_context(
        self,
        facts: Mapping[str, Any],
        action_ids: Sequence[Any],
    ) -> dict[str, Any]:
        """Build domain-agnostic World-Model predictions & role beliefs for planning."""
        ent_states = (
            dict(self.grounding_bridge.state.last_entity_states)
            if self.grounding_bridge is not None
            else {}
        )
        role_priors = (
            {int(k): dict(v) for k, v in self.grounding_bridge.state.last_role_priors.items()}
            if self.grounding_bridge is not None
            else {}
        )
        epistemic_goals = (
            [g.goal_intent for g in self.grounding_bridge.state.pending_epistemic_goals[-4:]]
            if self.grounding_bridge is not None
            else []
        )
        snapshot = WorldStateSnapshot(
            world_id=self.world_id,
            timestamp=0.0,
            variables=dict(facts),
            entity_states=ent_states,
        )
        action_predictions: dict[str, dict[str, Any]] = {}
        kb = self.symbolic_theory.transition_kb
        for aid in action_ids:
            pred = self.predictive_reality.predict(
                snapshot,
                str(aid),
                transition_kb=kb,
            )
            action_predictions[str(aid)] = {
                "confidence": float(pred.confidence),
                "lethal_prob": float(pred.predicted_state.get("lethal_prob", 0.0)),
                "traversability": float(pred.predicted_state.get("traversability_posterior", 0.5)),
                "effects": list(pred.predicted_state.get("predicted_effects", ())),
            }
        return {
            "role_priors": role_priors,
            "entity_states": ent_states,
            "epistemic_goals": epistemic_goals,
            "action_predictions": action_predictions,
        }

    def step(
        self,
        observation: SymbolicObservation | EmbodiedObservation | Any,
        *,
        last_action: Any | None = None,
        **_: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Run one Observe -> Record -> Plan -> Emit InstructionStream cognitive tick."""
        if last_action is not None:
            self.last_action_id = last_action
        if isinstance(observation, Mapping) and "facts" in observation:
            observation = SymbolicObservation(**dict(observation))
        elif not isinstance(observation, (SymbolicObservation, EmbodiedObservation)):
            observation = EmbodiedObservation(lattice=observation)

        # Normalize into SymbolicObservation
        facts, sig, avail, meta = _normalize_facts_and_sig(observation)
        is_sym = isinstance(observation, SymbolicObservation)
        is_emb = isinstance(observation, EmbodiedObservation)
        goals = tuple(
            g if isinstance(g, GoalSpec) else GoalSpec(goal_id="goal", target_facts=dict(g))
            for g in (observation.goals if (is_sym or is_emb) else ())
            if isinstance(g, (GoalSpec, Mapping))
        )
        bindings = tuple(observation.candidate_bindings) if is_sym else ()
        actuators = tuple(observation.actuators) if is_sym else ()
        sym_obs = SymbolicObservation(
            facts=facts,
            available_actions=tuple(a if isinstance(a, ActionSchema) else a for a in avail),
            candidate_bindings=bindings,
            goals=goals,
            goal_distance=observation.goal_distance if (is_sym or is_emb) else None,
            state_signature=sig,
            context_id=str(
                observation.context_id if (is_sym or is_emb) else self.current_context_id
            ),
            metadata=dict(meta or {}),
            actuators=actuators,
        )

        raw_lat_obs = observation.lattice if is_emb else None
        # Stage 1: route perception through the grounding bridge when attached
        if self.grounding_bridge is not None:
            try:
                entities = list(observation.entities) if is_emb else []
                obs_meta = observation.metadata if (is_sym or is_emb) else None
                if not entities and isinstance(obs_meta, Mapping):
                    entities = list(obs_meta.get("entities") or ())
                    if not entities and isinstance(obs_meta.get("perceptual_graph"), Mapping):
                        pg_e = obs_meta["perceptual_graph"].get("entities")
                        if pg_e:
                            entities = list(pg_e)[:48]
                if not entities and raw_lat_obs is not None:
                    arr = np.asarray(raw_lat_obs)
                    if arr.ndim == 2 and np.issubdtype(arr.dtype, np.number):
                        from hbllm.hcir.primitives import segment_entities

                        entities = list(segment_entities(arr))
                sge_out = self.grounding_bridge.process_perception(
                    ctx=None,
                    extracted_entities=entities,
                )
                sge_ent = sge_out.get("sge_entity_states")
                if isinstance(sge_ent, Mapping):
                    self.grounding_bridge.state.last_entity_states = dict(sge_ent)
                mission_raw = (
                    meta.get("mission") or meta.get("instruction") or meta.get("rule_hint")
                    if isinstance(meta, Mapping)
                    else None
                )
                if isinstance(mission_raw, str):
                    mission_clean = mission_raw.strip()
                    if (
                        mission_clean
                        and mission_clean != self.grounding_bridge.state.grounded_mission_text
                    ):
                        pg_m = meta.get("perceptual_graph") if isinstance(meta, Mapping) else None
                        pg_ents = pg_m.get("entities") if isinstance(pg_m, Mapping) else None
                        priors = self.grounding_bridge.ground_mission_instruction(
                            mission_clean,
                            theory=self.symbolic_theory,
                            entities=pg_ents,
                            curr_grid=raw_lat_obs,
                        )
                        self.grounding_bridge.state.grounded_mission_text = mission_clean
                        goal_feats = {
                            int(f)
                            for f, d in priors.items()
                            if isinstance(f, int) and d.get("goal", 0.0) >= 0.5
                        }
                        haz_feats = {
                            int(f)
                            for f, d in priors.items()
                            if isinstance(f, int) and d.get("hazard", 0.0) >= 0.5
                        }
                        if goal_feats or haz_feats:
                            self.planner.apply_mission_priors(goal_feats, haz_feats)
            except Exception:
                logger.warning("grounding_bridge.process_perception failed", exc_info=True)

        # Assimilate outcome from previous action automatically on sequential steps
        terminal = observation.terminal if is_emb else None
        if terminal is None and isinstance(meta, Mapping):
            terminal = meta.get("terminal")
        term_str = (
            str(terminal.value if isinstance(terminal, TerminalSignal) else terminal).lower()
            if terminal is not None
            else ""
        )
        if self.prev_facts is not None and self.last_action_id is not None:
            self.assimilate_feedback(
                sym_obs,
                is_failure=(terminal == TerminalSignal.FAILURE or term_str == "failure"),
                is_success=(terminal == TerminalSignal.SUCCESS or term_str == "success"),
                raw_lattice=raw_lat_obs,
            )
        elif raw_lat_obs is not None:
            pg0 = meta.get("perceptual_graph") if isinstance(meta, Mapping) else None
            ego0 = pg0.get("ego") if isinstance(pg0, Mapping) else None
            ego_tup0 = (int(ego0[0]), int(ego0[1])) if ego0 else None
            self.planner.observe_raw_lattice(raw_lat_obs, ego_pos=ego_tup0)

        wm_ctx = self._build_world_model_context(sym_obs.facts, sym_obs.resolved_action_ids())
        sym_obs.metadata["world_model_context"] = wm_ctx
        ws_for_vm = (
            self.services.workspace
            if (self.services is not None and self.services.workspace is not None)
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

        if (
            self.grounding_bridge is not None
            and chosen_id is not None
            and self.grounding_bridge.state.last_entity_states
        ):
            self.grounding_bridge.state.active_predictions = (
                self.grounding_bridge.predictor.predict_next_state(
                    self.grounding_bridge.state.last_entity_states,
                    action_type=str(chosen_id),
                    dt=1.0,
                )
            )

        self.phase = (
            EpistemicPhase.EXPLOITATION
            if branch in ("consolidated_skill", "multi_step_symbolic_plan", "active_skill_queue")
            else EpistemicPhase.EPISTEMIC_EXPLORATION
        )
        self.prev_facts = facts
        self.prev_sig = sig
        self.prev_meta = dict(meta or {}) if meta else None
        self.prev_lattice = (
            raw_lat_obs.copy() if isinstance(raw_lat_obs, np.ndarray) else raw_lat_obs
        )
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
        elif (
            isinstance(observation, EmbodiedObservation)
            and available_actions
            and not observation.available_actions
        ):
            observation = EmbodiedObservation(
                lattice=observation.lattice,
                facts=observation.facts,
                available_actions=tuple(available_actions),
                entities=observation.entities,
                goals=observation.goals,
                goal_distance=observation.goal_distance,
                state_signature=observation.state_signature,
                terminal=observation.terminal,
                metadata=observation.metadata,
            )
        elif (
            isinstance(observation, SymbolicObservation)
            and available_actions
            and not observation.available_actions
        ):
            observation = SymbolicObservation(
                facts=observation.facts,
                available_actions=tuple(available_actions),
                candidate_bindings=observation.candidate_bindings,
                goals=observation.goals,
                goal_distance=observation.goal_distance,
                state_signature=observation.state_signature,
                context_id=observation.context_id,
                metadata=observation.metadata,
                actuators=observation.actuators,
            )
        act, meta = self.step(observation)
        return act, meta.get("params"), meta

    def on_boundary(self, boundary: Any) -> None:
        kind, retain_dyn, is_same_context = resolve_boundary_flags(boundary)
        if retain_dyn:
            self.consolidate_skills()
        self.library_learner.on_boundary(boundary)
        if self.grounding_bridge is not None:
            self.grounding_bridge.on_boundary(boundary)
            self.grounding_bridge.state.grounded_mission_text = None
        if self.tiered_workspace is not None:
            self.persist_to_workspace()
        self.planner.reset_episode(
            retain_knowledge=bool(retain_dyn),
            is_same_context=bool(is_same_context),
        )
        self.eligibility_tracker.reset(retain_coincidences=bool(retain_dyn))
        self.prev_facts = None
        self.prev_sig = None
        self.prev_meta = None
        self.prev_lattice = None
        self.last_action_id = None
        self.last_action_params = None
        self.last_execution = None
        if kind == EpisodeBoundaryKind.CONTEXT_RESET and not retain_dyn:
            self.surprise_engine.reset_ledger()
            if self.services is not None and self.services.neuromodulation is not None:
                self.services.neuromodulation.reset()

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
        self.eligibility_tracker.reset(retain_coincidences=bool(keep))
        self.prev_facts = None
        self.prev_sig = None
        self.prev_meta = None
        self.prev_lattice = None
        self.last_action_id = None
        self.last_action_params = None
        self.last_execution = None
        self.last_action = None


__all__ = ["AutonomousEpistemicEngine"]
