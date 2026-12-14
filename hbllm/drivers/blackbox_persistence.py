"""Workspace synchronization and KnowledgeGraph disk persistence mixin for CognitiveBlackbox."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from hbllm.drivers.knowledge_graph import KnowledgeGraph
from hbllm.drivers.spatial_planner import ObjectAffordanceRule
from hbllm.hcir.graph import WorldVariableNode
from hbllm.hcir.subgoal_decomposer import HCIRSkill
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.motor_calibration import ActionDynamicsModel, StateMutationModel

if TYPE_CHECKING:
    from hbllm.drivers.cognitive_blackbox import CognitiveBlackbox

logger = logging.getLogger(__name__)


class BlackboxPersistenceMixin:
    """State mutation recording, workspace graph sync, and KnowledgeGraph I/O."""

    def record_state_mutation(
        self: CognitiveBlackbox,
        mutation: StateMutationModel,
        source_id: str = "default",
    ) -> None:
        """Record or reinforce a learned state mutation model."""
        state = self.get_state(source_id)
        for existing in state.state_mutations:
            if (
                existing.trigger_type == mutation.trigger_type
                and existing.trigger_pos == mutation.trigger_pos
                and existing.trigger_feature == mutation.trigger_feature
                and existing.mutation_type == mutation.mutation_type
            ):
                existing.record_observation(mutation.posterior_value)
                return
        state.state_mutations.append(mutation)
        logger.info(
            "CognitiveBlackbox[%s]: Induced StateMutationModel(%s at pos=%s feat=%s: %s -> %s)",
            source_id,
            mutation.mutation_type,
            mutation.trigger_pos,
            mutation.trigger_feature,
            mutation.prior_value,
            mutation.posterior_value,
        )

        # Harvest procedural sub-skill from recent actions leading to this mutation
        if state.recent_action_history:
            sub_seq = list(state.recent_action_history[-8:])
            sub_data = list(state.recent_action_data_history[-8:])
            skill_id = f"mut_{mutation.mutation_type}_{mutation.trigger_feature}"
            learned_skill = HCIRSkill(
                skill_id=skill_id,
                preconditions={
                    "trigger_pos": mutation.trigger_pos,
                    "trigger_feature": mutation.trigger_feature,
                },
                action_sequence=sub_seq,
                action_data_sequence=sub_data,
                expected_effect={
                    "mutation_type": mutation.mutation_type,
                    "posterior_value": mutation.posterior_value,
                },
                confidence=0.85,
                times_executed=1,
                times_succeeded=1,
            )
            state.learned_skills[skill_id] = learned_skill
            self._commit_skill_to_workspace(learned_skill)
            logger.info(
                "CognitiveBlackbox[%s]: Harvested procedural sub-skill '%s' (%d actions) producing %s -> %s",
                source_id,
                skill_id,
                len(sub_seq),
                mutation.prior_value,
                mutation.posterior_value,
            )

    # ── Workspace Graph Synchronization ───────────────────────────────────

    def sync_state_to_workspace(self: CognitiveBlackbox, source_id: str = "default") -> None:
        """Push current agent state into workspace graph variables.

        This enables the spatial planner and subgoal decomposer to read
        agent state from the workspace graph without parameter threading.
        """
        state = self.get_state(source_id)

        # Carrying state
        self._upsert_var(
            "var_carrying_state",
            {
                "holding": state.carrying.holding,
                "offset": list(state.carrying.offset),
                "entity_id": state.carrying.entity_id,
            },
        )

        # Delivered positions
        self._upsert_var("var_delivered_positions", [list(p) for p in state.delivered_positions])

        # Sync with epistemic engine symbolic world theory (single source of truth)
        if source_id in self._epistemic_engines:
            ee = self._epistemic_engines[source_id]
            if hasattr(ee, "symbolic_theory"):
                state.learned_target_features.update(ee.symbolic_theory.goal_features)
                state.learned_obstacle_features.update(ee.symbolic_theory.lethal_features)
                for tg in state.learned_target_features:
                    ee.symbolic_theory.induce_goal(tg, evidence="blackbox_state")
                for ob in state.learned_obstacle_features:
                    ee.symbolic_theory.lethal_features.add(ob)

        # Learned target features
        if state.learned_target_features:
            self._upsert_var("var_target_features", list(state.learned_target_features))
            self._upsert_var("var_target_entity_features", list(state.learned_target_features))

        # Learned obstacle features
        if state.learned_obstacle_features:
            self._upsert_var("var_obstacle_features", list(state.learned_obstacle_features))

        # Learned traversable features
        if state.learned_traversable_features:
            self._upsert_var("var_traversable_features", list(state.learned_traversable_features))

        # Learned compound signatures & affordance rules
        if state.learned_target_signatures:
            self._upsert_var("var_target_signatures", list(state.learned_target_signatures))
        if state.learned_cargo_signatures:
            self._upsert_var("var_cargo_signatures", list(state.learned_cargo_signatures))
        if state.learned_obstacle_signatures:
            self._upsert_var("var_obstacle_signatures", list(state.learned_obstacle_signatures))
        if state.learned_affordance_rules:
            self._upsert_var(
                "var_affordance_rules",
                {
                    k: v.to_dict() if hasattr(v, "to_dict") else asdict(v)
                    for k, v in state.learned_affordance_rules.items()
                },
            )

        # Action capabilities (inferred dynamically from motor models / registered actions)
        has_interactive = any(
            (m.delta_r == 0 and m.delta_c == 0 and getattr(m, "probes_tested", 0) > 0)
            for m in state.action_models.values()
        )
        self._upsert_var(
            "var_action_capabilities",
            {
                "has_interaction": has_interactive,
                "pickup_drop": has_interactive,
            },
        )

        # Step size
        self._upsert_var("var_step_size", state.step_size)

        # Explored entity positions and IDs
        if state.explored_entity_positions:
            self._upsert_var(
                "var_explored_entity_positions",
                [list(p) for p in state.explored_entity_positions],
            )
        if state.explored_entity_ids:
            self._upsert_var(
                "var_explored_entity_ids",
                list(state.explored_entity_ids),
            )

        # Learned state mutations
        if state.state_mutations:
            self._upsert_var(
                "var_state_mutations",
                [m.to_dict() for m in state.state_mutations],
            )

        # Synchronize any pending learned skills as homoiconic SkillNodes in workspace
        for skill_id, skill in state.learned_skills.items():
            if self.workspace.graph.get_node(skill_id) is None:
                self._commit_skill_to_workspace(skill)

    def _commit_skill_to_workspace(self: CognitiveBlackbox, skill: HCIRSkill) -> None:
        """Persist an HCIRSkill as a homoiconic SkillNode inside the workspace graph."""
        eff_tenant = getattr(self.workspace, "tenant_id", None) or self.tenant_id or "default"
        node = skill.to_skill_node(tenant_id=eff_tenant)
        self.workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=node.id,
                    node_data=node.model_dump(),
                )
            ],
            author="cognitive_blackbox",
            tenant_id=eff_tenant,
        )

    def _upsert_var(self: CognitiveBlackbox, name: str, value: Any) -> None:
        """Upsert a WorldVariableNode into the workspace graph."""
        from hbllm.hcir.types import Scope

        eff_tenant = getattr(self.workspace, "tenant_id", None) or self.tenant_id or "default"
        existing = self.workspace.graph.get_node(name)
        if isinstance(existing, WorldVariableNode):
            op = TransactionOperation(
                op=TransactionOp.MODIFY_NODE, node_id=name, changes={"value": value}
            )
        else:
            node = WorldVariableNode(
                id=name,
                variable_name=name,
                value=value,
                scope=Scope(tenant_id=eff_tenant),
            )
            op = TransactionOperation(
                op=TransactionOp.UPSERT_NODE, node_id=name, node_data=node.model_dump()
            )
        self.workspace.commit_operations([op], author="cognitive_blackbox", tenant_id=eff_tenant)

    def save_knowledge(
        self: CognitiveBlackbox,
        path_or_dir: str | Path,
        source_id: str = "default",
        **metadata: Any,
    ) -> Path:
        """Persist learned knowledge graph and state for a domain/environment.

        Uses core KnowledgeGraph.save_to_disk() to write the entity-relation
        graph containing motor models, obstacle/target classifications,
        and affordance invariants.

        Args:
            path_or_dir: Target file path (.json) or directory to save inside.
            source_id: Environment/source identifier (e.g. 'cd82', 'arc_agi').

        Returns:
            The Path where knowledge was written.
        """
        p = Path(path_or_dir)
        if p.is_dir() or p.suffix != ".json":
            p.mkdir(parents=True, exist_ok=True)
            target_path = p / f"{source_id}_knowledge_graph.json"
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            target_path = p

        kg = self.get_knowledge_graph(source_id)
        state = self.get_state(source_id)

        # Fallback/sync from active source if source_id state is empty
        if (
            not state.action_models
            and not state.learned_obstacle_features
            and state.avatar_feature is None
        ):
            for fallback_id in ["default"]:
                if fallback_id in self._source_states and fallback_id != source_id:
                    fb_state = self._source_states[fallback_id]
                    if (
                        fb_state.action_models
                        or fb_state.learned_obstacle_features
                        or fb_state.avatar_feature is not None
                    ):
                        state = fb_state
                        self._source_states[source_id] = fb_state
                        break

        # Project all current state features into KnowledgeGraph before saving
        if state.avatar_feature is not None:
            av_id = int(state.avatar_feature)
            kg.add_entity(
                label=f"feat_{av_id}",
                entity_type="perceptual_feature",
                attributes={"feature_id": av_id, "role": "avatar"},
            )
            kg.add_relation(
                source_label=f"feat_{av_id}",
                target_label="avatar",
                relation_type="is_a",
                weight=1.0,
            )
        for ob in state.learned_obstacle_features:
            ob_id = int(ob)
            if state.avatar_feature is not None and ob_id == int(state.avatar_feature):
                continue
            kg.add_entity(
                label=f"feat_{ob_id}",
                entity_type="perceptual_feature",
                attributes={"feature_id": ob_id, "role": "obstacle"},
            )
            kg.add_relation(
                source_label=f"feat_{ob_id}",
                target_label="obstacle",
                relation_type="is_a",
                weight=1.0,
            )
        for tg in state.learned_target_features:
            tg_id = int(tg)
            if state.avatar_feature is not None and tg_id == int(state.avatar_feature):
                continue
            kg.add_entity(
                label=f"feat_{tg_id}",
                entity_type="perceptual_feature",
                attributes={"feature_id": tg_id, "role": "target"},
            )
            kg.add_relation(
                source_label=f"feat_{tg_id}",
                target_label="target",
                relation_type="is_a",
                weight=1.0,
            )
        for tr in state.learned_traversable_features:
            tr_id = int(tr)
            kg.add_entity(
                label=f"feat_{tr_id}",
                entity_type="perceptual_feature",
                attributes={"feature_id": tr_id, "role": "traversable"},
            )
            kg.add_relation(
                source_label=f"feat_{tr_id}",
                target_label="traversable",
                relation_type="is_a",
                weight=1.0,
            )
        for a_id, m in state.action_models.items():
            conf = float(getattr(m, "confidence", 0.5))
            dr = int(getattr(m, "delta_r", 0))
            dc = int(getattr(m, "delta_c", 0))
            if conf < 0.5 or abs(dr) > 10 or abs(dc) > 10:
                continue
            kg.add_entity(
                label=f"action_{a_id}",
                entity_type="motor_action",
                attributes={
                    "action_id": a_id,
                    "delta_r": dr,
                    "delta_c": dc,
                    "confidence": conf,
                    "probes_tested": getattr(m, "probes_tested", 1),
                },
            )
            kg.add_relation(
                source_label=f"env_{source_id}",
                target_label=f"action_{a_id}",
                relation_type="affords_action",
                weight=getattr(m, "confidence", 0.5),
                metadata={"delta_r": getattr(m, "delta_r", 0), "delta_c": getattr(m, "delta_c", 0)},
            )

        # Project abstract affordance rules into KnowledgeGraph
        for sig_key, rule in state.learned_affordance_rules.items():
            rule_dict = rule.to_dict() if hasattr(rule, "to_dict") else asdict(rule)
            kg.add_entity(
                label=f"affordance_{sig_key}",
                entity_type="affordance_rule",
                attributes=rule_dict,
            )
            kg.add_relation(
                source_label=f"env_{source_id}",
                target_label=f"affordance_{sig_key}",
                relation_type="affords_rule",
                weight=float(rule_dict.get("confidence", 0.9)),
            )

        if state.avatar_feature is not None:
            state.learned_target_features.discard(state.avatar_feature)
            state.learned_obstacle_features.discard(state.avatar_feature)

        # Ensure environment entity reflects latest metadata without dumping transient state
        kg.add_entity(
            label=f"env_{source_id}",
            entity_type="environment",
            attributes={
                "source_id": source_id,
                "step_size": state.step_size,
                "step_count": state.step_count,
                "total_reward": state.total_reward,
                "avatar_feature": state.avatar_feature,
                **metadata,
            },
        )

        kg.save_to_disk(target_path)
        logger.info(
            "Saved KnowledgeGraph for source '%s' to %s (%d entities, %d relations)",
            source_id,
            target_path,
            kg.entity_count,
            kg.relation_count,
        )
        return target_path

    def load_knowledge(
        self: CognitiveBlackbox,
        path_or_dir: str | Path,
        source_id: str = "default",
    ) -> bool:
        """Load previously learned knowledge graph from disk into core blackbox.

        Restores verified domain invariants:
        - Calibrated action dynamics models (dr, dc, confidence)
        - Discovered obstacle/hazard features
        - Discovered target/goal features
        - Discovered traversable floor features
        - Inferred controllable avatar feature
        - Lattice step size
        - Abstract object affordance rules

        Args:
            path_or_dir: File path or directory containing saved knowledge graphs.
            source_id: Environment/source identifier.

        Returns:
            True if knowledge was found and loaded successfully, False otherwise.
        """
        p = Path(path_or_dir)
        if p.is_dir():
            target_path = p / f"{source_id}_knowledge_graph.json"
            if not target_path.exists():
                alt_path = p / f"{source_id}_kg.json"
                if alt_path.exists():
                    target_path = alt_path
                else:
                    return False
        else:
            target_path = p
            if not target_path.exists():
                return False

        try:
            loaded_kg = KnowledgeGraph.load_from_disk(target_path)
        except Exception as e:
            logger.warning("Failed to load KnowledgeGraph from %s: %s", target_path, e)
            return False

        self._knowledge_graphs[source_id] = loaded_kg
        state = self.get_state(source_id)

        # Clear episode-specific transient caches so fresh layouts are not contaminated
        state.explored_entity_positions.clear()
        state.explored_entity_ids.clear()
        state.delivered_positions.clear()
        state.step_count = 0
        state.total_reward = 0.0
        state.current_plan.clear()
        state.recent_action_history.clear()
        state.recent_action_data_history.clear()
        state.failed_trajectories.clear()
        self.spatial_planner.reset(is_retry=False)

        # Environment metadata
        env_ent = loaded_kg.get_entity(f"env_{source_id}")
        if env_ent:
            state.step_size = int(env_ent.attributes.get("step_size", state.step_size))
            if (
                "avatar_feature" in env_ent.attributes
                and env_ent.attributes["avatar_feature"] is not None
            ):
                state.avatar_feature = env_ent.attributes["avatar_feature"]

        # Extract entities and relations from KnowledgeGraph
        loaded_rules_count = 0
        rejected_rules: list[dict[str, Any]] = []
        for ent in loaded_kg._entities.values():
            if ent.entity_type == "motor_action":
                act_id = ent.attributes.get("action_id")
                if act_id is not None:
                    dr = int(ent.attributes.get("delta_r", 0))
                    dc = int(ent.attributes.get("delta_c", 0))
                    conf = float(ent.attributes.get("confidence", 0.8))
                    if abs(dr) <= 10 and abs(dc) <= 10:
                        state.action_models[int(act_id)] = ActionDynamicsModel(
                            action_id=int(act_id),
                            delta_r=dr,
                            delta_c=dc,
                            confidence=conf,
                            probes_tested=int(ent.attributes.get("probes_tested", 1)),
                        )
            elif ent.entity_type == "affordance_rule":
                attrs = ent.attributes if isinstance(ent.attributes, dict) else None
                sig_key = attrs.get("signature_key") if attrs is not None else None
                if not isinstance(sig_key, str) or not sig_key.strip():
                    rejected_rules.append(
                        {"entity_id": ent.id, "reason": "missing_or_invalid_signature_key"}
                    )
                    continue
                if attrs is not None:
                    allowed_keys = {
                        "signature_key",
                        "role",
                        "preferred_action",
                        "action_intent",
                        "outcomes",
                        "confidence",
                        "times_confirmed",
                    }
                    unknown_keys = set(attrs.keys()) - allowed_keys
                    if unknown_keys:
                        rejected_rules.append(
                            {
                                "entity_id": ent.id,
                                "signature_key": sig_key,
                                "reason": f"unexpected_fields:{sorted(unknown_keys)}",
                            }
                        )
                        continue
                    try:
                        rule = ObjectAffordanceRule.from_dict(attrs)
                    except (KeyError, TypeError, ValueError) as exc:
                        rejected_rules.append(
                            {
                                "entity_id": ent.id,
                                "signature_key": sig_key,
                                "reason": f"invalid_rule:{type(exc).__name__}:{exc}",
                            }
                        )
                        continue
                    if not math.isfinite(float(rule.confidence)) or not (
                        0.0 <= float(rule.confidence) <= 1.0
                    ):
                        rejected_rules.append(
                            {
                                "entity_id": ent.id,
                                "signature_key": sig_key,
                                "reason": "non_finite_or_out_of_range_confidence",
                            }
                        )
                        continue
                    state.learned_affordance_rules[sig_key] = rule
                    loaded_rules_count += 1

        # Extract obstacle, target, traversable, avatar from relations
        for rel in loaded_kg._relations.values():
            if rel.relation_type == "is_a":
                src_ent = loaded_kg._entities.get(rel.source_id)
                tgt_ent = loaded_kg._entities.get(rel.target_id)
                if src_ent and tgt_ent and "feature_id" in src_ent.attributes:
                    feat = src_ent.attributes["feature_id"]
                    if tgt_ent.label == "obstacle":
                        state.learned_obstacle_features.add(feat)
                    elif tgt_ent.label == "target":
                        state.learned_target_features.add(feat)
                    elif tgt_ent.label == "traversable":
                        state.learned_traversable_features.add(feat)
                    elif tgt_ent.label == "avatar":
                        state.avatar_feature = feat

        # Reconcile: obstacles can never be traversable, and avatar cannot be target or obstacle
        state.learned_traversable_features.difference_update(state.learned_obstacle_features)
        if state.avatar_feature is not None:
            state.learned_target_features.discard(state.avatar_feature)
            state.learned_obstacle_features.discard(state.avatar_feature)

        # Sanitize motor models against corrupted displacements
        for m in state.action_models.values():
            if abs(m.delta_r) > 10 or abs(m.delta_c) > 10:
                m.delta_r = 0
                m.delta_c = 0
                m.confidence = 0.3

        # Sync state to workspace and spatial planner
        self.sync_state_to_workspace(source_id)
        if hasattr(self.spatial_planner, "step_size"):
            self.spatial_planner.step_size = state.step_size

        self.last_load_report = {
            "source_id": source_id,
            "loaded_rules": loaded_rules_count,
            "rejected_rules": len(rejected_rules),
            "rejected_details": rejected_rules,
            "partial": len(rejected_rules) > 0,
        }
        if rejected_rules:
            logger.warning(
                "BlackboxPersistence.load_knowledge partial restore for source '%s': "
                "loaded=%d rejected=%d details=%s",
                source_id,
                loaded_rules_count,
                len(rejected_rules),
                rejected_rules,
            )

        logger.info(
            "Loaded KnowledgeGraph for source '%s' from %s: "
            "avatar=%s, %d action models, %d affordance rules (%d rejected), "
            "%d obstacles, %d targets, %d traversable",
            source_id,
            target_path,
            state.avatar_feature,
            len(state.action_models),
            loaded_rules_count,
            len(rejected_rules),
            len(state.learned_obstacle_features),
            len(state.learned_target_features),
            len(state.learned_traversable_features),
        )
        return True
