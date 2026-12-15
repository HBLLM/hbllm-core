"""Workspace hydration, transactional persistence, and bottom-up skill induction mixin."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from hbllm.hcir.bytecode import InstructionStream
from hbllm.hcir.graph import (
    ActionNode,
    BeliefNode,
    ConstraintNode,
    GoalNode,
    LearnedRuleNode,
    NodeLifecycle,
    SkillNode,
)
from hbllm.hcir.nodes import (
    compute_executable_skill_closure,
    skill_contract_signature,
    skill_revision,
)
from hbllm.hcir.planning.plan_composer import structural_context_key
from hbllm.hcir.planning.universal_types import (
    _MAX_FAILED_PREFIXES,
    _MAX_RULES,
    _MAX_SKILLS,
    ActionSchema,
    ExperienceRecord,
    GoalSpec,
    PlannedExecution,
    PlannedStep,
    SymbolicObservation,
    SymbolicTransitionRule,
    TransitionEdge,
    compile_symbolic_plan_to_stream,
    execute_instruction_stream_sync,
    execute_skill_stream_dispatches_sync,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import EpistemicModality, Provenance, SecurityLevel

logger = logging.getLogger(__name__)

_EXECUTABLE_SKILL_LIFECYCLES: frozenset[NodeLifecycle] = frozenset(
    {NodeLifecycle.ACTIVE, NodeLifecycle.VALIDATED}
)


def _skill_revision_key(sk: SkillNode) -> tuple[float, int, int]:
    return (
        float(sk.provenance.timestamp),
        skill_revision(sk),
        int(sk.invocation_count),
    )


def _prune_skill_stats(stats: Any, skill_id: str) -> None:
    if not isinstance(stats, dict):
        return
    for ck in list(stats):
        stats[ck].pop(skill_id, None)
        if not stats[ck]:
            stats.pop(ck, None)


if TYPE_CHECKING:
    from hbllm.hcir.planning.universal import UniversalSymbolicPlanner


class UniversalWorkspaceMixin:
    """Mixin supplying workspace hydration, transactional sync, and skill induction."""

    active_skill_id: str | None

    @staticmethod
    def _resolve_graph_workspace(workspace: Any | None) -> Any | None:
        if workspace is None:
            return None
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        return workspace.brain if isinstance(workspace, TieredWorkspace) else workspace

    @staticmethod
    def _failed_prefix_to_node(
        state_sig: bytes,
        seq: tuple[tuple[str | int, str], ...],
    ) -> ConstraintNode:
        digest = hashlib.blake2b(state_sig + repr(seq).encode("utf-8"), digest_size=8).hexdigest()
        return ConstraintNode(
            id=f"mem_fail_{digest}",
            name="failed_prefix_constraint",
            constraint_type="failed_prefix",
            target=state_sig.hex(),
            enforcement="HARD",
            properties={
                "state_hex": state_sig.hex(),
                "seq": [[aid, pkey] for aid, pkey in seq],
            },
            tags=["universal_memory", "failed_prefix"],
        )

    def _edge_to_belief_node(
        self: UniversalSymbolicPlanner,
        prev_sig: bytes,
        action_id: str | int,
        pkey: str,
        edge: TransitionEdge,
    ) -> BeliefNode:
        digest = hashlib.blake2b(
            prev_sig + f":{action_id}:{pkey}".encode(), digest_size=8
        ).hexdigest()
        rec = self.experience_ledger.get((prev_sig, action_id, pkey))
        return BeliefNode(
            id=f"mem_edge_{digest}",
            claim=f"transition:{prev_sig.hex()[:12]}:{action_id}->{edge.next_sig.hex()[:12]}",
            belief_type="episodic_transition",
            epistemic_confidence=0.95 if (edge.changed_count > 0 and not edge.is_failure) else 0.7,
            properties={
                "prev_hex": prev_sig.hex(),
                "action_id": action_id,
                "param_key": pkey,
                "params": self._param_registry.get(pkey),
                "next_hex": edge.next_sig.hex(),
                "changed_count": edge.changed_count,
                "is_failure": edge.is_failure,
                "is_success": edge.is_success,
                "attempts": rec.attempts if rec else 1,
                "noop_count": rec.noop_count if rec else 0,
                "mutation_count": rec.mutation_count if rec else 0,
                "fatal_count": rec.fatal_count if rec else (1 if edge.is_failure else 0),
                "success_count": rec.success_count if rec else (1 if edge.is_success else 0),
            },
            tags=["universal_memory", "episodic_transition"],
        )

    def to_transaction_operations(self: UniversalSymbolicPlanner) -> list[TransactionOperation]:
        """Serialize learned rules, skills, failed prefixes, and episodic edges into HCIR ops."""
        ops: list[TransactionOperation] = []
        for r in self.rules.values():
            rn = r.to_learned_rule_node()
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=rn.id, node_data=rn.model_dump()
                )
            )
        for s in self.consolidated_skills.values():
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=s.id, node_data=s.model_dump()
                )
            )
        for state_sig, seq in list(self.failed_prefixes)[-128:]:
            cn = self._failed_prefix_to_node(state_sig, seq)
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=cn.id, node_data=cn.model_dump()
                )
            )
        edge_items: list[tuple[bytes, str | int, str, TransitionEdge]] = [
            (p_sig, aid, pk, edge)
            for p_sig, out in self.transition_graph.items()
            for (aid, pk), edge in out.items()
        ]
        for p_sig, aid, pk, edge in edge_items[-64:]:
            bn = self._edge_to_belief_node(p_sig, aid, pk, edge)
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=bn.id, node_data=bn.model_dump()
                )
            )
        for ff in sorted(self._fatal_features):
            cn = ConstraintNode(
                id=f"mem_fatal_feat_{ff}",
                name="fatal_feature_constraint",
                constraint_type="fatal_feature",
                target=str(ff),
                enforcement="HARD",
                properties={"feature": int(ff)},
                tags=["universal_memory", "fatal_feature"],
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=cn.id, node_data=cn.model_dump()
                )
            )
        if (
            self._motion_vectors
            or self._metric_vectors
            or self._coupled_features
            or self._terminal_success_features
        ):
            kin_node = BeliefNode(
                id="mem_kinematic_priors",
                claim="Empirically calibrated domain-blind motion and affordance priors",
                belief_type="kinematic_priors",
                epistemic_confidence=0.95,
                properties={
                    "motion_vectors": [
                        [aid, pk, dr, dc] for (aid, pk), (dr, dc) in self._motion_vectors.items()
                    ],
                    "metric_vectors": [
                        [aid, pk, dx, dy] for (aid, pk), (dx, dy) in self._metric_vectors.items()
                    ],
                    "non_motion_actions": [[aid, pk] for aid, pk in self._non_motion_actions],
                    "coupled_features": sorted(self._coupled_features),
                    "terminal_success_features": sorted(self._terminal_success_features),
                    "fatal_shapes": [list(s) for s in sorted(self._fatal_shapes)],
                    "terminal_success_shapes": [
                        list(s) for s in sorted(self._terminal_success_shapes)
                    ],
                },
                tags=["universal_memory", "kinematic_priors"],
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=kin_node.id,
                    node_data=kin_node.model_dump(),
                )
            )
        if self._turn_kinematics.classes:
            turn_node = BeliefNode(
                id="mem_turn_kinematics",
                claim="Empirically calibrated turn-based grid kinematics and values",
                belief_type="turn_kinematic_model",
                epistemic_confidence=0.95,
                properties={"model": self._turn_kinematics.to_dict()},
                tags=["universal_memory", "turn_kinematic_model"],
            )
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=turn_node.id,
                    node_data=turn_node.model_dump(),
                )
            )
        if getattr(self, "_skill_context_stats", None):
            stats_payload = {
                ck: {sid: [float(ab[0]), float(ab[1])] for sid, ab in cmap.items()}
                for ck, cmap in self._skill_context_stats.items()
                if cmap
            }
            if stats_payload:
                ctx_node = BeliefNode(
                    id="mem_skill_context_stats",
                    claim="Empirical context-scoped skill Beta posteriors",
                    belief_type="skill_context_stats",
                    epistemic_confidence=0.95,
                    properties={"stats": stats_payload},
                    tags=["universal_memory", "skill_context_stats"],
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=ctx_node.id,
                        node_data=ctx_node.model_dump(),
                    )
                )
        return ops

    def _sync_to_workspace_checked(
        self: UniversalSymbolicPlanner,
        workspace: Any | None,
        *,
        rule: SymbolicTransitionRule | None = None,
        skill: SkillNode | None = None,
        constraint: ConstraintNode | None = None,
    ) -> tuple[bool, int]:
        """Persist state into HCIR and return ``(committed_or_clean, synced_count)``."""
        if workspace is None:
            return True, 0
        from hbllm.hcir.workspace import HCIRWorkspaceState
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        target_ws = self._resolve_graph_workspace(workspace)
        if not isinstance(target_ws, HCIRWorkspaceState):
            return False, 0
        ops: list[TransactionOperation] = []
        if skill is not None:
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=skill.id, node_data=skill.model_dump()
                )
            )
        elif rule is not None:
            rn = rule.to_learned_rule_node()
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE, node_id=rn.id, node_data=rn.model_dump()
                )
            )
        elif constraint is not None:
            ops.append(
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=constraint.id,
                    node_data=constraint.model_dump(),
                )
            )
        else:
            ops.extend(self.to_transaction_operations())
        if not ops:
            return True, 0
        eff_tenant = (
            getattr(workspace, "tenant_id", None)
            or getattr(target_ws, "tenant_id", None)
            or "default"
        )
        for op in ops:
            if isinstance(op.node_data, dict):
                scope_d = op.node_data.get("scope")
                if not isinstance(scope_d, dict):
                    scope_d = {}
                    op.node_data["scope"] = scope_d
                scope_d["tenant_id"] = eff_tenant
        ws_key = id(target_ws)
        dirty_ops: list[TransactionOperation] = []
        pending_versions: dict[str, str] = {}
        for op in ops:
            nid = str(op.node_id or "")
            ver_sig = hashlib.blake2b(
                json.dumps(op.node_data, sort_keys=True, separators=(",", ":"), default=str).encode(
                    "utf-8"
                ),
                digest_size=8,
            ).hexdigest()
            cached_sig = self._synced_op_versions.get((ws_key, nid))
            if cached_sig == ver_sig:
                cur_node = target_ws.get_node(nid) if nid else None
                if cur_node is not None:
                    cur_sig = hashlib.blake2b(
                        json.dumps(
                            cur_node.model_dump(),
                            sort_keys=True,
                            separators=(",", ":"),
                            default=str,
                        ).encode("utf-8"),
                        digest_size=8,
                    ).hexdigest()
                    if cur_sig == ver_sig:
                        continue
                self._synced_op_versions.pop((ws_key, nid), None)
            dirty_ops.append(op)
            pending_versions[nid] = ver_sig
        if not dirty_ops:
            return True, 0
        ops = dirty_ops
        grant = (
            getattr(workspace, "system_grant", None)
            if isinstance(workspace, TieredWorkspace)
            else None
        )
        res = target_ws.commit_operations(
            ops,
            author="universal_symbolic_planner",
            grant=grant,
            tenant_id=eff_tenant,
        )
        if getattr(res, "is_committed", False):
            for nid, ver_sig in pending_versions.items():
                self._synced_op_versions[(ws_key, nid)] = ver_sig
            if len(self._synced_op_versions) > 4096:
                self._synced_op_versions.clear()
            return True, len(ops)
        logger.warning(
            "UniversalSymbolicPlanner workspace commit rejected (status=%s)",
            getattr(res, "status", "rejected"),
        )
        return False, 0

    def sync_to_workspace(
        self: UniversalSymbolicPlanner,
        workspace: Any | None,
        *,
        rule: SymbolicTransitionRule | None = None,
        skill: SkillNode | None = None,
        constraint: ConstraintNode | None = None,
    ) -> int:
        """Persist induced rules, skills, and failure/transition memory atomically into HCIR."""
        _, synced_count = self._sync_to_workspace_checked(
            workspace, rule=rule, skill=skill, constraint=constraint
        )
        return synced_count

    def hydrate_from_workspace(self: UniversalSymbolicPlanner, workspace: Any | None) -> int:
        """Load seeded actions, rules, skills, goals, and episodic/belief memory from workspace."""
        if workspace is None:
            return 0
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        graphs: list[Any] = []
        if isinstance(workspace, TieredWorkspace):
            graphs.append(workspace.persistent.graph)
            graphs.append(workspace.brain.graph)
            graphs.append(workspace.working_state.graph)
            for fr in workspace.active_task_frames:
                graphs.append(fr.workspace.graph)
        elif getattr(workspace, "graph", None) is not None:
            graphs.append(workspace.graph)

        ws_tenant = getattr(workspace, "tenant_id", None)
        winning_nodes: dict[str, tuple[tuple[float, int, int], Any]] = {}
        for tier_rank, g in enumerate(graphs):
            for node in g.nodes.values():
                if ws_tenant:
                    scope = getattr(node, "scope", None)
                    if scope is not None:
                        sec = getattr(scope, "security_level", None)
                        is_sys = (
                            sec is not None
                            and str(getattr(sec, "value", sec)) == SecurityLevel.SYSTEM.value
                        )
                        node_tenant = getattr(scope, "tenant_id", None)
                        if not is_sys and node_tenant not in (None, ws_tenant, "default", "system"):
                            continue
                raw_rev = skill_revision(node) if isinstance(node, SkillNode) else 0
                prec = (float(node.provenance.timestamp), raw_rev, tier_rank)
                prev = winning_nodes.get(node.id)
                if prev is None or prec >= prev[0]:
                    winning_nodes[node.id] = (prec, node)

        hydrated = 0
        active_ws_skills: dict[str, SkillNode] = {}
        candidate_ws_skills: dict[str, SkillNode] = {}
        seen_ws_skill_ids: set[str] = set()
        archived_skill_ids: set[str] = set()
        stats = getattr(self, "_skill_context_stats", None)
        invalidated = self.invalidated_skills

        def _purge_skill_refs(skill_id: str) -> None:
            self.consolidated_skills.pop(skill_id, None)
            self.candidate_skills.pop(skill_id, None)
            invalidated.pop(skill_id, None)
            self._hydrated_skill_ids.discard(skill_id)
            _prune_skill_stats(stats, skill_id)
            self._plan_composer.remove_skill(skill_id)

        for _, node in winning_nodes.values():
            if node.lifecycle in (NodeLifecycle.ARCHIVED, NodeLifecycle.FORGOTTEN):
                if (
                    isinstance(node, SkillNode)
                    or node.id in self.consolidated_skills
                    or node.id in invalidated
                ):
                    archived_skill_ids.add(node.id)
                    _purge_skill_refs(node.id)
                if isinstance(node, LearnedRuleNode):
                    restored_arch = SymbolicTransitionRule.from_learned_rule_node(node)
                    if restored_arch is not None:
                        self.rules.pop(restored_arch.rule_id, None)
                    self.rules.pop(node.id, None)
                elif isinstance(node, GoalNode):
                    gs_arch = GoalSpec.from_goal_node(node)
                    if gs_arch is not None:
                        self.goals.pop(gs_arch.goal_id, None)
                    self.goals.pop(node.id, None)
                elif isinstance(node, ConstraintNode):
                    self.memory_constraints.pop(node.id, None)
                elif isinstance(node, BeliefNode):
                    self.memory_beliefs.pop(node.id, None)
                continue
            if isinstance(node, ActionNode):
                schema = ActionSchema.from_action_node(node)
                if schema.action_id not in self.action_schemas:
                    self.action_schemas[schema.action_id] = schema
                    hydrated += 1
            elif isinstance(node, LearnedRuleNode):
                restored = SymbolicTransitionRule.from_learned_rule_node(node)
                if restored is not None and restored.rule_id not in self.rules:
                    self.rules[restored.rule_id] = restored
                    hydrated += 1
            elif isinstance(node, SkillNode):
                seen_ws_skill_ids.add(node.id)
                if node.lifecycle in _EXECUTABLE_SKILL_LIFECYCLES:
                    prev_a = active_ws_skills.get(node.id)
                    if prev_a is None or _skill_revision_key(node) >= _skill_revision_key(prev_a):
                        active_ws_skills[node.id] = node
                else:
                    prev_c = candidate_ws_skills.get(node.id)
                    if prev_c is None or _skill_revision_key(node) >= _skill_revision_key(prev_c):
                        candidate_ws_skills[node.id] = node
                    self.consolidated_skills.pop(node.id, None)
                    invalidated.pop(node.id, None)
                    self._plan_composer.remove_skill(node.id)
                    archived_skill_ids.add(node.id)
            elif isinstance(node, GoalNode):
                gs = GoalSpec.from_goal_node(node)
                if gs is not None and gs.goal_id not in self.goals:
                    self.goals[gs.goal_id] = gs
                    hydrated += 1
            elif isinstance(node, ConstraintNode):
                if node.constraint_type == "failed_prefix":
                    props = node.properties or {}
                    s_hex = str(props.get("state_hex") or "")
                    raw_seq = props.get("seq") or ()
                    if s_hex and raw_seq:
                        seq = tuple((item[0], str(item[1])) for item in raw_seq if len(item) == 2)
                        if seq:
                            self.failed_prefixes.add((bytes.fromhex(s_hex), seq))
                            hydrated += 1
                elif node.constraint_type == "fatal_feature":
                    props = node.properties or {}
                    if "feature" in props:
                        self._fatal_features.add(int(props["feature"]))
                        hydrated += 1
                elif node.id not in self.memory_constraints:
                    self.memory_constraints[node.id] = node
                    hydrated += 1
            elif isinstance(node, BeliefNode):
                if node.belief_type == "episodic_transition":
                    hydrated += self._hydrate_episodic_belief(node)
                elif node.belief_type == "kinematic_priors":
                    props = node.properties or {}
                    for row in props.get("motion_vectors") or ():
                        if len(row) == 4:
                            self._motion_vectors[(row[0], str(row[1]))] = (
                                int(row[2]),
                                int(row[3]),
                            )
                    for row in props.get("metric_vectors") or ():
                        if len(row) == 4:
                            self._metric_vectors[(row[0], str(row[1]))] = (
                                float(row[2]),
                                float(row[3]),
                            )
                    for row in props.get("non_motion_actions") or ():
                        if len(row) == 2:
                            self._non_motion_actions.add((row[0], str(row[1])))
                    for f in props.get("coupled_features") or ():
                        self._coupled_features.add(int(f))
                    for f in props.get("terminal_success_features") or ():
                        self._terminal_success_features.add(int(f))
                    for row in props.get("fatal_shapes") or ():
                        if len(row) == 2:
                            self._fatal_shapes.add((int(row[0]), int(row[1])))
                    for row in props.get("terminal_success_shapes") or ():
                        if len(row) == 2:
                            self._terminal_success_shapes.add((int(row[0]), int(row[1])))
                    hydrated += 1
                elif node.belief_type == "turn_kinematic_model":
                    props = node.properties or {}
                    raw_model = props.get("model")
                    if isinstance(raw_model, Mapping):
                        self._turn_kinematics.merge_from_dict(raw_model)
                        hydrated += 1
                elif node.belief_type == "skill_context_stats":
                    props = node.properties or {}
                    raw_stats = props.get("stats")
                    if isinstance(raw_stats, Mapping):
                        for ck, cmap in raw_stats.items():
                            if not isinstance(cmap, Mapping):
                                continue
                            dst = self._skill_context_stats.setdefault(str(ck), {})
                            for sid, ab in cmap.items():
                                if isinstance(ab, (list, tuple)) and len(ab) == 2:
                                    dst[str(sid)] = (float(ab[0]), float(ab[1]))
                        hydrated += 1
                else:
                    if node.claim:
                        self.seeded_memories[node.id] = node.claim
                    if node.id not in self.memory_beliefs:
                        self.memory_beliefs[node.id] = node
                        hydrated += 1

        # Remove previously hydrated skills that vanished from authoritative workspace state,
        # while leaving explicitly local/uncommitted skills intact.
        for deleted_id in list(self._hydrated_skill_ids - seen_ws_skill_ids):
            archived_skill_ids.add(deleted_id)
            _purge_skill_refs(deleted_id)

        authoritative_pool: dict[str, SkillNode] = dict(self.consolidated_skills)
        reconciled_ids: set[str] = set()
        for sid, sk in active_ws_skills.items():
            existing = authoritative_pool.get(sid) or invalidated.get(sid)
            sk_rev = _skill_revision_key(sk)
            ex_rev = _skill_revision_key(existing) if existing is not None else (-1.0, -1, -1)
            contract_changed = (
                existing is not None
                and sid in self._hydrated_skill_ids
                and skill_contract_signature(sk) != skill_contract_signature(existing)
            )
            should_replace = (
                existing is None
                or sid in invalidated
                or sk_rev[:2] > ex_rev[:2]
                or (
                    sk_rev[:2] == ex_rev[:2]
                    and (contract_changed or sk.invocation_count > ex_rev[2])
                )
            )
            if should_replace:
                if existing is not None and skill_contract_signature(
                    sk
                ) != skill_contract_signature(existing):
                    self._plan_composer.remove_skill(sid)
                authoritative_pool[sid] = sk
                reconciled_ids.add(sid)
            elif existing is not None:
                authoritative_pool[sid] = existing
            self._hydrated_skill_ids.add(sid)
            self.candidate_skills.pop(sid, None)

        # Compute absolute transitive dependency closure across every hydration (stateless w.r.t.
        # transient removal flags) BEFORE _MAX_SKILLS cache eviction so evicted children do not
        # falsely break parents while missing/archived/demoted/incompatible children never resurrect.
        builtin_ids = self._plan_composer.builtin_micro_skill_ids() - archived_skill_ids
        closed_skills, broken_ids = compute_executable_skill_closure(
            authoritative_pool,
            builtin_ids=builtin_ids,
            archived_ids=archived_skill_ids,
        )
        for bid in broken_ids:
            invalidated[bid] = authoritative_pool[bid]
            self._plan_composer.remove_skill(bid)
            _prune_skill_stats(stats, bid)
        for vid in closed_skills:
            was_invalid = vid in invalidated
            invalidated.pop(vid, None)
            if vid in reconciled_ids or was_invalid:
                hydrated += 1
        if len(invalidated) > _MAX_SKILLS:
            kept_inv = sorted(
                invalidated.values(),
                key=lambda s: (_skill_revision_key(s), s.id),
                reverse=True,
            )[:_MAX_SKILLS]
            self.invalidated_skills = {s.id: s for s in kept_inv}

        # Enforce capacity bound on the closed executable projection (cache eviction only).
        merged_skills: dict[str, SkillNode] = dict(closed_skills)
        if len(merged_skills) > _MAX_SKILLS:
            protected = [
                s
                for s in merged_skills.values()
                if any(t in (s.tags or ()) for t in ("core_prior", "plugin_seed"))
            ]
            protected.sort(key=lambda s: (-s.success_rate, -s.invocation_count, s.id))
            unprotected = [
                s
                for s in merged_skills.values()
                if not any(t in (s.tags or ()) for t in ("core_prior", "plugin_seed"))
            ]
            unprotected.sort(key=lambda s: (-s.success_rate, -s.invocation_count, s.id))
            kept = (protected + unprotected)[:_MAX_SKILLS]
            kept_ids = {s.id for s in kept}
            evicted_ids = set(merged_skills) - kept_ids
            merged_skills = {s.id: s for s in kept}
            for ev_id in evicted_ids:
                _prune_skill_stats(stats, ev_id)
                self._plan_composer.remove_skill(ev_id)
        self.consolidated_skills = merged_skills

        for sid, sk in candidate_ws_skills.items():
            prev_cand = self.candidate_skills.get(sid)
            if prev_cand is None or _skill_revision_key(sk) >= _skill_revision_key(prev_cand):
                self.candidate_skills[sid] = sk
            self._hydrated_skill_ids.add(sid)
        if len(self.candidate_skills) > _MAX_SKILLS:
            kept_cand = sorted(
                self.candidate_skills.values(),
                key=lambda s: (_skill_revision_key(s), s.id),
                reverse=True,
            )[:_MAX_SKILLS]
            self.candidate_skills = {s.id: s for s in kept_cand}

        for sk in self.consolidated_skills.values():
            from_ws = sk.id in active_ws_skills
            if "plan_composite_skill" in (sk.tags or ()):
                self._plan_composer.hydrate_composite_skill(sk, force=from_ws)
            if "plan_subgoal_skill" in (sk.tags or ()):
                self._plan_composer.hydrate_subgoal_skill(sk, force=from_ws)
        self._plan_composer.reconcile_with_executable_skills(
            closed_skills, archived_ids=archived_skill_ids | broken_ids
        )

        return hydrated

    def _hydrate_episodic_belief(self: UniversalSymbolicPlanner, node: BeliefNode) -> int:
        props = node.properties or {}
        p_hex = str(props.get("prev_hex") or "")
        n_hex = str(props.get("next_hex") or "")
        if not p_hex or not n_hex or "action_id" not in props:
            return 0
        p_sig = bytes.fromhex(p_hex)
        n_sig = bytes.fromhex(n_hex)
        aid = props["action_id"]
        pkey = str(props.get("param_key") or "")
        prm = props.get("params")
        if pkey not in self._param_registry and isinstance(prm, Mapping):
            self._param_registry[pkey] = dict(prm)
        edge = TransitionEdge(
            next_sig=n_sig,
            changed_count=int(props.get("changed_count", 0)),
            is_failure=bool(props.get("is_failure", False)),
            is_success=bool(props.get("is_success", False)),
        )
        self.transition_graph.setdefault(p_sig, {})[(aid, pkey)] = edge
        exp_key = (p_sig, aid, pkey)
        if exp_key not in self.experience_ledger:
            self.experience_ledger[exp_key] = ExperienceRecord(
                attempts=int(props.get("attempts", 1)),
                noop_count=int(props.get("noop_count", 0)),
                mutation_count=int(props.get("mutation_count", 0)),
                fatal_count=int(props.get("fatal_count", 1 if edge.is_failure else 0)),
                success_count=int(props.get("success_count", 1 if edge.is_success else 0)),
            )
        return 1

    def _register_skill_node(
        self: UniversalSymbolicPlanner, skill: SkillNode, workspace: Any | None = None
    ) -> bool:
        existing = self.consolidated_skills.get(skill.id)
        evicted_id: str | None = None
        if existing is not None:
            new_alpha = existing.alpha_success + 1.0
            total = max(1e-6, new_alpha + existing.beta_failure)
            target = existing.model_copy(
                update={
                    "alpha_success": new_alpha,
                    "invocation_count": existing.invocation_count + 1,
                    "success_rate": max(0.0, min(1.0, new_alpha / total)),
                }
            )
        else:
            if len(self.consolidated_skills) >= _MAX_SKILLS:
                evictable = [
                    s
                    for s in self.consolidated_skills.values()
                    if not any(t in (s.tags or ()) for t in ("core_prior", "plugin_seed"))
                ]
                if not evictable:
                    logger.warning(
                        "Cannot register skill %s: _MAX_SKILLS (%d) saturated with protected skills",
                        skill.id,
                        _MAX_SKILLS,
                    )
                    return False
                weakest = min(evictable, key=lambda s: (s.success_rate, s.invocation_count))
                evicted_id = weakest.id
            target = skill

        if workspace is not None:
            ok, _ = self._sync_to_workspace_checked(workspace, skill=target)
            if not ok:
                return False

        if evicted_id is not None:
            self.consolidated_skills.pop(evicted_id, None)
            _prune_skill_stats(getattr(self, "_skill_context_stats", None), evicted_id)
            self._plan_composer.remove_skill(evicted_id)
        self.consolidated_skills[skill.id] = target
        return True

    def _resolve_atomic_skill_id(
        self: UniversalSymbolicPlanner, action_id: str | int
    ) -> str | None:
        """Find matching seeded atomic `SkillNode` ID for *action_id* to compose via CALL."""
        generic_atom: str | None = None
        for sk in self.consolidated_skills.values():
            if "atomic_action_seed" not in (sk.tags or ()):
                continue
            pre = sk.precondition_pattern if isinstance(sk.precondition_pattern, Mapping) else {}
            props = sk.properties if isinstance(sk.properties, Mapping) else {}
            sk_aid = pre.get("action_id", props.get("action_id"))
            if sk_aid == action_id:
                return sk.id
            if sk_aid is None and generic_atom is None:
                generic_atom = sk.id
        return generic_atom

    def _skill_context_beta_mean(
        self: UniversalSymbolicPlanner, ctx_key: str, skill: SkillNode
    ) -> float:
        """Return scenario-scoped empirical Beta mean combining context stats with global prior."""
        stats = getattr(self, "_skill_context_stats", {})
        c_alpha, c_beta = stats.get(ctx_key, {}).get(skill.id, (0.0, 0.0))
        a = max(0.0, float(skill.alpha_success)) + c_alpha
        b = max(0.0, float(skill.beta_failure)) + c_beta
        return a / max(1e-6, a + b)

    def _record_skill_context_outcome(
        self: UniversalSymbolicPlanner,
        ctx_key: str,
        skill_id: str,
        *,
        progressed: bool,
    ) -> None:
        if not ctx_key:
            return
        stats = getattr(self, "_skill_context_stats", None)
        if stats is None:
            stats = {}
            self._skill_context_stats = stats
        if ctx_key not in stats and len(stats) >= 512:
            stats.pop(next(iter(stats)), None)
        ctx_map = stats.setdefault(ctx_key, {})
        if skill_id not in ctx_map and len(ctx_map) >= _MAX_SKILLS:
            weakest_sid = min(ctx_map, key=lambda k: ctx_map[k][0] + ctx_map[k][1])
            ctx_map.pop(weakest_sid, None)
        a, b = ctx_map.get(skill_id, (0.0, 0.0))
        ctx_map[skill_id] = (a + 1.0, b) if progressed else (a, b + 1.0)

    def _compile_sequence_skill(
        self: UniversalSymbolicPlanner,
        *,
        skill_id: str,
        skill_name: str,
        description: str,
        seq: Sequence[tuple[str | int, dict[str, Any] | None, dict[str, Any]]],
        goal_id: str,
        alpha_init: float = 2.0,
        tags: Sequence[str] = ("discovered_multi_step",),
        entry_sig: str | None = None,
    ) -> SkillNode:
        steps = [
            PlannedStep(
                action_id=aid,
                params=dict(prm) if prm else None,
                rule_id=f"step_{aid}_{idx}",
                expected_effects=dict(eff),
            )
            for idx, (aid, prm, eff) in enumerate(seq)
        ]
        atom_ids = [self._resolve_atomic_skill_id(aid) for aid, _, _ in seq]
        stream = compile_symbolic_plan_to_stream(
            steps,
            goal_id=goal_id,
            author="bottom_up_induction",
            atomic_skill_ids=atom_ids,
        )
        first_pre = dict(seq[0][2]) if seq else {}
        composed_from = [aid_s for aid_s in atom_ids if aid_s is not None]
        merged_tags = list(
            dict.fromkeys([*tags, *(["compositional_skill"] if composed_from else [])])
        )
        props: dict[str, Any] = {
            "sequence": [
                {
                    "action_id": aid,
                    "params": dict(prm) if prm else None,
                    "preconditions": dict(pre),
                }
                for aid, prm, pre in seq
            ],
            "goal_id": goal_id,
        }
        if composed_from:
            props["composed_from"] = composed_from
        active_ctx = getattr(self, "_last_plan_ctx_key", "")
        if active_ctx:
            props["discovered_context"] = active_ctx
        if entry_sig:
            props["entry_sig"] = entry_sig
        return SkillNode(
            id=skill_id,
            skill_name=skill_name,
            description=description,
            parameters=[{"name": "?params", "type": "dict"}],
            precondition_pattern={
                "goal_id": goal_id,
                "action_id": seq[0][0],
                "step_count": len(seq),
            },
            postcondition_pattern={"intent": goal_id, "effects": first_pre},
            bytecode_stream=stream.model_dump(),
            alpha_success=alpha_init,
            beta_failure=1.0,
            success_rate=alpha_init / (alpha_init + 1.0),
            invocation_count=1,
            lifecycle=NodeLifecycle.ACTIVE,
            provenance=Provenance(created_by="bottom_up_induction"),
            properties=props,
            tags=merged_tags,
        )

    def _consolidate_library_motifs(
        self: UniversalSymbolicPlanner,
        skill: SkillNode,
        *,
        is_success: bool,
        workspace: Any | None = None,
    ) -> None:
        """Feed consolidated skill streams into `LibraryLearner` to extract reusable CALL motifs."""
        if not is_success or not skill.bytecode_stream:
            return
        learner = getattr(self, "_library_learner", None)
        if learner is None:
            from hbllm.hcir.skills.library_learner import LibraryLearner

            learner = LibraryLearner(min_mdl_gain=0.05)
            self._library_learner = learner
            for existing_sk in list(self.consolidated_skills.values()):
                if len(learner.wake_traces) >= 8:
                    break
                ex_tags = set(existing_sk.tags or ())
                if (
                    existing_sk.id == skill.id
                    or not existing_sk.bytecode_stream
                    or "atomic_action_seed" in ex_tags
                    or "library_learned_skill" in ex_tags
                ):
                    continue
                if not (
                    ex_tags
                    & {
                        "win_macro",
                        "discovered_chain",
                        "discovered_multi_step",
                        "compositional_skill",
                    }
                ):
                    continue
                try:
                    ex_stream = InstructionStream.model_validate(existing_sk.bytecode_stream)
                except Exception:
                    continue
                learner.record_stream(
                    ex_stream,
                    success=True,
                    domain="planning",
                    epistemic_modality=EpistemicModality.OBSERVED,
                )
        try:
            stream = InstructionStream.model_validate(skill.bytecode_stream)
        except Exception:
            return
        if len(learner.wake_traces) >= 16:
            learner.wake_traces.pop(0)
        learner.record_stream(
            stream,
            success=True,
            domain="planning",
            epistemic_modality=EpistemicModality.OBSERVED,
        )
        if len(learner.wake_traces) < 2:
            return
        from hbllm.hcir.workspace_tiers import TieredWorkspace

        tw = workspace if isinstance(workspace, TieredWorkspace) else None
        learner.sleep_consolidation(tw)
        for promoted in learner.promoted_skills.values():
            node = promoted.model_copy(
                update={
                    "tags": list(
                        dict.fromkeys(
                            [*(promoted.tags or ()), "library_learned_skill", "compositional_skill"]
                        )
                    )
                }
            )
            self._register_skill_node(node, workspace=workspace)

    def _matches_skill_scenario(
        self: UniversalSymbolicPlanner,
        skill: SkillNode,
        observation: SymbolicObservation,
        predicates: Mapping[str, bool],
    ) -> bool:
        """Check `skill.precondition_pattern` strictly against scenario predicates and facts."""
        pre = skill.precondition_pattern
        if not isinstance(pre, Mapping) or not pre:
            return True
        is_win_macro = "win_macro" in (skill.tags or ())
        goal_ids = {g.goal_id for g in observation.goals}
        for key, expected in pre.items():
            if key in ("goal_id", "action_id", "step_count", "symbolic_expr", "capabilities"):
                if key == "goal_id" and not is_win_macro and expected not in goal_ids:
                    return False
                continue
            if key in predicates:
                if bool(predicates[key]) != bool(expected):
                    return False
            elif key == "modality":
                if expected == "displacement" and not predicates.get("has_ego", False):
                    return False
                if expected == "spatial_effector" and 6 not in observation.resolved_action_ids():
                    return False
            elif key == "goal_kind":
                if expected not in goal_ids and observation.facts.get("goal_kind") != expected:
                    return False
            elif key in observation.facts:
                if observation.facts[key] != expected:
                    return False
            elif isinstance(expected, bool) and expected:
                return False
        return True

    def _plan_from_skills_impl(
        self: UniversalSymbolicPlanner,
        observation: SymbolicObservation,
        avail_set: set[str | int],
        *,
        predicates: Mapping[str, bool] | None = None,
        workspace: Any | None = None,
        services: Any | None = None,
        execute_in_vm: bool = True,
    ) -> PlannedExecution | None:
        if not self.consolidated_skills:
            return None
        preds = predicates or {}
        ctx_key = structural_context_key(preds) if preds else ""
        if ctx_key:
            self._last_plan_ctx_key = ctx_key
        state_sig = observation.resolved_signature()
        has_pg = (
            isinstance(observation.metadata, Mapping) and "perceptual_graph" in observation.metadata
        )
        ranked = sorted(
            self.consolidated_skills.values(),
            key=lambda s: (
                self._skill_context_beta_mean(ctx_key, s),
                s.alpha_success / max(1.0, s.alpha_success + s.beta_failure),
                len((s.properties or {}).get("composed_from") or ()),
                s.invocation_count,
            ),
            reverse=True,
        )
        for skill in ranked:
            if skill.lifecycle not in _EXECUTABLE_SKILL_LIFECYCLES:
                continue
            if skill.id in self.invalidated_skills:
                continue
            tags = set(skill.tags or ())
            if (
                "atomic_action_seed" in tags
                or "plan_composite_skill" in tags
                or "plan_subgoal_skill" in tags
            ):
                continue
            ctx_mean = self._skill_context_beta_mean(ctx_key, skill)
            if skill.alpha_success <= skill.beta_failure or ctx_mean < 0.50:
                continue
            if not self._matches_skill_scenario(skill, observation, preds):
                continue

            props = skill.properties if isinstance(skill.properties, Mapping) else {}
            seq = props.get("sequence")
            is_literal_seq = isinstance(seq, list) and len(seq) > 0
            if is_literal_seq:
                if has_pg and "win_macro" not in tags:
                    continue
                entry_sig = props.get("entry_sig")
                if has_pg and isinstance(entry_sig, str) and entry_sig != state_sig.hex():
                    continue
                assert isinstance(seq, list)
                step0 = seq[0]
                if not isinstance(step0, dict) or "action_id" not in step0:
                    continue
                aid0 = step0["action_id"]
                if aid0 not in avail_set:
                    continue
                pre0 = step0.get("preconditions")
                if isinstance(pre0, dict) and pre0:
                    if any(
                        k in observation.facts and observation.facts[k] != v
                        for k, v in pre0.items()
                    ):
                        continue
                prm0 = step0.get("params")
                nxt_pair = None
                if len(seq) >= 2 and isinstance(seq[1], dict) and "action_id" in seq[1]:
                    nxt_pair = (seq[1]["action_id"], seq[1].get("params"))
                if self.is_prefix_failed(
                    state_sig, aid0, prm0, next_step=nxt_pair
                ) or self._is_fatal_step(observation, aid0, prm0):
                    continue
                steps = [
                    PlannedStep(
                        action_id=s["action_id"],
                        params=dict(s["params"]) if isinstance(s.get("params"), dict) else None,
                        rule_id=str(skill.id),
                    )
                    for s in seq
                    if isinstance(s, dict) and s.get("action_id") in avail_set
                ]
                if not steps:
                    continue
                goal_label = str(props.get("goal_id") or skill.skill_name)
                atom_ids = [self._resolve_atomic_skill_id(st.action_id) for st in steps]
                stream = compile_symbolic_plan_to_stream(
                    steps, goal_id=goal_label, atomic_skill_ids=atom_ids
                )
                if execute_in_vm:
                    vm_out = execute_instruction_stream_sync(
                        stream, workspace=workspace, services=services
                    )
                    if vm_out is not None and "action_id" in vm_out:
                        steps[0].action_id = vm_out["action_id"]
            elif skill.bytecode_stream and execute_in_vm:
                # Only run bytecode skills with empirical in-context evidence (or learned motifs);
                # untried seeds are explored by the model-based planners, not fired blindly.
                has_ctx_evidence = ctx_key in self._skill_context_stats and (
                    skill.id in self._skill_context_stats[ctx_key]
                )
                if not has_ctx_evidence and "library_learned_skill" not in tags:
                    continue
                # Parameterized skills with unbound `?var` inputs cannot be dispatched safely
                if any(
                    isinstance(p, Mapping) and p.get("required") and p.get("default") is None
                    for p in (skill.parameters or [])
                ):
                    continue
                try:
                    stream = InstructionStream.model_validate(skill.bytecode_stream)
                except Exception:
                    continue
                dispatches, _ = execute_skill_stream_dispatches_sync(
                    stream,
                    workspace=workspace,
                    services=services,
                    initial_registers={"$r0": dict(observation.facts)},
                )
                steps = [
                    PlannedStep(
                        action_id=d["action_id"],
                        params=d["params"],
                        rule_id=str(skill.id),
                    )
                    for d in dispatches
                    if d.get("action_id") in avail_set
                    and not any(
                        isinstance(v, str) and v.startswith("?")
                        for v in (d["params"] or {}).values()
                    )
                ]
                if not steps or len(steps) != len(dispatches):
                    continue
                nxt_pair = (steps[1].action_id, steps[1].params) if len(steps) >= 2 else None
                if self.is_prefix_failed(
                    state_sig, steps[0].action_id, steps[0].params, next_step=nxt_pair
                ) or self._is_fatal_step(observation, steps[0].action_id, steps[0].params):
                    continue
                goal_label = str(props.get("goal_id") or skill.skill_name)
            else:
                continue

            self.active_skill_id = skill.id
            self._active_skill_ctx_key = ctx_key
            self.active_plan_queue = deque(steps[1:])
            return PlannedExecution(
                steps=steps,
                goal_id=goal_label,
                instruction_stream=stream,
                branch="consolidated_skill",
                source_skill_id=skill.id,
                confidence=float(ctx_mean),
            )
        return None

    def _induce_leaf_rule(
        self: UniversalSymbolicPlanner,
        prev_facts: Mapping[str, Any],
        action_id: str | int,
        params: Mapping[str, Any] | None,
        deltas: Mapping[str, tuple[Any, Any]],
        workspace: Any | None = None,
    ) -> SymbolicTransitionRule | None:
        if not deltas:
            return None
        effects = {k: new_v for k, (_, new_v) in deltas.items()}
        pre: dict[str, Any] = {
            k: old_v for k, (old_v, _) in deltas.items() if old_v != "__MISSING__"
        }
        if len(pre) < len(prev_facts):
            extras = {
                k: v
                for k, v in prev_facts.items()
                if k not in deltas and isinstance(v, (bool, int, str))
            }
            for ek in sorted(extras)[:2]:
                pre.setdefault(ek, extras[ek])
        p_dict = dict(params) if params else {}
        sig_payload = (
            f"{action_id}:{sorted(pre.items())}:{sorted(p_dict.items())}:{sorted(effects.keys())}"
        )
        rule_id = hashlib.blake2b(sig_payload.encode("utf-8"), digest_size=6).hexdigest()

        existing = self.rules.get(rule_id)
        if existing is not None:
            existing.occurrences += 1
            rule = existing
        else:
            if len(self.rules) >= _MAX_RULES:
                weakest_id = min(self.rules, key=lambda rid: self.rules[rid].confidence)
                self.rules.pop(weakest_id, None)
            rule = SymbolicTransitionRule(
                rule_id=rule_id,
                action_id=action_id,
                param_pattern=p_dict,
                preconditions=pre,
                effects=effects,
            )
            self.rules[rule_id] = rule

        if workspace is not None:
            self.sync_to_workspace(workspace, rule=rule)
        return rule

    def _record_skill_feedback(
        self: UniversalSymbolicPlanner,
        *,
        curr_sig: bytes,
        changed_count: int,
        is_failure: bool,
        is_success: bool,
        goal_improved: bool,
    ) -> None:
        if not self.active_skill_id:
            return
        skill = self.consolidated_skills.get(self.active_skill_id)
        skill_finished = (not self.active_plan_queue) or is_failure or is_success
        if skill_finished:
            self.active_skill_id = None
        if skill is None or not skill_finished:
            return
        new_alpha = skill.alpha_success
        new_beta = skill.beta_failure
        revisit_loop = self._state_visit_counts.get(curr_sig, 0) >= 2
        progressed = bool(is_success or (goal_improved and not is_failure))
        ctx_key = getattr(self, "_active_skill_ctx_key", "")
        if ctx_key:
            self._record_skill_context_outcome(ctx_key, skill.id, progressed=progressed)
            self._active_skill_ctx_key = ""
        if progressed:
            new_alpha += 1.0
        elif is_failure or revisit_loop or changed_count == 0:
            new_beta += 1.0
        total = max(1e-6, new_alpha + new_beta)
        self.consolidated_skills[skill.id] = skill.model_copy(
            update={
                "invocation_count": skill.invocation_count + 1,
                "alpha_success": new_alpha,
                "beta_failure": new_beta,
                "success_rate": max(0.0, min(1.0, new_alpha / total)),
            }
        )

    def _record_failed_prefixes(
        self: UniversalSymbolicPlanner,
        curr_sig: bytes,
        *,
        is_failure: bool,
        workspace: Any | None = None,
    ) -> None:
        n_traj = len(self.episode_trajectory)
        if n_traj < 1:
            return
        added: list[tuple[bytes, tuple[tuple[str | int, str], ...]]] = []
        if is_failure:
            for k in (1, 2, 3):
                if n_traj >= k:
                    sub = self.episode_trajectory[-k:]
                    seq = tuple((s[1], s[2]) for s in sub)
                    entry = (sub[0][0], seq)
                    if (
                        len(self.failed_prefixes) < _MAX_FAILED_PREFIXES
                        and entry not in self.failed_prefixes
                    ):
                        self.failed_prefixes.add(entry)
                        added.append(entry)
            if workspace is not None:
                for s_sig, seq in added:
                    self.sync_to_workspace(
                        workspace, constraint=self._failed_prefix_to_node(s_sig, seq)
                    )
            return
        if n_traj < 2:
            return
        lookback = max(0, n_traj - 7)
        for idx in range(lookback, n_traj - 1):
            if self.episode_trajectory[idx][0] == curr_sig:
                sub = self.episode_trajectory[idx:]
                if 2 <= len(sub) <= 4 and len(self.failed_prefixes) < _MAX_FAILED_PREFIXES:
                    self.failed_prefixes.add((sub[0][0], tuple((s[1], s[2]) for s in sub)))
                break

    def _discover_prerequisite_skill(
        self: UniversalSymbolicPlanner,
        *,
        action_id: str | int,
        params: Mapping[str, Any] | None,
        param_key: str,
        changed_count: int,
        is_success: bool,
        curr_facts_snapshot: Mapping[str, Any],
        workspace: Any | None = None,
    ) -> SkillNode | None:
        """Promote `A -> B` causal prerequisite chain when previously no-op `B` succeeds after `A`."""
        if (changed_count <= 0 and not is_success) or len(self.episode_trajectory) < 3:
            return None
        traj = self.episode_trajectory
        search_start = max(0, len(traj) - 12)
        noop_idx: int | None = None
        for idx in range(len(traj) - 2, search_start - 1, -1):
            if traj[idx][4] == 0 and traj[idx][1] == action_id and traj[idx][2] == param_key:
                noop_idx = idx
                break
        if noop_idx is None:
            return None

        enabler_step = None
        for idx in range(len(traj) - 2, noop_idx, -1):
            if traj[idx][4] > 0 and (traj[idx][1], traj[idx][2]) != (action_id, param_key):
                enabler_step = traj[idx]
                break
        if enabler_step is None:
            return None

        e_act, e_pkey, e_pre_facts = enabler_step[1], enabler_step[2], enabler_step[6]
        e_params = self._param_registry.get(e_pkey)
        b_params = dict(params) if params else None
        # Keep only compact scalar precondition keys
        pre_a = {k: v for k, v in e_pre_facts.items() if isinstance(v, (bool, int, str))}
        pre_b = {k: v for k, v in curr_facts_snapshot.items() if isinstance(v, (bool, int, str))}
        digest = hashlib.blake2b(
            f"{e_act}:{e_pkey}->{action_id}:{param_key}".encode(), digest_size=6
        ).hexdigest()
        skill = self._compile_sequence_skill(
            skill_id=f"skill_chain_{digest}",
            skill_name=f"prerequisite_{e_act}_then_{action_id}",
            description=f"Causal prerequisite chain: {e_act} unlocks {action_id}",
            seq=[(e_act, e_params, pre_a), (action_id, b_params, pre_b)],
            goal_id="causal_prerequisite",
            alpha_init=2.5,
            tags=("discovered_chain", "multi_step_skill"),
        )
        if self._register_skill_node(skill, workspace=workspace):
            self._consolidate_library_motifs(skill, is_success=is_success, workspace=workspace)
            return skill
        return None

    def _loop_erased_episode_trace(
        self: UniversalSymbolicPlanner, *, is_success: bool
    ) -> list[tuple[bytes, str | int, str, bytes, int, float, dict[str, Any]]]:
        """Extract an acyclic transition sequence anchored cleanly from start to win."""
        if not is_success:
            return [s for s in self.episode_trajectory[-8:] if s[4] > 0][-6:]
        clean: list[tuple[bytes, str | int, str, bytes, int, float, dict[str, Any]]] = []
        sig_to_pos: dict[bytes, int] = {}
        n_total = len(self.episode_trajectory)
        for idx, entry in enumerate(self.episode_trajectory):
            p_sig, _, _, c_sig, chg, _, _ = entry
            is_last = idx == n_total - 1
            if p_sig == c_sig and chg <= 0 and not is_last:
                continue
            if not is_last and c_sig in sig_to_pos:
                clean = clean[: sig_to_pos[c_sig]]
                sig_to_pos = {e[0]: i for i, e in enumerate(clean)}
                continue
            if p_sig in sig_to_pos:
                clean = clean[: sig_to_pos[p_sig]]
                sig_to_pos = {e[0]: i for i, e in enumerate(clean)}
            sig_to_pos[p_sig] = len(clean)
            clean.append(entry)
        return clean[-128:] if len(clean) > 128 else clean

    def _consolidate_trajectory_skill(
        self: UniversalSymbolicPlanner,
        *,
        is_success: bool,
        goal_improved: bool,
        workspace: Any | None = None,
    ) -> SkillNode | None:
        if not (is_success or goal_improved):
            return None
        if self._actuator_bounds and any(
            s[1] in self._actuator_bounds for s in self.episode_trajectory[-4:]
        ):
            return None
        effective = self._loop_erased_episode_trace(is_success=is_success)
        if len(effective) < 2:
            return None
        # Reject loop trajectories whose start and end state signatures collide unless terminal win
        if not is_success and effective[0][0] == effective[-1][3]:
            return None
        # Only consolidate progress macros when overall trajectory strictly reduced goal_distance
        if not is_success:
            g_start, g_end = effective[0][5], effective[-1][5]
            if not (g_end < g_start - 1e-6):
                return None
        entry_sig = effective[0][0].hex() if is_success else None
        seq = [
            (
                s_act,
                self._param_registry.get(s_pkey),
                {k: v for k, v in s_facts.items() if isinstance(v, (bool, int, str))},
            )
            for _, s_act, s_pkey, _, _, _, s_facts in effective
        ]
        digest = hashlib.blake2b(repr(seq).encode("utf-8"), digest_size=6).hexdigest()
        tag = "win_macro" if is_success else "progress_macro"
        skill = self._compile_sequence_skill(
            skill_id=f"skill_{tag}_{digest}",
            skill_name=f"{tag}_{len(seq)}steps",
            description=f"Bottom-up {len(seq)}-step {tag} consolidated from experience",
            seq=seq,
            goal_id=tag,
            alpha_init=3.0 if is_success else 2.0,
            tags=("discovered_multi_step", tag),
            entry_sig=entry_sig,
        )
        if self._register_skill_node(skill, workspace=workspace):
            self._consolidate_library_motifs(skill, is_success=is_success, workspace=workspace)
            return skill
        return None
