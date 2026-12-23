"""Cortical Grounding Bridge — Integrates SGE Grounding into the Cortical Epistemic Loop."""

from __future__ import annotations

import logging
import math
import time
import uuid
from collections.abc import Mapping, Sequence
from itertools import zip_longest
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

from hbllm.hcir.grounding.actions.gateway import ActionValidationGateway
from hbllm.hcir.grounding.actions.renderers import (
    ActionRenderer,
    DialogueRenderer,
    DiscreteDeviceRenderer,
    GuiRenderer,
    KinematicRenderer,
    NoOpRenderer,
)
from hbllm.hcir.grounding.bus.observation_bus import ObservationBus
from hbllm.hcir.grounding.bus.policies import ChannelPolicy
from hbllm.hcir.grounding.causal.schema import SchemaInducer
from hbllm.hcir.grounding.committer.committer import HCIRCommitter
from hbllm.hcir.grounding.concepts.concept_learner import ConceptAssignment, ConceptLearner
from hbllm.hcir.grounding.concepts.store import WorkingConceptStore
from hbllm.hcir.grounding.contracts.actions import (
    ActionExecutionRecord,
    ActionValidationResult,
    SymbolicActionIntent,
)
from hbllm.hcir.grounding.contracts.dialogue import DialogueInterpretationResult, GoalProposal
from hbllm.hcir.grounding.contracts.enums import (
    ActionLifecycleState,
    DecisionOutcome,
    ModalitySource,
    TrafficClass,
)
from hbllm.hcir.grounding.contracts.observation import ObservationEnvelope
from hbllm.hcir.grounding.contracts.references import (
    EntityCandidateRef,
    GroundedEntityRef,
    TrackletRef,
)
from hbllm.hcir.grounding.epistemics.evaluator import EpistemicEvaluator
from hbllm.hcir.grounding.features.feature_extractor import (
    FeatureExtractorRegistry,
    PerceptualFeatureVector,
)
from hbllm.hcir.grounding.predictive.assimilator import (
    GroundingSurpriseAlert,
    GroundingSurpriseAssimilator,
)
from hbllm.hcir.grounding.predictive.feedback import ActiveInferenceFeedback
from hbllm.hcir.grounding.predictive.predictor import (
    ForwardWorldPredictor,
)
from hbllm.hcir.grounding.relations.relation_learner import RelationLearner
from hbllm.hcir.grounding.tracking.tracker import ThreeTierEntityTracker
from hbllm.hcir.kernel.transaction_manager import TransactionManager
from hbllm.hcir.types import Scope
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world.causal.theory import HCIRSymbolicWorldTheory
from hbllm.hcir.world.grounding.entity_extraction import (
    apply_mission_role_priors,
    extract_entity_fields,
    promote_concept_role_binding,
)
from hbllm.hcir.world.grounding.state import CorticalGroundingState, _gen_id
from hbllm.hcir.world.percept import RetentionPolicy, apply_boundary_retention


@runtime_checkable
class _TraceResettable(Protocol):
    def reset_traces(self) -> None: ...


@runtime_checkable
class _RoleAdaptable(Protocol):
    def adapt_role(self, feature_id: str, role_name: str) -> tuple[float, ...] | None: ...


@runtime_checkable
class _PendingGoalHolder(Protocol):
    pending_epistemic_goals: list[Any]


@runtime_checkable
class _WorkingMemoryService(Protocol):
    working_memory: Any


@runtime_checkable
class _ActuatorFeatureProvider(Protocol):
    actuator_features: Any


if TYPE_CHECKING:
    from hbllm.hcir.kernel.services import KernelServices
    from hbllm.hcir.world.causal import HCIRSymbolicWorldTheory
    from hbllm.hcir.world.surprise_engine import SurpriseEngine

logger = logging.getLogger(__name__)


class CorticalGroundingBridge:
    """The authoritative bridge integrating SGE into the Cortical Epistemic Loop.

    Upholds Invariants 1, 3, 4, 7, and 8:
    1. SGE -> Cortical Perception: Converts sensory arrays into timestamped ObservationEnvelopes
       on the ObservationBus; tracks persistent candidate identities via ThreeTierEntityTracker.
    2. SGE -> Assimilation: Evaluates predictions vs observations via GroundingSurpriseAssimilator;
       modulates SurpriseEngine, degrades fragile causal schemas, and triggers epistemic goals.
    3. Cortical Motor -> ActionValidationGateway: Intercepts all proposed actions, enforces
       precondition & safety authorization, dispatches, and verifies real environmental outcomes.
    4. General Intelligence: Task-agnostic, LLM-independent, and transactionally governed.
    """

    FIELD_RETENTION = {
        "active_predictions": RetentionPolicy.EPISODE_LOCAL,
        "last_surprise_alerts": RetentionPolicy.EPISODE_LOCAL,
        "pending_epistemic_goals": RetentionPolicy.EPISODE_LOCAL,
    }

    def __init__(
        self,
        workspace: HCIRWorkspaceState | None = None,
        transaction_manager: TransactionManager | None = None,
        symbolic_theory: HCIRSymbolicWorldTheory | None = None,
        surprise_engine: SurpriseEngine | None = None,
        acceptance_threshold: float = 0.65,
        surprise_threshold: float = 0.35,
        services: KernelServices | None = None,
        perception_mode: str = "handcrafted",
        enable_fuzzy_grounding: bool = False,
    ) -> None:
        self.services = services
        self.perception_mode = perception_mode
        self.enable_fuzzy_grounding = bool(enable_fuzzy_grounding)
        self.workspace = (
            workspace
            or (services.workspace if services is not None else None)
            or HCIRWorkspaceState()
        )
        self.tx_manager = (
            transaction_manager
            or (services.transaction_manager if services is not None else None)
            or self.workspace.transaction_manager
        )
        self.symbolic_theory = symbolic_theory
        self.surprise_engine = surprise_engine

        # SGE Core Subsystems
        self.bus = ObservationBus()
        self.perception_channel = self.bus.register_channel(
            "cortical_perception",
            ChannelPolicy.default_for(TrafficClass.CLASS_HIGH_FREQ),
            TrafficClass.CLASS_HIGH_FREQ,
        )
        self.tracker = ThreeTierEntityTracker(spatial_distance_threshold=1.5)
        self.concept_store = WorkingConceptStore()
        self.concept_learner = ConceptLearner(
            concept_store=self.concept_store,
            assignment_threshold=0.32,
            split_dispersion_threshold=0.48,
            merge_distance_threshold=0.14,
            enable_fuzzy=self.enable_fuzzy_grounding,
        )
        self.feature_registry = FeatureExtractorRegistry.default(perception_mode=perception_mode)
        self.relation_learner = RelationLearner(
            proximity_threshold=3.0, enable_fuzzy=self.enable_fuzzy_grounding
        )
        self.evaluator = EpistemicEvaluator(acceptance_threshold=acceptance_threshold)
        self.committer = HCIRCommitter(self.tx_manager)
        self.schema_inducer = SchemaInducer()
        self.predictor = ForwardWorldPredictor()
        self.assimilator = GroundingSurpriseAssimilator(surprise_threshold=surprise_threshold)
        self.feedback = ActiveInferenceFeedback(schema_inducer=self.schema_inducer)
        self.gateway = ActionValidationGateway()
        self.renderer: ActionRenderer = KinematicRenderer()
        self.gui_renderer = GuiRenderer()
        self.dialogue_renderer = DialogueRenderer()
        self.noop_renderer = NoOpRenderer()
        self.discrete_renderer = DiscreteDeviceRenderer()

        self.state = CorticalGroundingState()
        self._committed_beliefs: dict[str, tuple[str, float]] = {}

    def boundary_retention(self, boundary: Any) -> None:
        """Apply boundary retention to grounding state on episode transitions."""
        apply_boundary_retention(self.state, boundary)
        self.state.last_role_priors.clear()
        self.state.dialogue_role_priors.clear()
        self.state.last_scene_sig = None
        self.state.episode_feature_memory.clear()
        self.state.cached_entity_features.clear()
        self.state.cached_entity_concepts.clear()
        self.state.cached_entity_priors.clear()
        self.state.cached_entity_multi_concepts.clear()
        self.state.last_fuzzy_relations.clear()
        self.state.committed_fuzzy_assertions.clear()
        self.state.adapted_role_pairs.clear()
        self.state.promoted_concept_ids.clear()
        self.state.last_entity_states.clear()
        self.relation_learner.reset()
        self.tracker.reset()
        self._committed_beliefs.clear()
        for ext in self.feature_registry.extractors:
            if isinstance(ext, _TraceResettable):
                ext.reset_traces()

    def on_boundary(self, boundary: Any) -> None:
        """Lifecycle boundary handler called by AutonomousEpistemicEngine."""
        self.boundary_retention(boundary)

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 1: SGE -> Cortical Perception
    # ─────────────────────────────────────────────────────────────────────────

    def process_perception(
        self,
        ctx: Any | None = None,
        extracted_entities: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Stage 1: Converts incoming observation into SGE envelope and updates entity tracking."""
        self.state.step_counter += 1
        now = time.time()
        step = self.state.step_counter

        # 1. Ingest into ObservationBus
        obs_id = f"obs_cortex_s{step}_{uuid.uuid4().hex[:6]}"
        envelope = ObservationEnvelope(
            observation_id=obs_id,
            source_modality=ModalitySource.VISION,
            source_channel_id="cortical_perception",
            traffic_class=TrafficClass.CLASS_HIGH_FREQ,
            sequence_number=step,
            wall_timestamp=now,
            monotonic_timestamp=time.monotonic(),
            payload_ref=f"hcir://cortex/grid/{step}",
            clock_domain="cortex_clock",
            metadata={"step": step, "entity_count": len(extracted_entities or [])},
        )
        self.perception_channel.ingest(envelope)

        # 2. Update Entity Tracking (Tracklet -> EntityCandidateRef)
        entity_states: dict[str, dict[str, Any]] = {}
        entities = extracted_entities or []

        # Find existing active candidates indexed by color for permutation-invariant O(1) lookup
        active_cands = self.tracker.get_active_candidates()
        cands_by_color: dict[int, list[Any]] = {}
        uncolored_cands: list[Any] = []
        for c in active_cands:
            c_col = c.properties.get("color")
            if c_col is None:
                uncolored_cands.append(c)
            else:
                cands_by_color.setdefault(int(c_col), []).append(c)
        matched_cand_ids: set[str] = set()

        for idx, ent in enumerate(entities):
            fields = extract_entity_fields(ent)
            ent_id = fields.ent_id
            pos = fields.pos
            sample_pos = fields.sample_pos
            color = fields.color
            bbox = fields.bbox
            role = fields.role
            ent_size = fields.ent_size

            # Determine stable tracklet ID (WP3: permutation-invariant association)
            prev_coords = None
            if ent_id:
                tracklet_id = TrackletRef(f"trk_{ent_id}")
            else:
                best_trk_id: str | None = None
                best_dist = float("inf")
                cand_pool = list(cands_by_color.get(int(color), ()))
                if uncolored_cands:
                    cand_pool.extend(uncolored_cands)
                for c in cand_pool:
                    cid = c.candidate_ref.id
                    if cid in matched_cand_ids:
                        continue
                    c_color = c.properties.get("color")
                    if c_color is not None and int(c_color) != int(color):
                        continue
                    if c.spatial_trajectory:
                        last_p = c.spatial_trajectory[-1]
                        dist = math.sqrt(
                            sum(
                                (float(a) - float(b)) ** 2
                                for a, b in zip_longest(pos, last_p, fillvalue=0.0)
                            )
                        )
                        if dist < best_dist and dist <= self.tracker._spatial_distance_threshold:
                            best_dist = dist
                            prev_coords = last_p
                            if c.associated_tracklet_ids:
                                best_trk_id = next(iter(c.associated_tracklet_ids))

                if best_trk_id is not None:
                    tracklet_id = TrackletRef(best_trk_id)
                else:
                    tracklet_id = TrackletRef(_gen_id(f"trk_{color}"))

            self.tracker.update_tracklet(
                tracklet_id,
                channel_id="cortical_perception",
                spatial_coords=pos,
                metadata={"color": color, "role": role, "bbox": bbox},
            )
            cand = self.tracker.auto_associate(
                tracklet_id,
                spatial_coords=pos,
                excluded_candidate_ids=matched_cand_ids,
            )
            matched_cand_ids.add(cand.id)
            cand_state = self.tracker.get_candidate(cand.id)
            if cand_state is not None:
                cand_state.properties["color"] = int(color)
                cand_state.properties["_last_step"] = step
            if (
                prev_coords is None
                and cand_state is not None
                and len(cand_state.spatial_trajectory) >= 2
            ):
                prev_coords = cand_state.spatial_trajectory[-2]
            vel = (
                tuple(float(a) - float(b) for a, b in zip_longest(pos, prev_coords, fillvalue=0.0))
                if prev_coords is not None
                else tuple(0.0 for _ in pos)
            )
            moved = bool(prev_coords is not None and any(v != 0.0 for v in vel))
            entity_states[cand.id] = {
                "ref": cand,
                "position": pos,
                "sample_pos": sample_pos or pos,
                "bbox": bbox,
                "color": color,
                "size": ent_size,
                "velocity": vel,
                "moved": moved,
                "role": role,
            }

        for prev_cand in active_cands:
            prev_cid = prev_cand.candidate_ref.id
            if prev_cid in matched_cand_ids:
                continue
            last_seen = int(prev_cand.properties.setdefault("_last_step", step))
            if (step - last_seen) >= 4:
                self.tracker.deactivate_candidate(prev_cid)
                self.state.cached_entity_features.pop(prev_cid, None)
                self.state.cached_entity_concepts.pop(prev_cid, None)
                self.state.cached_entity_priors.pop(prev_cid, None)
                self.state.cached_entity_multi_concepts.pop(prev_cid, None)

        if len(self.tracker._tracklets) > 256:
            self.tracker.prune_inactive(max_tracklets=256)

        scene_sig = tuple(
            tuple(int(round(float(c))) for c in st["position"])
            + (int(st["color"]), int(st["size"]))
            for _, st in sorted(entity_states.items())
        )
        if scene_sig == self.state.last_scene_sig and self.state.last_feature_vectors:
            merged_cached: dict[int, dict[str, float]] = {
                rc: dict(rp) for rc, rp in self.state.last_role_priors.items()
            }
            for rc, drp in self.state.dialogue_role_priors.items():
                dst = merged_cached.setdefault(rc, {})
                for k_r, v_r in drp.items():
                    if v_r > dst.get(k_r, 0.0):
                        dst[k_r] = v_r
            active_cands_cached = self.tracker.get_active_candidates()
            return {
                "sge_observation_id": obs_id,
                "sge_active_candidates": [c.candidate_ref.id for c in active_cands_cached],
                "sge_entity_states": entity_states,
                "sge_proposed_claims_count": 0,
                "sge_committed_claims_count": 0,
                "sge_feature_vectors_count": len(self.state.last_feature_vectors),
                "sge_role_priors": merged_cached,
                "sge_composite_matches": [],
                "sge_concept_assignments": [],
                "sge_fuzzy_relations": list(self.state.last_fuzzy_relations),
                "sge_concept_splits": 0,
                "sge_concept_merges": 0,
                "sge_outcome_verified": False,
            }
        self.state.last_scene_sig = scene_sig

        # 3. Dynamic Relation Induction (evaluate only dyads whose participants moved/changed)
        self.relation_learner.observe_entity_states(entity_states, timestamp=now)
        cand_pairs = self.relation_learner.last_changed_pairs
        if len(entity_states) > 12:
            moved_pairs = {
                pk
                for pk in cand_pairs
                if entity_states.get(pk[0], {}).get("moved", False)
                or entity_states.get(pk[1], {}).get("moved", False)
            }
            if step == 0 and not moved_pairs:
                moved_pairs = set(cand_pairs)

            def _pair_dist_sq(pk: tuple[str, str]) -> float:
                p0 = entity_states.get(pk[0], {}).get("position", ())
                p1 = entity_states.get(pk[1], {}).get("position", ())
                return sum(
                    (float(a) - float(b)) ** 2 for a, b in zip_longest(p0, p1, fillvalue=0.0)
                )

            max_pairs = 10 if step == 0 else 6
            if len(moved_pairs) > max_pairs:
                moved_pairs = set(
                    sorted(moved_pairs, key=lambda pk: (_pair_dist_sq(pk), pk))[:max_pairs]
                )
            cand_pairs = moved_pairs
        claims, ev_records = self.relation_learner.propose_claims(
            source_channel_id="cortical_perception",
            observation_id=obs_id,
            dependency_group=f"dep_cortex_s{step}",
            candidate_pairs=cand_pairs,
        )

        # 3b. Fuzzy Adaptive Relation Evaluation & Dual-Channel Commit (ADR 006 Phase F1)
        fuzzy_assertions_to_commit: list[Any] = []
        if self.enable_fuzzy_grounding:
            nav_diam = 10.0
            curr_grid_ctx = ctx.curr_grid if ctx is not None else None
            if isinstance(curr_grid_ctx, np.ndarray) and curr_grid_ctx.ndim >= 2:
                nav_diam = max(
                    1.0, math.hypot(float(curr_grid_ctx.shape[-2]), float(curr_grid_ctx.shape[-1]))
                )
            fuzzy_rel_summaries: list[dict[str, Any]] = []
            for pair_key in cand_pairs:
                history = self.relation_learner._dyad_histories.get(pair_key)
                latest_dyad = history.latest() if history is not None else None
                if latest_dyad is None:
                    continue
                sub_st = entity_states.get(pair_key[0], {})
                obj_st = entity_states.get(pair_key[1], {})
                if (
                    len(entity_states) > 12
                    and not sub_st.get("moved", False)
                    and not obj_st.get("moved", False)
                ):
                    continue
                sub_bb = sub_st.get("bbox")
                obj_bb = obj_st.get("bbox")
                sub_ext = (
                    math.hypot(float(sub_bb[2]), float(sub_bb[3]))
                    if sub_bb and len(sub_bb) >= 4
                    else math.sqrt(max(1.0, float(sub_st.get("size", 1))))
                )
                obj_ext = (
                    math.hypot(float(obj_bb[2]), float(obj_bb[3]))
                    if obj_bb and len(obj_bb) >= 4
                    else math.sqrt(max(1.0, float(obj_st.get("size", 1))))
                )
                f_rels = self.relation_learner.evaluate_fuzzy_relations(
                    latest_dyad,
                    history,
                    subject_extent=sub_ext,
                    object_extent=obj_ext,
                    navigable_diameter=nav_diam,
                    contextual_scope="manipulation",
                    snapshot_sequence=step,
                    evidence_refs=(obs_id,),
                )
                for fa in f_rels:
                    fuzzy_rel_summaries.append(
                        {
                            "subject": fa.subject_ref,
                            "target": fa.target_ref,
                            "semantics": fa.semantics,
                            "degree": round(float(fa.degree), 4),
                            "model_id": fa.model_id,
                            "model_version": fa.model_version,
                        }
                    )
                    f_key = f"{fa.subject_ref}:{fa.semantics}:{fa.target_ref}"
                    prev_fa = self.state.committed_fuzzy_assertions.get(f_key)
                    if (fa.degree >= 0.25 or prev_fa is not None) and (
                        prev_fa is None
                        or abs(float(fa.degree) - prev_fa[0]) >= 0.25
                        or fa.model_version != prev_fa[1]
                    ):
                        fuzzy_assertions_to_commit.append(fa)
                        self.state.committed_fuzzy_assertions[f_key] = (
                            float(fa.degree),
                            int(fa.model_version),
                        )
            self.state.last_fuzzy_relations = fuzzy_rel_summaries

        # 4. Epistemic Evaluation & Commit of Accepted Relations (bounded growth check)
        committed_claims: list[str] = []
        to_commit: list[tuple[Any, Any, Any]] = []
        ev_by_id = {e.evidence_id: e for e in ev_records}
        for claim in claims:
            # Match supporting evidence
            claim_ev = [ev_by_id[eid] for eid in claim.evidence_ids if eid in ev_by_id]
            decision, belief = self.evaluator.evaluate_claim(claim, claim_ev)
            if decision.outcome == DecisionOutcome.ACCEPT:
                b_key = f"{claim.subject_ref.id}:{claim.predicate_ref}:{claim.object_ref}"
                prev = self._committed_beliefs.get(b_key)
                if (
                    prev is not None
                    and prev[0] == claim.polarity.value
                    and abs(decision.posterior_belief - prev[1]) < 0.05
                ):
                    continue  # Bounded state growth: skip redundant transaction
                to_commit.append((decision, claim, belief))
                self._committed_beliefs[b_key] = (
                    claim.polarity.value,
                    decision.posterior_belief,
                )
                committed_claims.append(claim.claim_id)

        active_cands = self.tracker.get_active_candidates()

        # 5. Feature Extraction via FeatureExtractorRegistry with Unmoved Entity Caching
        if ctx is not None and ctx.curr_grid is not None:
            envelope.metadata["grid"] = ctx.curr_grid

        needs_extract_entities: list[dict[str, Any]] = []
        for cand_id, state in entity_states.items():
            if (
                state.get("moved", False)
                or cand_id not in self.state.cached_entity_features
                or cand_id not in self.state.cached_entity_concepts
            ):
                needs_extract_entities.append({"id": cand_id, **state})

        feature_vectors: list[PerceptualFeatureVector] = []
        if needs_extract_entities:
            envelope.metadata["entities"] = needs_extract_entities
            try:
                extracted = self.feature_registry.extract_all(envelope)
                for fv in extracted:
                    ent_id = fv.feature_metadata.get("entity_id")
                    if ent_id:
                        self.state.cached_entity_features[ent_id] = fv
            except Exception as exc:
                logger.debug("FeatureExtractorRegistry.extract_all failed: %s", exc)

        for cand_id in entity_states:
            cached_fv = self.state.cached_entity_features.get(cand_id)
            if cached_fv is not None:
                feature_vectors.append(cached_fv)

        # 6. Concept Learning & Role Prior Inference via ConceptLearner (active across all modes)
        concept_assignments: list[ConceptAssignment] = []
        feature_concept_ids: dict[int, str] = {}
        role_priors: dict[int, dict[str, float]] = {}
        infer_priors = self.enable_fuzzy_grounding or self.perception_mode in ("learned", "snn")
        for fv in feature_vectors:
            try:
                entity_id: str | None = fv.feature_metadata.get("entity_id")
                if not entity_id and active_cands:
                    entity_id = active_cands[0].candidate_ref.id

                is_unmoved_cached = bool(
                    entity_id
                    and not entity_states.get(entity_id, {}).get("moved", False)
                    and entity_id in self.state.cached_entity_concepts
                )
                if infer_priors and "raw_color" in fv.feature_metadata:
                    if (
                        is_unmoved_cached
                        and entity_id is not None
                        and entity_id in self.state.cached_entity_priors
                    ):
                        priors = self.state.cached_entity_priors[entity_id]
                    else:
                        if self.enable_fuzzy_grounding:
                            priors = self.concept_learner.infer_role_priors_fuzzy(
                                fv, graph=self.workspace.graph
                            )
                        else:
                            priors = self.concept_learner.infer_role_priors(
                                fv, max_distance=0.35, distance_scale=0.30
                            )
                        if entity_id:
                            self.state.cached_entity_priors[entity_id] = dict(priors)
                    if priors:
                        rc = int(fv.feature_metadata["raw_color"])
                        existing_rp = role_priors.setdefault(rc, {})
                        for r_name, r_conf in priors.items():
                            if r_conf > existing_rp.get(r_name, 0.0):
                                existing_rp[r_name] = r_conf

                if is_unmoved_cached and entity_id is not None:
                    assignment = self.state.cached_entity_concepts[entity_id]
                else:
                    if self.enable_fuzzy_grounding:
                        multi = self.concept_learner.learn_fuzzy(
                            fv, exemplar_entity_id=entity_id, snapshot_sequence=step
                        )
                        assignment = multi.primary_assignment
                        if entity_id:
                            self.state.cached_entity_multi_concepts[entity_id] = multi.memberships
                        for fa in multi.assertions:
                            f_key = f"{fa.subject_ref}:{fa.semantics}:*"
                            prev_fa = self.state.committed_fuzzy_assertions.get(f_key)
                            if (fa.degree >= 0.25 or prev_fa is not None) and (
                                prev_fa is None
                                or abs(float(fa.degree) - prev_fa[0]) >= 0.25
                                or fa.model_version != prev_fa[1]
                            ):
                                fuzzy_assertions_to_commit.append(fa)
                                self.state.committed_fuzzy_assertions[f_key] = (
                                    float(fa.degree),
                                    int(fa.model_version),
                                )
                    else:
                        assignment = self.concept_learner.learn(fv, exemplar_entity_id=entity_id)
                    if entity_id:
                        self.state.cached_entity_concepts[entity_id] = assignment

                concept_assignments.append(assignment)
                if "raw_color" in fv.feature_metadata:
                    rc_feat = int(fv.feature_metadata["raw_color"])
                    feature_concept_ids[rc_feat] = assignment.concept_ref.id
                    self.state.episode_feature_memory[rc_feat] = fv
            except Exception as exc:
                logger.debug("ConceptLearner.learn failed for %s: %s", fv.feature_id, exc)

        # Run concept maintenance (split/merge detection) periodically
        split_count = 0
        merge_count = 0
        if self.state.step_counter % 12 == 0 and self.state.step_counter > 0:
            try:
                splits, merges = self.concept_learner.maintain()
                split_count = len(splits)
                merge_count = len(merges)
                if split_count > 0 or merge_count > 0:
                    self.state.cached_entity_concepts.clear()
                    self.state.cached_entity_priors.clear()
            except Exception as exc:
                logger.debug("ConceptLearner.maintain failed: %s", exc)

        # Promote eligible concepts to authoritative HCIR state (WP3: grounded concept promotion)
        promoted_concepts: list[str] = []
        pending_promotions: list[tuple[Any, Any]] = []
        eff_scope = Scope(tenant_id=self.workspace.tenant_id or "default")
        for concept in self.concept_store.get_all():
            cid = concept.concept_ref.id
            if cid in self.state.promoted_concept_ids:
                continue
            if self.concept_store.lifecycle_manager.should_propose_promotion(concept):
                if self.workspace.graph.has_node(cid):
                    self.state.promoted_concept_ids.add(cid)
                    continue
                prop_id = f"prop_{cid}_{uuid.uuid4().hex[:6]}"
                proposal = self.concept_store.lifecycle_manager.create_promotion_proposal(
                    concept=concept,
                    proposal_id=prop_id,
                )
                pending_promotions.append((proposal, concept))
        non_empty_batches = (
            int(bool(to_commit))
            + int(bool(fuzzy_assertions_to_commit))
            + int(bool(pending_promotions))
        )
        if non_empty_batches >= 2:
            try:
                txs, committed_promos = self.committer.commit_perception_batch(
                    decisions=to_commit,
                    fuzzy_assertions=fuzzy_assertions_to_commit,
                    concept_promotions=pending_promotions,
                    scope=eff_scope,
                )
                if txs and all(t.is_committed for t in txs):
                    for concept in committed_promos:
                        cid = concept.concept_ref.id
                        promoted_concepts.append(cid)
                        self.state.promoted_concept_ids.add(cid)
            except Exception as exc:
                logger.debug("Failed to commit coalesced SGE batch: %s", exc)
        else:
            if to_commit:
                try:
                    self.committer.commit_decisions(to_commit, scope=eff_scope)
                except Exception as exc:
                    logger.debug("Failed to commit batch claims: %s", exc)
            if fuzzy_assertions_to_commit:
                try:
                    self.committer.commit_fuzzy_assertions(
                        fuzzy_assertions_to_commit,
                        scope=eff_scope,
                    )
                except Exception as exc:
                    logger.debug("Failed to commit batched fuzzy assertions: %s", exc)
            if pending_promotions:
                try:
                    txs = self.committer.commit_concept_promotions_batch(
                        pending_promotions, scope=eff_scope
                    )
                    if txs and all(t.is_committed for t in txs):
                        for _, concept in pending_promotions:
                            cid = concept.concept_ref.id
                            promoted_concepts.append(cid)
                            self.state.promoted_concept_ids.add(cid)
                except Exception as exc:
                    logger.debug("Failed to commit batched concept promotions: %s", exc)

        self.state.last_feature_vectors = feature_vectors
        self.state.last_concept_assignments = concept_assignments
        self.state.last_feature_concept_ids = feature_concept_ids

        has_composite = any(c.is_composite for c in self.concept_store.get_all_concepts())
        composite_matches: list[dict[str, Any]] = []
        if has_composite and self.state.episode_feature_memory:
            composite_matches = self.concept_learner.infer_composite_role_priors(
                self.state.episode_feature_memory
            )
            for match in composite_matches:
                bindings = match.get("part_feature_bindings", {})
                scores = match.get("part_role_scores", {})
                for part_role, rc_feat in bindings.items():
                    boost = float(scores.get(part_role, 0.0))
                    if boost > 0.0:
                        existing_rp = role_priors.setdefault(int(rc_feat), {})
                        if boost > existing_rp.get(part_role, 0.0):
                            existing_rp[part_role] = boost

        self.state.last_role_priors = {rc: dict(rp) for rc, rp in role_priors.items()}
        for rc, drp in self.state.dialogue_role_priors.items():
            dst = role_priors.setdefault(rc, {})
            for k_r, v_r in drp.items():
                if v_r > dst.get(k_r, 0.0):
                    dst[k_r] = v_r

        # 7. Post-Action Outcome Verification (from previous cycle)
        outcome_verified = False
        if self.state.last_execution_record is not None and entity_states:
            try:
                verified = self.verify_post_action_outcome(entity_states)
                outcome_verified = verified is not None and verified.outcome_verified
            except Exception as exc:
                logger.debug("Post-action outcome verification failed: %s", exc)

        return {
            "sge_observation_id": obs_id,
            "sge_active_candidates": [c.candidate_ref.id for c in active_cands],
            "sge_entity_states": entity_states,
            "sge_proposed_claims_count": len(claims),
            "sge_committed_claims_count": len(committed_claims),
            "sge_feature_vectors_count": len(feature_vectors),
            "sge_role_priors": role_priors,
            "sge_composite_matches": composite_matches,
            "sge_concept_assignments": [
                {
                    "concept_id": a.concept_ref.id,
                    "distance": a.distance,
                    "is_new": a.is_new_concept,
                }
                for a in concept_assignments
            ],
            "sge_fuzzy_relations": list(self.state.last_fuzzy_relations),
            "sge_concept_splits": split_count,
            "sge_concept_merges": merge_count,
            "sge_outcome_verified": outcome_verified,
        }

    def sync_theory_roles(
        self,
        theory: Any,
        hazard_features: set[int] | frozenset[int] | None = None,
    ) -> int:
        """Bind empirically discovered causal roles onto pure GroundedConcepts and adapt weights."""
        if theory is None and not hazard_features:
            return 0
        haz_set = set(hazard_features or ())
        if theory is not None:
            haz_set |= set(theory.lethal_features)

        candidate_fvs: list[PerceptualFeatureVector] = list(self.state.last_feature_vectors)
        seen_raw_feats = {
            int(fv.feature_metadata["raw_color"])
            for fv in candidate_fvs
            if "raw_color" in fv.feature_metadata
        }
        for rc, mem_fv in self.state.episode_feature_memory.items():
            if rc not in seen_raw_feats:
                candidate_fvs.append(mem_fv)

        if not candidate_fvs:
            return 0

        bound = 0
        newly_bound = False
        adapted_any = False
        seen_pairs: set[tuple[int, str]] = set()
        role_to_concept_id: dict[str, str] = {}
        actuator_feats: set[int] = set()
        affinity_barriers: set[int] = set()
        if isinstance(theory, HCIRSymbolicWorldTheory):
            act_set = (
                theory.actuator_features if isinstance(theory, _ActuatorFeatureProvider) else ()
            )
            actuator_feats = {int(f) for f in act_set if isinstance(f, int)} | {
                int(f) for f in theory.tool_barrier_affinities if isinstance(f, int)
            }
            for b_set in theory.tool_barrier_affinities.values():
                affinity_barriers |= {int(b) for b in b_set if isinstance(b, int)}
        for fv in candidate_fvs:
            entity_id = fv.feature_metadata.get("entity_id")
            raw_color = fv.feature_metadata.get("raw_color")
            if raw_color is None:
                continue
            feat = int(raw_color)
            cid = self.state.last_feature_concept_ids.get(feat)
            roles: list[str] = []
            if feat in haz_set:
                roles.append("hazard")
            if theory is not None:
                if feat in theory.goal_features:
                    roles.append("goal")
                if feat in actuator_feats:
                    roles.append("actuator")
                if feat in affinity_barriers and feat not in haz_set:
                    roles.append("barrier")
            for r_name in roles:
                if (feat, r_name) in seen_pairs:
                    continue
                seen_pairs.add((feat, r_name))
                refreshed_fv = fv
                pair_key = (feat, r_name)
                if (
                    self.perception_mode in ("learned", "snn")
                    and pair_key not in self.state.adapted_role_pairs
                ):
                    self.state.adapted_role_pairs.add(pair_key)
                    for ext in self.feature_registry.extractors:
                        if isinstance(ext, _RoleAdaptable):
                            adapted = ext.adapt_role(fv.feature_id, r_name)
                            if isinstance(adapted, tuple) and adapted:
                                adapted_any = True
                                refreshed_fv = PerceptualFeatureVector(
                                    feature_id=fv.feature_id,
                                    observation_id=fv.observation_id,
                                    modality=fv.modality,
                                    channel_id=fv.channel_id,
                                    embedding=adapted,
                                    spatial_extent=fv.spatial_extent,
                                    semantic_labels=fv.semantic_labels,
                                    feature_metadata=fv.feature_metadata,
                                    provenance_hash=fv.provenance_hash,
                                    timestamp=fv.timestamp,
                                )
                                break
                role_tag = f"role:{r_name}"
                prior_role_cids = {
                    c.concept_ref.id
                    for c in self.concept_store.get_all_concepts()
                    if role_tag in c.affordances
                }
                target_promoted_c = None
                pure_concept = self.concept_learner.bind_role_pure(
                    cid,
                    refreshed_fv,
                    r_name,
                    exemplar_entity_id=str(entity_id) if entity_id else None,
                    confidence=1.0,
                )
                if pure_concept is not None:
                    if pure_concept.concept_ref.id not in prior_role_cids:
                        newly_bound = True
                    self.state.last_feature_concept_ids[feat] = pure_concept.concept_ref.id
                    cid = pure_concept.concept_ref.id
                    role_to_concept_id[r_name] = cid
                    bound += 1
                    target_promoted_c = pure_concept
                elif entity_id:
                    bound_concept = self.concept_learner.bind_role_to_exemplar(
                        str(entity_id), r_name
                    )
                    if bound_concept is not None:
                        if bound_concept.concept_ref.id not in prior_role_cids:
                            newly_bound = True
                        role_to_concept_id[r_name] = bound_concept.concept_ref.id
                        bound += 1
                        target_promoted_c = bound_concept

                if (
                    self.enable_fuzzy_grounding
                    and target_promoted_c is not None
                    and target_promoted_c.feature_distributions
                ):
                    promote_concept_role_binding(
                        concept=target_promoted_c,
                        role_name=r_name,
                        role_tag=role_tag,
                        concept_store=self.concept_store,
                        workspace=self.workspace,
                        committer=self.committer,
                        promoted_concept_ids=self.state.promoted_concept_ids,
                    )
        if "cargo" in role_to_concept_id and "receptacle" in role_to_concept_id:
            self.concept_learner.induce_composite_concept(
                parts={
                    "cargo": role_to_concept_id["cargo"],
                    "receptacle": role_to_concept_id["receptacle"],
                },
                relation_name="docks_into",
                composite_role="push_docking_system",
            )
        if "actuator" in role_to_concept_id and "barrier" in role_to_concept_id:
            self.concept_learner.induce_composite_concept(
                parts={
                    "actuator": role_to_concept_id["actuator"],
                    "barrier": role_to_concept_id["barrier"],
                },
                relation_name="unlocks_barrier",
                composite_role="lock_mechanism_system",
            )
        if newly_bound:
            self.state.cached_entity_priors.clear()
            self.state.cached_entity_concepts.clear()
        if adapted_any:
            self.state.cached_entity_features.clear()
        return bound

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 2: SGE -> Assimilation & Surprise Induction
    # ─────────────────────────────────────────────────────────────────────────

    def process_assimilation(
        self,
        ctx: Any | None = None,
        current_entity_states: dict[str, dict[str, Any]] | None = None,
        terminal: Any = None,
    ) -> dict[str, Any]:
        """Stage 2: Compares forward predictions with actual observations to detect surprise."""
        alerts: list[GroundingSurpriseAlert] = []
        epistemic_goals: list[GoalProposal] = []
        surprise_score = 0.0

        entity_states = current_entity_states or {}
        # If previous predictions exist, assimilate surprise
        if self.state.active_predictions:
            alerts = self.assimilator.evaluate_observation(
                predicted_states=self.state.active_predictions,
                observed_entities=entity_states,
            )
            self.state.last_surprise_alerts = alerts

            for alert in alerts:
                surprise_score = max(surprise_score, alert.surprise_score)
                # Active inference feedback degrades fragile schemas & emits curiosity goals
                goal = self.feedback.process_surprise_alert(alert)
                if goal is not None:
                    epistemic_goals.append(goal)
                    self.state.pending_epistemic_goals.append(goal)

                # Feed surprise into cortical SurpriseEngine unconditionally (WP3: connected surprise path)
                if self.surprise_engine is not None:
                    try:
                        self.surprise_engine.ingest_external_prediction_error(
                            score=alert.surprise_score,
                            source="grounding",
                            is_surprising=alert.surprise_score
                            >= self.assimilator._surprise_threshold,
                        )
                    except Exception as exc:
                        logger.debug(
                            "SurpriseEngine ingest_external_prediction_error failed: %s", exc
                        )

        # Route epistemic curiosity goals into PrefrontalWorkingMemory if available
        if epistemic_goals and isinstance(self.services, _WorkingMemoryService):
            wm = self.services.working_memory
            if isinstance(wm, _PendingGoalHolder):
                wm.pending_epistemic_goals.extend(epistemic_goals)

        # Clear predictions once assimilated
        self.state.active_predictions.clear()

        return {
            "sge_surprise_alerts": len(alerts),
            "sge_max_surprise": surprise_score,
            "sge_epistemic_goals": [g.goal_intent for g in epistemic_goals],
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 3: Cortical Motor -> ActionValidationGateway
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _finite_coords(raw: Any, min_len: int = 2) -> tuple[float, ...] | None:
        """Return tuple of finite floats when *raw* is a valid coordinate sequence."""
        if not isinstance(raw, (tuple, list)) or len(raw) < min_len:
            return None
        coords: list[float] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                return None
            val = float(item)
            if not math.isfinite(val):
                return None
            coords.append(val)
        return tuple(coords)

    def process_motor(
        self,
        ctx: Any | None = None,
        proposed_action: Any = None,
        action_data: dict[str, Any] | None = None,
        world_state: dict[str, Any] | None = None,
        *,
        tenant_id: str = "",
        principal_id: str = "",
        action_context: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Stage 3: Validates proposed cortical action through ActionValidationGateway."""
        del ctx
        if proposed_action is None:
            return None, None

        act_type = str(proposed_action).strip()
        if not act_type:
            return None, None

        params = dict(action_data or {})
        act_ctx = dict(action_context or {})
        target_id = params.get("target_id")
        eff_tenant = str(
            tenant_id
            or act_ctx.get("tenant_id")
            or (world_state or {}).get("tenant_id")
            or self.workspace.tenant_id
            or "default"
        )
        eff_principal = str(
            principal_id
            or act_ctx.get("principal_id")
            or (world_state or {}).get("principal_id")
            or ""
        )

        effective_world_state = dict(world_state or {})
        if "tracked_entities" not in effective_world_state:
            active_cands = self.tracker.get_active_candidates()
            tracked: dict[str, Any] = {}
            for c in active_cands:
                pos = (
                    self._finite_coords(c.spatial_trajectory[-1]) if c.spatial_trajectory else None
                )
                raw_conf = (
                    c.properties.get("confidence") if isinstance(c.properties, dict) else None
                )
                if (
                    raw_conf is not None
                    and not isinstance(raw_conf, bool)
                    and isinstance(raw_conf, (int, float))
                    and math.isfinite(float(raw_conf))
                ):
                    conf = float(raw_conf)
                elif c.spatial_trajectory:
                    conf = min(0.95, 0.55 + 0.1 * len(c.spatial_trajectory))
                else:
                    conf = 0.5
                info: dict[str, Any] = {"confidence": conf, "position": pos}
                if isinstance(c.properties, dict):
                    if "bbox" in c.properties:
                        info["bbox"] = c.properties["bbox"]
                    if "element_bbox" in c.properties:
                        info["element_bbox"] = c.properties["element_bbox"]
                tracked[c.candidate_ref.id] = info
                if c.grounded_entity_ref:
                    tracked[c.grounded_entity_ref.id] = info
                for trk_id in c.associated_tracklet_ids:
                    tracked[trk_id] = info
                    if trk_id.startswith("trk_"):
                        raw_id = trk_id[4:]
                        tracked[raw_id] = info
                        if not raw_id.startswith("e_"):
                            tracked[f"e_{raw_id}"] = info
            observed_device_id = str(act_ctx.get("observed_device_id") or "").strip()
            if act_ctx.get("discrete_action_declared") and observed_device_id:
                dev_key = f"e_device_{observed_device_id}"
                if dev_key not in tracked:
                    tracked[dev_key] = {
                        "confidence": 1.0,
                        "position": None,
                        "device_bound": True,
                    }
            effective_world_state["tracked_entities"] = tracked

        def _reject_without_intent(reasons: list[str]) -> tuple[None, dict[str, Any]]:
            self.state.rejected_actions_count += 1
            self.state.last_dispatched_intent = None
            self.state.last_execution_record = ActionExecutionRecord(
                intent_id=f"intent_rejected_{self.state.step_counter}_{uuid.uuid4().hex[:4]}",
                payload_id="payload_rejected",
                state=ActionLifecycleState.FAILED,
                dispatched_at=time.time(),
                error_message="; ".join(reasons),
            )
            logger.warning(
                "Action %s rejected before dispatch: %s",
                act_type,
                reasons,
            )
            return None, {
                "action_rejected_by_gateway": True,
                "rejection_reasons": list(reasons),
            }

        if not target_id:
            if act_ctx.get("discrete_action_declared"):
                observed_device_id = str(act_ctx.get("observed_device_id") or "").strip()
                dev_key = f"e_device_{observed_device_id}" if observed_device_id else ""
                if dev_key and dev_key in effective_world_state["tracked_entities"]:
                    target_id = dev_key
            if not target_id:
                return _reject_without_intent(
                    [f"Target entity required for action '{act_type}' (MM-022)"]
                )

        target_id_str = str(target_id)
        if target_id_str.startswith("ecand_"):
            target_ref: EntityCandidateRef | GroundedEntityRef = EntityCandidateRef(target_id_str)
        elif target_id_str.startswith("e_"):
            target_ref = GroundedEntityRef(target_id_str)
        else:
            target_ref = GroundedEntityRef(f"e_{target_id_str}")

        # Alias only when the underlying target_id is genuinely present in tracked_entities.
        if (
            target_ref.id not in effective_world_state["tracked_entities"]
            and target_id_str in effective_world_state["tracked_entities"]
        ):
            effective_world_state["tracked_entities"][target_ref.id] = effective_world_state[
                "tracked_entities"
            ][target_id_str]

        intent_context: dict[str, Any] = {
            **act_ctx,
            "step": self.state.step_counter,
            "tenant_id": eff_tenant,
            "principal_id": eff_principal,
        }
        intent = SymbolicActionIntent(
            intent_id=f"intent_act_{self.state.step_counter}_{uuid.uuid4().hex[:4]}",
            action_type=act_type,
            target_ref=target_ref,
            parameters=params,
            preconditions=tuple(params.get("preconditions", ())),
            expected_outcomes=tuple(params.get("expected_outcomes", ())),
            context=intent_context,
        )

        def _reject_motor(
            reasons: list[str], *, payload_id: str = "payload_rejected"
        ) -> tuple[None, dict[str, Any]]:
            self.state.rejected_actions_count += 1
            self.state.last_dispatched_intent = None
            self.state.last_execution_record = ActionExecutionRecord(
                intent_id=intent.intent_id,
                payload_id=payload_id,
                state=ActionLifecycleState.FAILED,
                dispatched_at=time.time(),
                error_message="; ".join(reasons),
            )
            logger.warning(
                "Action %s rejected by ActionValidationGateway: %s",
                act_type,
                reasons,
            )
            return None, {
                "action_rejected_by_gateway": True,
                "rejection_reasons": list(reasons),
            }

        renderer: ActionRenderer | None = None
        for candidate_renderer in (
            self.noop_renderer,
            self.renderer,
            self.gui_renderer,
            self.dialogue_renderer,
            self.discrete_renderer,
        ):
            if candidate_renderer.can_render(intent):
                renderer = candidate_renderer
                break

        if renderer is None:
            return _reject_motor(
                [f"Unsupported action_type '{act_type}': no authorized renderer available"]
            )

        render_ctx: dict[str, Any] = {"speed": params.get("speed", 1.0)}
        target_info = effective_world_state["tracked_entities"].get(target_ref.id) or {}
        if renderer is self.renderer:
            resolved_target = (
                self._finite_coords(params.get("target_position"))
                or self._finite_coords(params.get("target_coordinates"))
                or self._finite_coords(target_info.get("position"))
            )
            if resolved_target is not None:
                render_ctx["target_position"] = resolved_target
            resolved_curr = (
                self._finite_coords(params.get("current_position"))
                or self._finite_coords(effective_world_state.get("device_position"))
                or self._finite_coords(
                    (effective_world_state["tracked_entities"].get("e_avatar") or {}).get(
                        "position"
                    )
                )
            )
            if resolved_curr is not None:
                render_ctx["current_position"] = resolved_curr
        elif renderer is self.gui_renderer:
            resolved_bbox = (
                self._finite_coords(params.get("element_bbox"), 4)
                or self._finite_coords(target_info.get("element_bbox"), 4)
                or self._finite_coords(target_info.get("bbox"), 4)
            )
            if resolved_bbox is not None and resolved_bbox[2] > 0.0 and resolved_bbox[3] > 0.0:
                render_ctx["element_bbox"] = resolved_bbox
        elif renderer is self.dialogue_renderer:
            render_ctx.update(params)

        try:
            payload = renderer.render(intent, context=render_ctx)
        except (ValueError, TypeError) as exc:
            return _reject_motor([str(exc)])

        # Execute Gateway Authorization
        val_result: ActionValidationResult = self.gateway.validate_action(
            intent=intent,
            payload=payload,
            world_state=effective_world_state,
            tenant_id=eff_tenant,
            principal_id=eff_principal,
            approval_ticket_id=str(params.get("approval_ticket_id", "")),
        )

        if not val_result.is_authorized:
            return _reject_motor(list(val_result.rejection_reasons), payload_id=payload.payload_id)

        # Dispatch
        exec_record = self.gateway.dispatch_action(
            intent,
            payload,
            val_result,
            tenant_id=eff_tenant,
            principal_id=eff_principal,
            human_confirmed=bool(params.get("human_confirmed", False)),
            approval_ticket_id=str(params.get("approval_ticket_id", "")),
            action_digest=str(act_ctx.get("action_digest", "")),
        )
        if exec_record.state != ActionLifecycleState.DISPATCHED:
            return _reject_motor(
                [exec_record.error_message or "Gateway dispatch failed"],
                payload_id=payload.payload_id,
            )

        self.state.last_dispatched_intent = intent
        self.state.last_execution_record = exec_record
        if len(self.state.pending_execution_records) >= 64:
            oldest_key = next(iter(self.state.pending_execution_records))
            self.state.pending_execution_records.pop(oldest_key, None)
            self.state.pending_intents.pop(oldest_key, None)
        self.state.pending_intents[intent.intent_id] = intent
        self.state.pending_execution_records[intent.intent_id] = exec_record

        # Generate forward predictions strictly from entities with grounded finite positions
        active_entities: dict[str, dict[str, Any]] = {}
        for c in self.tracker.get_active_candidates():
            traj = c.spatial_trajectory
            if not traj:
                continue
            pos = self._finite_coords(traj[-1])
            if pos is None:
                continue
            if len(traj) >= 2:
                prev_pos = self._finite_coords(traj[-2])
                if prev_pos is not None and len(prev_pos) == len(pos):
                    vel = tuple(pos[i] - prev_pos[i] for i in range(len(pos)))
                else:
                    vel = tuple(0.0 for _ in pos)
            else:
                vel = tuple(0.0 for _ in pos)
            active_entities[c.candidate_ref.id] = {
                "ref": c.candidate_ref,
                "position": pos,
                "velocity": vel,
            }
        self.state.active_predictions = self.predictor.predict_next_state(
            current_entities=active_entities,
            action_type=act_type,
            target_entity_ref=target_ref,
        )

        return proposed_action, None

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 4: Outcome Verification
    # ─────────────────────────────────────────────────────────────────────────

    def verify_post_action_outcome(
        self,
        post_observation: dict[str, Any],
        driver_feedback: Any | None = None,
        *,
        intent_id: str | None = None,
    ) -> ActionExecutionRecord | None:
        """Verifies whether the dispatched action actually produced the expected real-world outcome."""
        if intent_id is not None:
            curr_record = self.state.pending_execution_records.get(intent_id)
            curr_intent = self.state.pending_intents.get(intent_id)
        else:
            active_pending = [
                (iid, rec)
                for iid, rec in self.state.pending_execution_records.items()
                if rec.state
                in (ActionLifecycleState.DISPATCHED, ActionLifecycleState.EXECUTION_REPORTED)
            ]
            if len(active_pending) > 1:
                logger.warning(
                    "Refusing ambiguous verify_post_action_outcome without intent_id: %d active pending records",
                    len(active_pending),
                )
                return None
            if len(active_pending) == 1:
                only_iid, curr_record = active_pending[0]
                curr_intent = self.state.pending_intents.get(only_iid)
            else:
                curr_record = self.state.last_execution_record
                curr_intent = self.state.last_dispatched_intent
        if not curr_record or not curr_intent:
            return None

        if curr_record.state in (ActionLifecycleState.COMPLETED, ActionLifecycleState.FAILED):
            return curr_record

        if curr_record.state == ActionLifecycleState.EXECUTION_REPORTED:
            reported = curr_record
        else:
            # Fail-closed unless explicit confirmation of success is observed
            success = False
            if driver_feedback is not None:
                try:
                    fb_info = driver_feedback.info
                except AttributeError:
                    fb_info = None
                if isinstance(fb_info, dict) and (
                    fb_info.get("driver_dispatched") is False
                    or fb_info.get("operation_state") in ("unknown", "denied")
                ):
                    success = False
                else:
                    try:
                        success = bool(driver_feedback.success)
                    except AttributeError:
                        success = False
            elif isinstance(post_observation, dict) and "success" in post_observation:
                success = bool(post_observation["success"])

            # Report execution completed with actual feedback
            reported = self.gateway.report_execution(curr_record, success=success)
            if reported.state != ActionLifecycleState.EXECUTION_REPORTED:
                # Fail-closed: do not pass FAILED records into verify_outcome (raises ValueError).
                self.state.pending_execution_records[curr_intent.intent_id] = reported
                if (
                    self.state.last_dispatched_intent
                    and self.state.last_dispatched_intent.intent_id == curr_intent.intent_id
                ):
                    self.state.last_execution_record = reported
                return reported

        # Verify post-observation against expectations
        verified = self.gateway.verify_outcome(
            record=reported,
            intent=curr_intent,
            post_observation=post_observation,
        )

        if verified.state == ActionLifecycleState.COMPLETED and verified.outcome_verified:
            self.state.verified_outcomes_count += 1

        self.state.pending_execution_records[curr_intent.intent_id] = verified
        if (
            self.state.last_dispatched_intent
            and self.state.last_dispatched_intent.intent_id == curr_intent.intent_id
        ):
            self.state.last_execution_record = verified
        return verified

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 5: Dialogue & Grounded Language Interaction
    # ─────────────────────────────────────────────────────────────────────────

    def process_dialogue(
        self,
        dialogue: ObservationEnvelope | str,
        speaker_id: str = "user",
    ) -> DialogueInterpretationResult:
        """Processes a natural language dialogue utterance or envelope, resolving grounded entities

        against the active ConceptStore without requiring hand-seeded aliases.
        """
        from hbllm.hcir.compiler import HCIRCompiler

        if isinstance(dialogue, ObservationEnvelope):
            text = str(dialogue.metadata.get("text", ""))
            speaker = str(dialogue.metadata.get("speaker_id", speaker_id))
        else:
            text = str(dialogue)
            speaker = speaker_id

        compiler = HCIRCompiler(concept_store=self.concept_store)
        res = compiler.interpret_dialogue(
            text, speaker_id=speaker, concept_store=self.concept_store
        )

        for goal in res.goal_proposals:
            self.state.pending_epistemic_goals.append(goal)

        return res

    def ground_mission_instruction(
        self,
        instruction: str,
        *,
        theory: Any | None = None,
        entities: Sequence[Mapping[str, Any]] | None = None,
        curr_grid: Any | None = None,
    ) -> dict[int, dict[str, float]]:
        """Ground a natural-language mission or rule hint against segmented entities, theory, or grid."""

        from hbllm.hcir.compiler import HCIRCompiler, IntentType

        clean = instruction.strip()
        if not clean:
            return self.state.dialogue_role_priors

        self.state.dialogue_role_priors.clear()
        self.process_dialogue(clean)
        compiler = HCIRCompiler(concept_store=self.concept_store, workspace=self.workspace)
        parsed_ast = compiler.parse_utterance(clean)
        is_goal_cmd = parsed_ast.intent == IntentType.ACT
        target_feat = compiler._resolve_feature_for_label(clean, theory) if is_goal_cmd else None
        return apply_mission_role_priors(
            clean_instruction=clean,
            target_feat=target_feat,
            theory=theory,
            compiler=compiler,
            dialogue_role_priors=self.state.dialogue_role_priors,
            entities=entities,
            curr_grid=curr_grid,
        )
