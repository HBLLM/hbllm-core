from __future__ import annotations

import hashlib
import math
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import zip_longest
from typing import Any

from hbllm.hcir.fuzzy import (
    AdaptiveMembershipModel,
    FuzzyAssertion,
    FuzzyProfileId,
    MembershipKernelFamily,
    ReferenceScaleKind,
)
from hbllm.hcir.grounding.contracts.claims import GroundingClaim
from hbllm.hcir.grounding.contracts.enums import ClaimOrigin, ModalitySource, Polarity
from hbllm.hcir.grounding.contracts.evidence import EvidenceRecord
from hbllm.hcir.grounding.contracts.references import (
    EntityCandidateRef,
    GroundedEntityRef,
    GroundedRef,
)
from hbllm.hcir.grounding.relations.dyads import KinematicDyadHistory, SpatialDyad
from hbllm.hcir.grounding.relations.topology import TopologicalInvariant, TopologyClassifier


@dataclass
class LearnedRelation:
    """An emergent or canonical dyadic relationship pattern between entities."""

    relation_id: str
    invariant_type: TopologicalInvariant
    distance_bounds: tuple[float, float] = (0.0, float("inf"))
    velocity_correlation_min: float = 0.0
    linguistic_aliases: dict[str, float] = field(default_factory=dict)
    support_count: int = 1
    confidence: float = 0.8
    created_at: float = field(default_factory=time.time)

    @property
    def primary_alias(self) -> str:
        """Returns highest-confidence linguistic token, or relation_id if unaliased."""
        if not self.linguistic_aliases:
            return self.relation_id
        return max(self.linguistic_aliases.items(), key=lambda item: item[1])[0]


class RelationLearner:
    """Learns and induces dynamic spatial, kinematic, and topological relations.

    Adheres to SGE Section 8 & Stage 6:
    Instead of hardcoded dictionaries, relations are induced from relative kinematic,
    spatial, and topological invariants between tracked entities, then late-bound
    to linguistic tokens.
    """

    def __init__(self, proximity_threshold: float = 5.0, *, enable_fuzzy: bool = False) -> None:
        self._proximity_threshold = proximity_threshold
        self._enable_fuzzy = bool(enable_fuzzy)
        self._relations: dict[str, LearnedRelation] = {}
        self._adaptive_models: dict[tuple[str, str], AdaptiveMembershipModel] = {}
        self._model_snapshots: dict[str, dict[str, dict[str, float]]] = {}
        self._dyad_histories: dict[tuple[str, str], KinematicDyadHistory] = {}
        self._last_entity_geom: dict[str, tuple[tuple[float, ...], Any]] = {}
        self.last_changed_pairs: set[tuple[str, str]] = set()
        self._seed_canonical_relations()
        self._seed_adaptive_models()

    def reset(self) -> None:
        """Clear episode-local dyad histories and cached entity geometry."""
        self._dyad_histories.clear()
        self._last_entity_geom.clear()
        self.last_changed_pairs.clear()

    def _seed_canonical_relations(self) -> None:
        """Pre-seeds canonical spatial invariants while allowing emergent ones."""
        self._relations["rel_on"] = LearnedRelation(
            relation_id="rel_on",
            invariant_type=TopologicalInvariant.ABOVE_SUPPORTED,
            distance_bounds=(0.0, 0.5),
            linguistic_aliases={"ON": 1.0, "ABOVE": 0.85},
            confidence=0.95,
        )
        self._relations["rel_in"] = LearnedRelation(
            relation_id="rel_in",
            invariant_type=TopologicalInvariant.CONTAINED,
            distance_bounds=(0.0, 0.2),
            linguistic_aliases={"IN": 1.0, "INSIDE": 0.95},
            confidence=0.95,
        )
        self._relations["rel_touching"] = LearnedRelation(
            relation_id="rel_touching",
            invariant_type=TopologicalInvariant.TOUCHING,
            distance_bounds=(0.0, 0.1),
            linguistic_aliases={"TOUCHING": 1.0, "CONTACT": 0.9},
            confidence=0.9,
        )
        self._relations["rel_near"] = LearnedRelation(
            relation_id="rel_near",
            invariant_type=TopologicalInvariant.DISJOINT,
            distance_bounds=(0.1, self._proximity_threshold),
            linguistic_aliases={"NEAR": 1.0, "BESIDE": 0.8},
            confidence=0.85,
        )
        self._relations["rel_follows"] = LearnedRelation(
            relation_id="rel_follows",
            invariant_type=TopologicalInvariant.SYNCHRONOUS_MOTION,
            distance_bounds=(0.2, 4.0),
            velocity_correlation_min=0.8,
            linguistic_aliases={"FOLLOWS": 0.95, "CHASING": 0.8},
            confidence=0.9,
        )

    def _seed_adaptive_models(self) -> None:
        """Seed dimensionless, context-scoped adaptive relation membership models (ADR 006 §4.4)."""
        seeds = (
            AdaptiveMembershipModel(
                model_id="rel_in_extent",
                target_id="rel_in",
                contextual_scope="entity_extent",
                kernel_family=MembershipKernelFamily.TRAPEZOIDAL,
                reference_scale_kind=ReferenceScaleKind.RAW,
                learned_parameters={"a": 0.15, "b": 0.75, "c": 1.0, "d": 1.0},
            ),
            AdaptiveMembershipModel(
                model_id="rel_on_extent",
                target_id="rel_on",
                contextual_scope="entity_extent",
                kernel_family=MembershipKernelFamily.TRAPEZOIDAL,
                reference_scale_kind=ReferenceScaleKind.RAW,
                learned_parameters={"a": 0.15, "b": 0.55, "c": 1.0, "d": 1.0},
            ),
            AdaptiveMembershipModel(
                model_id="rel_touching_extent",
                target_id="rel_touching",
                contextual_scope="entity_extent",
                kernel_family=MembershipKernelFamily.TRAPEZOIDAL,
                reference_scale_kind=ReferenceScaleKind.ENTITY_EXTENT,
                learned_parameters={"a": 0.0, "b": 0.0, "c": 0.55, "d": 1.10},
            ),
            AdaptiveMembershipModel(
                model_id="rel_near_manipulation",
                target_id="rel_near",
                contextual_scope="manipulation",
                kernel_family=MembershipKernelFamily.TRAPEZOIDAL,
                reference_scale_kind=ReferenceScaleKind.ENTITY_EXTENT,
                learned_parameters={"a": 0.0, "b": 0.0, "c": 1.25, "d": 3.50},
            ),
            AdaptiveMembershipModel(
                model_id="rel_near_navigation",
                target_id="rel_near",
                contextual_scope="navigation",
                kernel_family=MembershipKernelFamily.TRAPEZOIDAL,
                reference_scale_kind=ReferenceScaleKind.NAVIGABLE_DIAMETER,
                learned_parameters={"a": 0.0, "b": 0.0, "c": 0.12, "d": 0.35},
            ),
            AdaptiveMembershipModel(
                model_id="rel_approaching_ttc",
                target_id="rel_approaching",
                contextual_scope="kinematic_closing",
                kernel_family=MembershipKernelFamily.TRAPEZOIDAL,
                reference_scale_kind=ReferenceScaleKind.CLOSING_TTC,
                learned_parameters={"a": 0.0, "b": 0.0, "c": 2.0, "d": 6.0},
            ),
        )
        for m in seeds:
            self._adaptive_models[(m.target_id, m.contextual_scope)] = m
            self._model_snapshots[m.model_id] = {str(m.version): dict(m.learned_parameters)}

    def get_adaptive_model(
        self, relation_id: str, contextual_scope: str = "manipulation"
    ) -> AdaptiveMembershipModel | None:
        return self._adaptive_models.get(
            (relation_id, contextual_scope)
        ) or self._adaptive_models.get((relation_id, "entity_extent"))

    def evaluate_fuzzy_relations(
        self,
        dyad: SpatialDyad,
        history: KinematicDyadHistory | None = None,
        *,
        subject_extent: float = 0.5,
        object_extent: float = 0.5,
        navigable_diameter: float = 10.0,
        contextual_scope: str = "manipulation",
        min_degree: float = 0.05,
        snapshot_sequence: int = 0,
        evidence_refs: tuple[str, ...] = (),
    ) -> list[FuzzyAssertion]:
        """Evaluate overlapping graded relation memberships over dimensionless geometry."""
        scale_ctx = {
            "subject_extent": max(1e-6, float(subject_extent)),
            "object_extent": max(1e-6, float(object_extent)),
            "navigable_diameter": max(1e-6, float(navigable_diameter)),
            "closing_speed": max(0.0, -history.approaching_rate()) if history is not None else 0.0,
        }
        assertions: list[FuzzyAssertion] = []

        # 1. Containment (IN)
        m_in = self.get_adaptive_model("rel_in", "entity_extent")
        if m_in is not None and dyad.containment_ratio > 0.0:
            fa = m_in.emit_assertion(
                subject_ref=dyad.subject_id,
                target_ref=dyad.object_id,
                raw_value=dyad.containment_ratio,
                semantics="relation:IN",
                scale_context=scale_ctx,
                profile_id=FuzzyProfileId.PRODUCT,
                evidence_refs=evidence_refs,
                snapshot_sequence=snapshot_sequence,
            )
            if fa.degree >= min_degree:
                assertions.append(fa)

        # 2. Support / Above (ON / ABOVE)
        m_on = self.get_adaptive_model("rel_on", "entity_extent")
        if m_on is not None:
            raw_on = dyad.support_ratio
            if raw_on <= 0.0 and dyad.dy > 0.0:
                vert_alignment = max(0.0, 1.0 - abs(dyad.dx) / max(1e-6, dyad.dy + abs(dyad.dx)))
                raw_on = vert_alignment if dyad.contact else vert_alignment * 0.85
            if raw_on > 0.0:
                fa = m_on.emit_assertion(
                    subject_ref=dyad.subject_id,
                    target_ref=dyad.object_id,
                    raw_value=raw_on,
                    semantics="relation:ABOVE",
                    scale_context=scale_ctx,
                    profile_id=FuzzyProfileId.PRODUCT,
                    evidence_refs=evidence_refs,
                    snapshot_sequence=snapshot_sequence,
                )
                if fa.degree >= min_degree:
                    assertions.append(fa)

        # 3. Contact (TOUCHING)
        m_touch = self.get_adaptive_model("rel_touching", "entity_extent")
        if m_touch is not None:
            if dyad.contact:
                fa = FuzzyAssertion(
                    subject_ref=dyad.subject_id,
                    target_ref=dyad.object_id,
                    semantics="relation:TOUCHING",
                    degree=1.0,
                    profile_id=FuzzyProfileId.PRODUCT,
                    context_ref=m_touch.contextual_scope,
                    model_id=m_touch.model_id,
                    model_version=m_touch.version,
                    evidence_refs=evidence_refs,
                    snapshot_sequence=snapshot_sequence,
                )
                assertions.append(fa)
            else:
                gap = max(
                    0.0,
                    dyad.distance
                    - 0.5 * (scale_ctx["subject_extent"] + scale_ctx["object_extent"]),
                )
                fa = m_touch.emit_assertion(
                    subject_ref=dyad.subject_id,
                    target_ref=dyad.object_id,
                    raw_value=gap,
                    semantics="relation:TOUCHING",
                    scale_context=scale_ctx,
                    profile_id=FuzzyProfileId.PRODUCT,
                    evidence_refs=evidence_refs,
                    snapshot_sequence=snapshot_sequence,
                )
                if fa.degree >= min_degree:
                    assertions.append(fa)

        # 4. Context-scaled proximity (NEAR)
        m_near = self.get_adaptive_model("rel_near", contextual_scope)
        if m_near is not None:
            fa = m_near.emit_assertion(
                subject_ref=dyad.subject_id,
                target_ref=dyad.object_id,
                raw_value=dyad.distance,
                semantics="relation:NEAR",
                scale_context=scale_ctx,
                profile_id=FuzzyProfileId.PRODUCT,
                evidence_refs=evidence_refs,
                snapshot_sequence=snapshot_sequence,
            )
            if fa.degree >= min_degree:
                assertions.append(fa)

        # 5. Kinematic closing (APPROACHING)
        m_app = self.get_adaptive_model("rel_approaching", "kinematic_closing")
        if m_app is not None and scale_ctx["closing_speed"] > 1e-6:
            fa = m_app.emit_assertion(
                subject_ref=dyad.subject_id,
                target_ref=dyad.object_id,
                raw_value=dyad.distance,
                semantics="relation:APPROACHING",
                scale_context=scale_ctx,
                profile_id=FuzzyProfileId.PRODUCT,
                evidence_refs=evidence_refs,
                snapshot_sequence=snapshot_sequence,
            )
            if fa.degree >= min_degree:
                assertions.append(fa)

        assertions.sort(key=lambda a: (-float(a.degree), a.semantics))
        return assertions

    def adapt_relation_model(
        self,
        relation_id: str,
        contextual_scope: str,
        observed_normalized_values: Sequence[float],
        *,
        learning_rate: float = 0.25,
        scope: Any = None,
        trigger_error_ids: Sequence[str] = (),
    ) -> tuple[AdaptiveMembershipModel, list[Any]]:
        """Adapt a context-scoped relation membership model into a new immutable version."""
        model = self._adaptive_models.get((relation_id, contextual_scope))
        if model is None:
            raise KeyError(
                f"No AdaptiveMembershipModel for ({relation_id!r}, {contextual_scope!r})"
            )
        vals = [float(v) for v in observed_normalized_values if math.isfinite(float(v))]
        if not vals:
            return model, []

        lr = max(0.0, min(1.0, float(learning_rate)))
        p = dict(model.learned_parameters)
        obs_mean = sum(vals) / len(vals)
        obs_max = max(vals)

        if model.kernel_family == MembershipKernelFamily.TRAPEZOIDAL:
            a, b, c, d = p.get("a", 0.0), p.get("b", 0.0), p.get("c", 1.0), p.get("d", 2.0)
            new_c = max(b, (1.0 - lr) * c + lr * obs_mean)
            new_d = max(new_c + 1e-4, (1.0 - lr) * d + lr * max(obs_max, obs_mean * 1.5))
            new_params = {"a": a, "b": b, "c": new_c, "d": new_d}
        elif model.kernel_family == MembershipKernelFamily.GAUSSIAN:
            center = (1.0 - lr) * p.get("center", 0.0) + lr * obs_mean
            var = sum((v - obs_mean) ** 2 for v in vals) / max(1, len(vals))
            sigma = max(1e-3, (1.0 - lr) * p.get("sigma", 1.0) + lr * max(0.1, math.sqrt(var)))
            new_params = {"center": center, "sigma": sigma}
        else:
            new_params = dict(p)

        prior_snaps = self._model_snapshots.get(model.model_id, {})
        next_model, ops = model.evolve(
            new_params,
            sample_delta=len(vals),
            learning_rate=lr,
            trigger_error_ids=trigger_error_ids,
            scope=scope,
            existing_snapshots=prior_snaps,
            author="relation_learner",
        )
        self._adaptive_models[(relation_id, contextual_scope)] = next_model
        snap = self._model_snapshots.setdefault(model.model_id, {})
        snap[str(model.version)] = dict(model.learned_parameters)
        snap[str(next_model.version)] = dict(next_model.learned_parameters)
        return next_model, ops

    def observe_entity_states(
        self,
        spatial_states: dict[str, dict[str, Any]],
        timestamp: float = 0.0,
    ) -> list[SpatialDyad]:
        """Extracts dyadic spatial metrics for all interacting entity pairs."""
        now = timestamp if timestamp > 0.0 else time.time()
        self.last_changed_pairs = set()
        dyads: list[SpatialDyad] = []
        entity_ids = list(spatial_states.keys())
        n_ents = len(entity_ids)
        if n_ents <= 1:
            stale_eids = [eid for eid in self._last_entity_geom if eid not in spatial_states]
            for eid in stale_eids:
                self._last_entity_geom.pop(eid, None)
            if stale_eids:
                stale_pairs = [
                    pk
                    for pk in self._dyad_histories
                    if pk[0] not in spatial_states or pk[1] not in spatial_states
                ]
                for pk in stale_pairs:
                    self._dyad_histories.pop(pk, None)
            return dyads

        changed_entities: set[str] = set()
        stale_eids = [eid for eid in self._last_entity_geom if eid not in spatial_states]
        for eid in stale_eids:
            self._last_entity_geom.pop(eid, None)
        if stale_eids or len(self._dyad_histories) > n_ents * 8:
            stale_pairs = [
                pk
                for pk in self._dyad_histories
                if pk[0] not in spatial_states or pk[1] not in spatial_states
            ]
            for pk in stale_pairs:
                self._dyad_histories.pop(pk, None)

        # Precompute extents and identify entities whose geometry/kinematics changed
        extents: dict[str, float] = {}
        for ent_id, st in spatial_states.items():
            bbox = st.get("bbox")
            if bbox and len(bbox) >= 4:
                extents[ent_id] = 0.5 * math.hypot(float(bbox[2]), float(bbox[3]))
            else:
                extents[ent_id] = 0.0
            pos_raw = st.get("position", (0.0, 0.0))
            geom = (tuple(float(x) for x in pos_raw), tuple(bbox) if bbox else None)
            vel_raw = st.get("velocity", ())
            if (
                bool(st.get("moved", False))
                or any(float(v) != 0.0 for v in vel_raw)
                or self._last_entity_geom.get(ent_id) != geom
            ):
                changed_entities.add(ent_id)
                self._last_entity_geom[ent_id] = geom

        # Build spatial hash grid when number of entities is non-trivial (> 16),
        # keeping large perimeter/frame entities separate so one large wall does not inflate bins.
        use_spatial_bins = n_ents > 16
        if use_spatial_bins:
            large_entities = [eid for eid in entity_ids if extents[eid] > self._proximity_threshold]
            large_set = set(large_entities)
            bin_size = max(2.0 * self._proximity_threshold + 1.0, 1.0)
            bins: dict[tuple[int, int], list[str]] = {}
            for ent_id, st in spatial_states.items():
                if ent_id in large_set:
                    continue
                p = st.get("position", (0.0, 0.0))
                bx = int(p[0] // bin_size)
                by = int(p[1] // bin_size)
                bins.setdefault((bx, by), []).append(ent_id)

        for i, sub_id in enumerate(entity_ids):
            sub_st = spatial_states[sub_id]
            sub_pos = sub_st.get("position", (0.0, 0.0))
            sub_vel = sub_st.get("velocity", (0.0, 0.0))
            sub_bbox = sub_st.get("bbox")
            sub_ext = extents[sub_id]
            sub_changed = sub_id in changed_entities

            if use_spatial_bins:
                if sub_id in large_set:
                    candidate_objs = entity_ids
                else:
                    bx = int(sub_pos[0] // bin_size)
                    by = int(sub_pos[1] // bin_size)
                    candidate_objs = []
                    for dbx in (-1, 0, 1):
                        for dby in (-1, 0, 1):
                            b_ents = bins.get((bx + dbx, by + dby))
                            if b_ents:
                                candidate_objs.extend(b_ents)
                    if large_entities:
                        candidate_objs.extend(large_entities)
            else:
                candidate_objs = entity_ids

            for obj_id in candidate_objs:
                if sub_id == obj_id:
                    continue
                pair_key = (sub_id, obj_id)
                if (
                    not sub_changed
                    and obj_id not in changed_entities
                    and pair_key in self._dyad_histories
                ):
                    prev_latest = self._dyad_histories[pair_key].latest()
                    if prev_latest is not None:
                        dyads.append(prev_latest)
                    continue
                obj_st = spatial_states[obj_id]
                obj_pos = obj_st.get("position", (0.0, 0.0))
                obj_vel = obj_st.get("velocity", (0.0, 0.0))
                obj_bbox = obj_st.get("bbox")
                obj_ext = extents[obj_id]

                # Relative displacements (N-D)
                diffs = tuple(
                    float(a) - float(b) for a, b in zip_longest(obj_pos, sub_pos, fillvalue=0.0)
                )
                dx = diffs[0] if len(diffs) > 0 else 0.0
                dy = diffs[1] if len(diffs) > 1 else 0.0
                dz = diffs[2] if len(diffs) > 2 else 0.0
                dist = math.sqrt(sum(d * d for d in diffs))

                max_reach = max(self._proximity_threshold, sub_ext + obj_ext + 1.0)
                if dist > max_reach:
                    continue

                # Relative and centroid speeds (N-D)
                rel_speed = math.sqrt(
                    sum(
                        (float(a) - float(b)) ** 2
                        for a, b in zip_longest(obj_vel, sub_vel, fillvalue=0.0)
                    )
                )
                centroid_speed = math.sqrt(
                    sum(
                        ((float(a) + float(b)) * 0.5) ** 2
                        for a, b in zip_longest(obj_vel, sub_vel, fillvalue=0.0)
                    )
                )

                # Topology metrics
                contact = False
                containment = 0.0
                support = 0.0
                if sub_bbox and obj_bbox:
                    topo, ratio = TopologyClassifier.classify_2d_boxes(sub_bbox, obj_bbox)
                    if topo in (
                        TopologicalInvariant.TOUCHING,
                        TopologicalInvariant.ABOVE_SUPPORTED,
                        TopologicalInvariant.BELOW_SUPPORTING,
                        TopologicalInvariant.OVERLAPPING,
                    ):
                        contact = True
                    if topo == TopologicalInvariant.CONTAINED:
                        containment = ratio
                    elif topo == TopologicalInvariant.ABOVE_SUPPORTED:
                        support = ratio

                bearing = math.atan2(dy, dx)

                dyad = SpatialDyad(
                    subject_id=sub_id,
                    object_id=obj_id,
                    distance=dist,
                    dx=dx,
                    dy=dy,
                    dz=dz,
                    relative_speed=rel_speed,
                    centroid_speed=centroid_speed,
                    contact=contact,
                    containment_ratio=containment,
                    support_ratio=support,
                    bearing_rad=bearing,
                    timestamp=now,
                )
                dyads.append(dyad)

                # Update history
                pair_key = (sub_id, obj_id)
                if pair_key not in self._dyad_histories:
                    self._dyad_histories[pair_key] = KinematicDyadHistory(sub_id, obj_id)
                self._dyad_histories[pair_key].add_sample(dyad)
                self.last_changed_pairs.add(pair_key)

        return dyads

    def induce_relations(self) -> list[LearnedRelation]:
        """Induces emergent relations from dyad histories (e.g. synchronous trajectory / chasing)."""
        induced: list[LearnedRelation] = []

        for pair_key, history in self._dyad_histories.items():
            if history.sample_count() < 4:
                continue

            # Check for synchronous motion
            if history.is_synchronous_motion(max_dist_variance=0.25, min_centroid_speed=0.1):
                mean_d = history.mean_distance()
                rel_id = f"rel_sync_{int(mean_d)}"
                if rel_id not in self._relations:
                    rel = LearnedRelation(
                        relation_id=rel_id,
                        invariant_type=TopologicalInvariant.SYNCHRONOUS_MOTION,
                        distance_bounds=(max(0.0, mean_d - 0.5), mean_d + 0.5),
                        velocity_correlation_min=0.85,
                        linguistic_aliases={"FOLLOWS": 0.9, "ACCOMPANIES": 0.8},
                        confidence=0.88,
                    )
                    self._relations[rel_id] = rel
                    induced.append(rel)
                else:
                    self._relations[rel_id].support_count += 1
                    self._relations[rel_id].confidence = min(
                        0.98, self._relations[rel_id].confidence + 0.02
                    )

        return induced

    def propose_claims(
        self,
        source_channel_id: str = "spatial_stream",
        observation_id: str = "obs_dyad",
        dependency_group: str = "spatial_tracker",
        candidate_pairs: set[tuple[str, str]] | None = None,
    ) -> tuple[list[GroundingClaim], list[EvidenceRecord]]:
        """Synthesizes uncommitted GroundingClaim proposals and calibrated EvidenceRecords."""
        claims: list[GroundingClaim] = []
        evidence_records: list[EvidenceRecord] = []
        now = time.time()

        items = (
            [(pk, self._dyad_histories[pk]) for pk in candidate_pairs if pk in self._dyad_histories]
            if candidate_pairs is not None
            else list(self._dyad_histories.items())
        )
        for (sub_id, obj_id), history in items:
            latest = history.latest()
            if not latest:
                continue

            sub_ref = self._to_ref(sub_id)
            obj_ref = self._to_ref(obj_id)

            # Match against known relations
            matched_rel = self._match_relation(latest, history)
            if not matched_rel:
                continue

            ev_id = f"ev_rel_{uuid.uuid4().hex[:8]}"
            claim_id = f"claim_rel_{uuid.uuid4().hex[:8]}"
            predicate = matched_rel.primary_alias

            ev = EvidenceRecord(
                evidence_id=ev_id,
                observation_id=observation_id,
                source_channel_id=source_channel_id,
                modality=ModalitySource.KINESTHETIC,
                model_name="KinematicTopologyInducer",
                model_version="1.0.0",
                dependency_group=dependency_group,
                perceptual_score=matched_rel.confidence,
                calibrated_likelihood=matched_rel.confidence,
                evidence_strength=min(1.0, 0.5 + 0.1 * history.sample_count()),
                provenance_hash=hashlib.sha256(f"{ev_id}:{now}".encode()).hexdigest(),
                timestamp=now,
            )
            evidence_records.append(ev)

            claim = GroundingClaim(
                claim_id=claim_id,
                origin=ClaimOrigin.DIRECT_SENSORY,
                subject_ref=sub_ref,
                predicate_ref=predicate,
                object_ref=obj_ref,
                polarity=Polarity.AFFIRMATIVE,
                evidence_ids=(ev_id,),
                temporal_scope={"start": latest.timestamp, "end": now},
                spatial_scope={"dx": latest.dx, "dy": latest.dy, "distance": latest.distance},
                generated_by="RelationLearner",
                created_at=now,
            )
            claims.append(claim)

        return claims, evidence_records

    def _match_relation(
        self,
        dyad: SpatialDyad,
        history: KinematicDyadHistory,
    ) -> LearnedRelation | None:
        """Determines best matching relation for an instantaneous dyad and history."""
        # 1. Contained
        if dyad.containment_ratio >= 0.8:
            return self._relations.get("rel_in")

        # 2. Resting support / On
        if dyad.support_ratio >= 0.5 or (dyad.contact and dyad.dy > 0 and abs(dyad.dx) < 0.5):
            return self._relations.get("rel_on")

        # 3. Synchronous motion
        if history.is_synchronous_motion():
            return self._relations.get("rel_follows")

        # 4. Contact
        if dyad.contact:
            return self._relations.get("rel_touching")

        # 5. Near
        if dyad.distance <= self._proximity_threshold:
            return self._relations.get("rel_near")

        return None

    def bind_linguistic_alias(self, relation_id: str, alias: str, score: float = 1.0) -> None:
        """Binds a late-bound linguistic token to a relation."""
        if relation_id not in self._relations:
            raise KeyError(f"Relation {relation_id} does not exist")
        self._relations[relation_id].linguistic_aliases[alias.upper()] = score

    def get_relation(self, relation_id: str) -> LearnedRelation | None:
        return self._relations.get(relation_id)

    def all_relations(self) -> list[LearnedRelation]:
        return list(self._relations.values())

    @staticmethod
    def _to_ref(entity_id: str) -> GroundedRef:
        if entity_id.startswith("e_"):
            return GroundedEntityRef(entity_id)
        elif entity_id.startswith("ecand_"):
            return EntityCandidateRef(entity_id)
        return GroundedEntityRef(f"e_{entity_id}")
