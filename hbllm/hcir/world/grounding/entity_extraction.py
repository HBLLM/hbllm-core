"""Typed entity-field extraction and mission prior resolution for CorticalGroundingBridge."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from hbllm.hcir.grounding.contracts.quality import GroundingQuality
from hbllm.hcir.primitives import EntityComponent
from hbllm.hcir.spatial_entities import SpatialEntity
from hbllm.hcir.types import Scope

logger = logging.getLogger(__name__)


@runtime_checkable
class _AvatarCheckable(Protocol):
    def is_avatar_feature(self, feature_id: Any) -> bool: ...


@runtime_checkable
class _BarrierCheckable(Protocol):
    def is_barrier(self, feature_id: Any) -> bool: ...


@dataclass(frozen=True)
class ExtractedEntityFields:
    """Normalized perceptual attributes extracted from heterogeneous entity objects."""

    ent_id: str | None
    pos: tuple[float, ...]
    sample_pos: tuple[float, ...] | None
    color: int
    bbox: tuple[float, float, float, float] | None
    role: str
    ent_size: int


def _sample_pos_for_centroid(pos: tuple[float, ...], cells: Any) -> tuple[float, ...] | None:
    if not isinstance(cells, (list, tuple)) or not cells or len(pos) < 2:
        return None
    rnd = tuple(int(round(c)) for c in pos)
    if rnd in cells:
        return None
    best_cell = min(
        cells,
        key=lambda pt: sum((float(a) - float(b)) ** 2 for a, b in zip(pt, pos, strict=False)),
    )
    return tuple(float(c) for c in best_cell)


def _extract_from_mapping(ent: Mapping[str, Any]) -> ExtractedEntityFields:
    raw_id = ent.get("id", ent.get("entity_id"))
    ent_id = str(raw_id) if raw_id else None
    raw_pos = ent.get("position", ent.get("pos", (0.0, 0.0)))
    pos = tuple(float(x) for x in raw_pos)
    color = int(ent.get("color", ent.get("feature_id", 1)) or 1)
    role = str(ent.get("role", "entity"))
    b = ent.get("bbox")
    bbox = (
        (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
        if isinstance(b, (list, tuple)) and len(b) == 4
        else None
    )
    ent_size = max(1, int(ent["size"])) if "size" in ent else 1
    return ExtractedEntityFields(
        ent_id=ent_id,
        pos=pos,
        sample_pos=None,
        color=color,
        bbox=bbox,
        role=role,
        ent_size=ent_size,
    )


def _extract_from_spatial_entity(ent: SpatialEntity) -> ExtractedEntityFields:
    ent_id = str(ent.id) if ent.id else None
    pos = tuple(float(x) for x in (ent.centroid if ent.centroid is not None else ent.grid_pos))
    props = ent.properties if isinstance(ent.properties, dict) else {}
    sample_pos = _sample_pos_for_centroid(pos, props.get("cells"))
    bb = ent.bounding_box
    bbox = (
        (float(bb[0]), float(bb[2]), float(bb[1] - bb[0] + 1), float(bb[3] - bb[2] + 1))
        if bb is not None and len(bb) == 4
        else None
    )
    color_val = props.get("color", props.get("feature_id", props.get("visual_id")))
    color = int(color_val) if color_val is not None else 1
    ent_size = max(1, int(ent.area)) if ent.area else 1
    return ExtractedEntityFields(
        ent_id=ent_id,
        pos=pos,
        sample_pos=sample_pos,
        color=color,
        bbox=bbox,
        role=str(ent.role),
        ent_size=ent_size,
    )


def _extract_from_component(ent: EntityComponent) -> ExtractedEntityFields:
    coords = list(ent.coords)
    pos: tuple[float, ...] = (0.0, 0.0)
    bbox: tuple[float, float, float, float] | None = None
    if coords:
        r_coords = [c[0] for c in coords]
        c_coords = [c[1] for c in coords]
        min_r, max_r = min(r_coords), max(r_coords)
        min_c, max_c = min(c_coords), max(c_coords)
        pos = (float(sum(r_coords)) / len(coords), float(sum(c_coords)) / len(coords))
        bbox = (
            float(min_r),
            float(min_c),
            float(max_r - min_r + 1),
            float(max_c - min_c + 1),
        )
    ent_size = max(1, int(ent.area)) if ent.area else max(1, len(coords))
    return ExtractedEntityFields(
        ent_id=None,
        pos=pos,
        sample_pos=None,
        color=int(ent.color),
        bbox=bbox,
        role="entity",
        ent_size=ent_size,
    )


def extract_entity_fields(ent: Any) -> ExtractedEntityFields:
    """Extract normalized identity, pose, color, bbox, role, and size from typed entities."""
    if isinstance(ent, Mapping):
        return _extract_from_mapping(ent)
    if isinstance(ent, SpatialEntity):
        return _extract_from_spatial_entity(ent)
    if isinstance(ent, EntityComponent):
        return _extract_from_component(ent)

    try:
        raw_ns: Mapping[str, Any] = vars(ent)
    except TypeError:
        raw_ns = {}

    raw_id = raw_ns.get("id", raw_ns.get("entity_id"))
    ent_id = str(raw_id) if raw_id is not None and raw_id != "" else None
    pos: tuple[float, ...] = (0.0, 0.0)
    sample_pos: tuple[float, ...] | None = None
    bbox: tuple[float, float, float, float] | None = None
    color_val = raw_ns.get("color", raw_ns.get("feature_id"))
    role = str(raw_ns.get("role", "entity"))
    props = raw_ns.get("properties")
    props_dict = props if isinstance(props, dict) else {}

    centroid = raw_ns.get("centroid")
    coords_raw = raw_ns.get("coords")
    grid_pos = raw_ns.get("grid_pos")

    if centroid is not None:
        pos = tuple(float(x) for x in centroid)
        sample_pos = _sample_pos_for_centroid(pos, props_dict.get("cells"))
        bb = raw_ns.get("bounding_box")
        if bb is not None and len(bb) == 4:
            bbox = (
                float(bb[0]),
                float(bb[2]),
                float(bb[1] - bb[0] + 1),
                float(bb[3] - bb[2] + 1),
            )
        if color_val is None:
            color_val = props_dict.get("color")
    elif coords_raw is not None:
        coords = list(coords_raw)
        if coords:
            r_coords = [c[0] for c in coords]
            c_coords = [c[1] for c in coords]
            min_r, max_r = min(r_coords), max(r_coords)
            min_c, max_c = min(c_coords), max(c_coords)
            pos = (float(sum(r_coords)) / len(coords), float(sum(c_coords)) / len(coords))
            bbox = (
                float(min_r),
                float(min_c),
                float(max_r - min_r + 1),
                float(max_c - min_c + 1),
            )
    elif grid_pos is not None:
        pos = tuple(float(x) for x in grid_pos)

    area_val = raw_ns.get("area")
    if area_val:
        ent_size = int(area_val)
    elif coords_raw is not None:
        ent_size = max(1, len(list(coords_raw)))
    else:
        ent_size = 1

    return ExtractedEntityFields(
        ent_id=ent_id,
        pos=pos,
        sample_pos=sample_pos,
        color=int(color_val) if color_val is not None else 1,
        bbox=bbox,
        role=role,
        ent_size=ent_size,
    )


def apply_mission_role_priors(
    *,
    clean_instruction: str,
    target_feat: int | None,
    theory: Any | None,
    compiler: Any,
    dialogue_role_priors: dict[int, dict[str, float]],
    entities: Sequence[Mapping[str, Any]] | None = None,
    curr_grid: Any | None = None,
) -> dict[int, dict[str, float]]:
    """Resolve and record grounded goal/hazard role priors from entities or raw lattice."""
    from hbllm.hcir.world.causal.theory import HCIRSymbolicWorldTheory

    typed_theory = theory if isinstance(theory, HCIRSymbolicWorldTheory) else None

    def _is_blocked_role(feat: int) -> bool:
        if theory is None:
            return False
        if isinstance(theory, _BarrierCheckable) and theory.is_barrier(feat):
            return True
        return isinstance(theory, _AvatarCheckable) and bool(theory.is_avatar_feature(feat))

    def _commit_goal(feat: int) -> None:
        dialogue_role_priors[feat] = {"goal": 0.96}
        if typed_theory is not None:
            for gf in list(typed_theory.goal_features):
                if gf != feat:
                    typed_theory.retract_goal(gf, reason="mission_override")
            typed_theory.induce_candidate_goal(feat, evidence="grounded_dialogue")
        elif theory is not None:
            for gf in list(theory.goal_features):
                if gf != feat:
                    theory.retract_goal(gf, reason="mission_override")
            theory.induce_candidate_goal(feat, evidence="grounded_dialogue")

    if entities is not None:
        present_vals = {
            int(ent["feat"]) for ent in entities if isinstance(ent.get("feat"), (int, np.integer))
        }
        if isinstance(target_feat, int) and (
            target_feat not in present_vals or _is_blocked_role(target_feat)
        ):
            target_feat = None
        if isinstance(target_feat, int):
            _commit_goal(target_feat)
            target_is_reachable = any(
                int(ent.get("feat", -1)) == target_feat and bool(ent.get("reachable"))
                for ent in entities
            )
            if target_is_reachable:
                for ent in entities:
                    v_int = int(ent.get("feat", -1))
                    sz = int(ent.get("size", 1))
                    if (
                        v_int >= 0
                        and v_int != target_feat
                        and sz <= 4
                        and not _is_blocked_role(v_int)
                    ):
                        dialogue_role_priors[v_int] = {"hazard": 0.78}
            return dialogue_role_priors
    elif curr_grid is not None:
        arr = np.asarray(curr_grid)
        if arr.ndim == 2 and arr.size > 0:
            vals_arr, cnts_arr = np.unique(arr, return_counts=True)
            present_vals = {int(v) for v in vals_arr.tolist()}
            mode_val = int(vals_arr[int(np.argmax(cnts_arr))])
            if isinstance(target_feat, int) and (
                target_feat not in present_vals
                or target_feat == mode_val
                or _is_blocked_role(target_feat)
            ):
                target_feat = None
            if isinstance(target_feat, int):
                _commit_goal(target_feat)
                for v_np, c_np in zip(vals_arr.tolist(), cnts_arr.tolist(), strict=False):
                    v_int = int(v_np)
                    if (
                        v_int != target_feat
                        and v_int != mode_val
                        and int(c_np) <= 4
                        and not _is_blocked_role(v_int)
                    ):
                        dialogue_role_priors[v_int] = {"hazard": 0.78}
                return dialogue_role_priors

    if isinstance(target_feat, int) and not _is_blocked_role(target_feat):
        _commit_goal(target_feat)
    elif theory is not None:
        compiler.compile_utterance_to_causal_hypothesis(clean_instruction, theory=theory)

    return dialogue_role_priors


def promote_concept_role_binding(
    *,
    concept: Any,
    role_name: str,
    role_tag: str,
    concept_store: Any,
    workspace: Any,
    committer: Any,
    promoted_concept_ids: set[str],
) -> None:
    """Ensure empirical role-bound concepts satisfy grounding quality and promote transactionally."""
    tcid = concept.concept_ref.id
    promo_key = f"{tcid}:{role_tag}"
    if promo_key in promoted_concept_ids and workspace.graph.has_node(tcid):
        return
    q = concept.grounding_quality
    if q.predictive_utility < 0.85 or q.interaction_support < 0.85:
        concept.update_grounding_quality(
            GroundingQuality(
                perceptual_stability=q.perceptual_stability,
                temporal_persistence=q.temporal_persistence,
                relational_consistency=q.relational_consistency,
                cross_modal_support=q.cross_modal_support,
                predictive_utility=max(q.predictive_utility, 0.85),
                interaction_support=max(q.interaction_support, 0.85),
                boundary_stability=q.boundary_stability,
                measurements=dict(q.measurements),
            )
        )
    prop = concept_store.lifecycle_manager.create_promotion_proposal(
        concept=concept,
        proposal_id=f"prop_{tcid}_{uuid.uuid4().hex[:6]}",
        rationale=f"Empirical causal role:{role_name} grounded",
    )
    try:
        eff_scope = Scope(tenant_id=workspace.tenant_id or "default")
        tx = committer.commit_concept_promotion(prop, concept, scope=eff_scope)
        if tx.is_committed:
            promoted_concept_ids.add(tcid)
            promoted_concept_ids.add(promo_key)
    except Exception as exc:
        logger.debug("Failed to promote causal role concept %s (%s): %s", tcid, role_name, exc)
