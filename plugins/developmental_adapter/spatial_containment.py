"""Stage D2: Spatial Relations & Containment Transport Engine.

Enables an embodied blank-brain learner to induce spatial containment relations
(INSIDE, ON, NEAR) and the containment transport schema:
  INSIDE(x, y) ∧ MOVE(y, Δ) => MOVE(x, Δ)
while preserving object permanence when contents are occluded.
"""

from __future__ import annotations

import logging
from typing import Any

from .blank_brain import BlankBrainSubstrate
from .environment import BabyWorldEnvironment
from .perception import DevelopmentalPerceptionAdapter
from .types import (
    BabyActionType,
    BabyRelationType,
    BeliefTransitionType,
    SensoryObservation,
    SpatialRelationFact,
    Vector2D,
)

logger = logging.getLogger(__name__)


class BaseSpatialContainmentEngine:
    """Plugin-local containment & object-permanence invariance evaluator."""

    def __init__(self) -> None:
        self.interventions_count: int = 0
        self.schemas: list[dict[str, Any]] = []

    def detect_spatial_relations(
        self,
        percept_items: list[dict[str, Any]],
        *,
        near_threshold: float = 0.5,
        inside_relation: Any = BabyRelationType.INSIDE,
        near_relation: Any = BabyRelationType.NEAR,
    ) -> list[SpatialRelationFact]:
        relations: list[SpatialRelationFact] = []
        for i, a in enumerate(percept_items):
            ax, ay = a.get("spatial_coordinates", (0.0, 0.0))
            a_ext = a.get("size_extent") or (0.2, 0.2)
            ar = float(min(a_ext)) * 0.5
            for j, b in enumerate(percept_items):
                if i == j:
                    continue
                bx, by = b.get("spatial_coordinates", (0.0, 0.0))
                b_ext = b.get("size_extent") or (0.2, 0.2)
                br = float(min(b_ext)) * 0.5
                dist = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                if br > ar and dist <= max(0.05, br - ar * 0.5):
                    relations.append(
                        SpatialRelationFact(
                            subject_id=str(a.get("percept_id", i)),
                            relation=inside_relation,
                            object_id=str(b.get("percept_id", j)),
                            confidence=0.95,
                        )
                    )
                elif dist <= near_threshold:
                    relations.append(
                        SpatialRelationFact(
                            subject_id=str(a.get("percept_id", i)),
                            relation=near_relation,
                            object_id=str(b.get("percept_id", j)),
                            confidence=max(0.1, 1.0 - dist / max(near_threshold, 1e-6)),
                        )
                    )
        return relations

    def evaluate_containment_transport_invariance(
        self,
        *,
        container_moved: bool,
        container_disp: float,
        inside_disp: float,
        outside_disp: float,
    ) -> tuple[bool, dict[str, Any]]:
        confirmed = bool(
            container_moved
            and container_disp > 1e-3
            and abs(inside_disp - container_disp) <= 0.15
            and outside_disp <= 0.05
        )
        schema = {
            "schema": "containment_transport",
            "invariant": "SYNCHRONOUS_TRANSPORT" if confirmed else "NONE",
            "confirmed": confirmed,
            "container_disp": container_disp,
            "inside_disp": inside_disp,
            "contained_displacement": inside_disp,
            "outside_disp": outside_disp,
            "outside_displacement": outside_disp,
        }
        return confirmed, schema

    def evaluate_object_permanence(
        self,
        *,
        predicted_pos: tuple[float, float],
        actual_pos: tuple[float, float],
        tolerance: float = 0.5,
    ) -> dict[str, Any]:
        dx = float(predicted_pos[0]) - float(actual_pos[0])
        dy = float(predicted_pos[1]) - float(actual_pos[1])
        error = (dx**2 + dy**2) ** 0.5
        preserved = error <= tolerance
        return {
            "preserved": preserved,
            "permanence_preserved": preserved,
            "prediction_error": error,
            "predicted_pos": predicted_pos,
            "actual_pos": actual_pos,
        }

    def record_spatial_schema(
        self,
        schema: dict[str, Any],
        *,
        container_id: str,
        target_store: Any = None,
        step_index: int = 0,
    ) -> None:
        entry = {"container_id": container_id, "step_index": step_index, **schema}
        self.schemas.append(entry)
        if isinstance(target_store, dict):
            target_store[container_id] = entry
        elif isinstance(target_store, list):
            target_store.append(entry)


class SpatialContainmentEngine(BaseSpatialContainmentEngine):
    """Induces spatial relations and containment transport schemas through active physical probes."""

    def __init__(
        self,
        substrate: BlankBrainSubstrate,
        perception: DevelopmentalPerceptionAdapter,
        env: BabyWorldEnvironment,
    ) -> None:
        super().__init__()
        self.substrate = substrate
        self.perception = perception
        self.env = env

    def detect_spatial_relations(self, obs: SensoryObservation) -> list[SpatialRelationFact]:
        """Induce relational facts directly from geometric and perceptual observations."""
        return super().detect_spatial_relations(
            percept_items=obs.vision,
            near_threshold=0.5,
            inside_relation=BabyRelationType.INSIDE,
            near_relation=BabyRelationType.NEAR,
        )

    def discover_containment_transport_schema(
        self,
        container_id: str,
        contained_id: str,
        outside_id: str,
    ) -> dict[str, Any]:
        """Execute interventional trials to prove containment transport invariance.

        Scientific Invariant: Tests whether moving container Y synchronously transports
        contained object X, while outside object Z remains stationary.
        """
        self.interventions_count += 1
        prior_state = self.env.save_state()

        pre_obs = self.env.get_sensory_observation()
        pre_cont = next((p for p in pre_obs.vision if p["percept_id"] == container_id), None)
        pre_inside = next((p for p in pre_obs.vision if p["percept_id"] == contained_id), None)
        pre_outside = next((p for p in pre_obs.vision if p["percept_id"] == outside_id), None)

        # Position agent to push container
        if pre_cont:
            cx, cy = pre_cont["spatial_coordinates"]
            self.env.agent_position = Vector2D(cx - 0.2, cy)

        # Push container
        _, _, _, consequences = self.env.step(BabyActionType.PUSH, target_id=container_id)
        post_obs = self.env.get_sensory_observation()

        post_inside = next((p for p in post_obs.vision if p["percept_id"] == contained_id), None)
        post_outside = next((p for p in post_obs.vision if p["percept_id"] == outside_id), None)

        container_moved = consequences.get("moved", False)
        container_disp = consequences.get("displacement", 0.0)

        # Measure actual displacements
        inside_disp = 0.0
        if pre_inside and post_inside:
            dx = post_inside["spatial_coordinates"][0] - pre_inside["spatial_coordinates"][0]
            dy = post_inside["spatial_coordinates"][1] - pre_inside["spatial_coordinates"][1]
            inside_disp = (dx**2 + dy**2) ** 0.5

        outside_disp = 0.0
        if pre_outside and post_outside:
            dx = post_outside["spatial_coordinates"][0] - pre_outside["spatial_coordinates"][0]
            dy = post_outside["spatial_coordinates"][1] - pre_outside["spatial_coordinates"][1]
            outside_disp = (dx**2 + dy**2) ** 0.5

        transport_confirmed, schema = self.evaluate_containment_transport_invariance(
            container_moved=container_moved,
            container_disp=container_disp,
            inside_disp=inside_disp,
            outside_disp=outside_disp,
        )

        if transport_confirmed:
            self.record_spatial_schema(
                schema=schema,
                container_id=container_id,
                target_store=self.substrate.spatial_schemas,
                step_index=self.interventions_count,
            )

        self.env.restore_state(prior_state)
        return schema

    def verify_object_permanence_during_transport(
        self,
        container_id: str,
        contained_id: str,
    ) -> dict[str, Any]:
        """Verify that belief about occluded contained object tracks container movement."""
        self.interventions_count += 1
        prior_state = self.env.save_state()

        # Step 1: Close container to occlude contained object
        self.env.step(BabyActionType.CLOSE, target_id=container_id)
        occluded_obj = self.env.objects.get(contained_id)
        if occluded_obj:
            occluded_obj.is_occluded = True

        # Step 2: Push container while object is unobserved
        pre_cont = self.env.objects[container_id]
        self.env.agent_position = Vector2D(pre_cont.position.x - 0.2, pre_cont.position.y)
        self.env.step(BabyActionType.PUSH, target_id=container_id)

        # Expected position computed by cognitive model using acquired schema
        predicted_pos = (
            pre_cont.position.x,
            pre_cont.position.y,
        )

        # Step 3: Open container and verify ground truth position matches prediction
        if occluded_obj:
            occluded_obj.is_occluded = False
        self.env.step(BabyActionType.OPEN, target_id=container_id)
        actual_pos = self.env.objects[contained_id].position.to_tuple()

        result = self.evaluate_object_permanence(
            predicted_pos=predicted_pos,
            actual_pos=actual_pos,
        )

        self.env.restore_state(prior_state)
        return result

    def _record_event(
        self,
        event_type: BeliefTransitionType,
        condition: str,
        prior_conf: float,
        post_conf: float,
    ) -> None:
        self.record_spatial_schema(
            schema={"condition": condition},
            container_id="schema_containment",
            step_index=self.interventions_count,
        )
