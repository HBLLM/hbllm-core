from __future__ import annotations

import logging
import math
import uuid

from hbllm.hcir.grounding.causal.schema import SchemaInducer
from hbllm.hcir.grounding.concepts.store import WorkingConceptStore
from hbllm.hcir.grounding.contracts.dialogue import GoalProposal
from hbllm.hcir.grounding.contracts.references import GroundedConceptRef
from hbllm.hcir.grounding.predictive.assimilator import GroundingSurpriseAlert

logger = logging.getLogger(__name__)


class ActiveInferenceFeedback:
    """Closes the active inference loop between prediction errors and internal world models.

    Upholds SGE Section 13 & Rule 1.8 (Internal Memory Governance):
    Surprise signals are not ignored or patched with ad-hoc flags. They route directly
    to WorkingConceptStore (degrading flawed prototypes), SchemaInducer (invalidating
    confounded rules), and emit Epistemic GoalProposals for curious exploration.
    """

    def __init__(
        self,
        concept_store: WorkingConceptStore | None = None,
        schema_inducer: SchemaInducer | None = None,
    ) -> None:
        self._concept_store = concept_store
        self._schema_inducer = schema_inducer
        self._assimilated_alert_ids: set[str] = set()

    def process_surprise_alert(
        self,
        alert: GroundingSurpriseAlert,
        associated_concept_ref: GroundedConceptRef | None = None,
    ) -> GoalProposal | None:
        """Processes a surprise alert, applies concept transitions, and emits an info-gathering goal."""
        if (
            isinstance(alert.surprise_score, bool)
            or not isinstance(alert.surprise_score, (int, float))
            or not math.isfinite(float(alert.surprise_score))
            or not (0.0 <= float(alert.surprise_score) <= 1.0)
        ):
            raise ValueError(f"Invalid alert.surprise_score: {alert.surprise_score!r}")
        if (
            isinstance(alert.position_error, bool)
            or not isinstance(alert.position_error, (int, float))
            or not math.isfinite(float(alert.position_error))
            or float(alert.position_error) < 0.0
        ):
            raise ValueError(
                f"Invalid non-finite/negative position_error: {alert.position_error!r}"
            )

        if alert.alert_id in self._assimilated_alert_ids:
            logger.debug("Skipping duplicate surprise alert '%s'", alert.alert_id)
            return None
        self._assimilated_alert_ids.add(alert.alert_id)

        logger.info(
            "Active inference assimilating surprise %.2f for %s (missing=%s)",
            alert.surprise_score,
            alert.entity_ref.id,
            alert.observation_missing,
        )

        # 1. Feedback to WorkingConceptStore: apply evaluated lifecycle transition
        if self._concept_store and associated_concept_ref:
            concept = self._concept_store.get_concept(associated_concept_ref.id)
            if concept is not None:
                effective_err = (
                    min(alert.surprise_score, 0.5)
                    if alert.observation_missing
                    else alert.surprise_score
                )
                next_state = self._concept_store._lifecycle_manager.evaluate_transition(
                    concept, prediction_error=effective_err
                )
                if next_state is not None and next_state != concept.lifecycle_state:
                    concept.transition_lifecycle(next_state)

        # 2. Feedback to SchemaInducer: separate missing observations from observed falsifications
        if self._schema_inducer and alert.applied_schema_id:
            schema = self._schema_inducer.get_schema(alert.applied_schema_id)
            if schema is not None:
                if alert.observation_missing:
                    schema.confounder_risk = min(1.0, schema.confounder_risk + 0.05)
                else:
                    schema.confounder_risk = min(1.0, schema.confounder_risk + 0.2)
                    schema.p_effect_given_do_action = max(
                        0.0, schema.p_effect_given_do_action - 0.25
                    )

        # 3. Formulate epistemic information-gathering goal proposal if surprise is severe
        if alert.surprise_score >= 0.5:
            return GoalProposal(
                proposal_id=f"goal_epistemic_explore_{uuid.uuid4().hex[:8]}",
                goal_intent="INSPECT_ENTITY",
                target_entity=alert.entity_ref,
                parameters={
                    "surprise_score": alert.surprise_score,
                    "position_error": alert.position_error,
                    "observation_missing": alert.observation_missing,
                    "property_mismatches": {
                        k: {"pred": str(v[0]), "obs": str(v[1])}
                        for k, v in alert.property_mismatches.items()
                    },
                },
                priority=alert.surprise_score,
            )

        return None
