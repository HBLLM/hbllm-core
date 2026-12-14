from __future__ import annotations

import hashlib
import logging
import math
import uuid
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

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
        *,
        max_dedup_entries: int = 4096,
        commit_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> None:
        self._concept_store = concept_store
        self._schema_inducer = schema_inducer
        self._max_dedup_entries = max(1, int(max_dedup_entries))
        self._commit_fn = commit_fn
        self._assimilated_observations: OrderedDict[str, float] = OrderedDict()

    @staticmethod
    def _observation_key(alert: GroundingSurpriseAlert) -> str:
        if alert.timestamp > 0.0:
            mismatches = sorted((str(k), repr(v)) for k, v in alert.property_mismatches.items())
            raw = (
                f"{alert.entity_ref.id}|{alert.timestamp:.6f}|"
                f"{alert.applied_schema_id or ''}|{alert.observation_missing}|{mismatches}"
            )
            return hashlib.sha256(raw.encode("utf-8")).hexdigest()
        return f"alert_id:{alert.alert_id}"

    def _record_dedup_key(self, dedup_key: str, ts: float) -> None:
        self._assimilated_observations[dedup_key] = ts
        self._assimilated_observations.move_to_end(dedup_key)
        while len(self._assimilated_observations) > self._max_dedup_entries:
            self._assimilated_observations.popitem(last=False)

    def process_surprise_alert(
        self,
        alert: GroundingSurpriseAlert,
        associated_concept_ref: GroundedConceptRef | None = None,
        *,
        commit_fn: Callable[[dict[str, Any]], bool] | None = None,
    ) -> GoalProposal | None:
        """Processes a surprise alert transactionally, deduplicating on committed observation identity."""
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

        dedup_key = self._observation_key(alert)
        if dedup_key in self._assimilated_observations:
            logger.debug("Skipping duplicate surprise observation '%s'", dedup_key)
            return None

        logger.info(
            "Active inference assimilating surprise %.2f for %s (missing=%s)",
            alert.surprise_score,
            alert.entity_ref.id,
            alert.observation_missing,
        )

        # Stage all mutations first so failed commits leave Concept & Schema 100% untouched
        concept = (
            self._concept_store.get_concept(associated_concept_ref.id)
            if (self._concept_store and associated_concept_ref)
            else None
        )
        next_concept_state = None
        if concept is not None and self._concept_store is not None:
            effective_err = (
                min(alert.surprise_score, 0.5)
                if alert.observation_missing
                else alert.surprise_score
            )
            evaluated = self._concept_store._lifecycle_manager.evaluate_transition(
                concept, prediction_error=effective_err
            )
            if evaluated is not None and evaluated != concept.lifecycle_state:
                next_concept_state = evaluated

        schema = (
            self._schema_inducer.get_schema(alert.applied_schema_id)
            if (self._schema_inducer and alert.applied_schema_id)
            else None
        )
        target_schema_risk = None
        target_schema_prob = None
        if schema is not None:
            if alert.observation_missing:
                target_schema_risk = min(1.0, schema.confounder_risk + 0.05)
                target_schema_prob = schema.p_effect_given_do_action
            else:
                target_schema_risk = min(1.0, schema.confounder_risk + 0.2)
                target_schema_prob = max(0.0, schema.p_effect_given_do_action - 0.25)

        proposal: GoalProposal | None = None
        if alert.surprise_score >= 0.5:
            proposal = GoalProposal(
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

        active_commit = commit_fn if commit_fn is not None else self._commit_fn
        if active_commit is not None:
            staged_state = (
                next_concept_state.value
                if next_concept_state is not None
                else (concept.lifecycle_state.value if concept is not None else None)
            )
            revision_payload = {
                "observation_key": dedup_key,
                "entity_id": alert.entity_ref.id,
                "concept_state": staged_state,
                "schema_id": schema.schema_id if schema is not None else None,
                "confounder_risk": target_schema_risk,
                "p_effect_given_do_action": target_schema_prob,
            }
            if not active_commit(revision_payload):
                raise RuntimeError("Surprise assimilation revision commit returned False")

        # Apply committed state updates & mark observation consumed only after commit succeeds
        if concept is not None and next_concept_state is not None:
            concept.transition_lifecycle(next_concept_state)
        if schema is not None and target_schema_risk is not None and target_schema_prob is not None:
            schema.confounder_risk = target_schema_risk
            schema.p_effect_given_do_action = target_schema_prob
        self._record_dedup_key(dedup_key, alert.timestamp)
        return proposal
