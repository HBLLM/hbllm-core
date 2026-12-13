"""World State Interpreter — Telemetry to Cognitive Belief Inference Pipeline.

Translates empirical sensor telemetry from DigitalTwinRegistry into structured cognitive
belief hypotheses, formal Pearl causal predicates, and HCIRSymbolicWorldTheory rules.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.world.causal import HCIRSymbolicWorldTheory
from hbllm.hcir.world.causal_discovery import CausalPredicate
from hbllm.hcir.world.world_state_snapshot import WorldStateSnapshot

logger = logging.getLogger(__name__)


@dataclass
class InterpretedBeliefHypothesis:
    """Cognitive interpretation of empirical telemetry."""

    subject: str
    predicate: str
    value: Any
    confidence: float
    evidence_source: str = "sensor_telemetry"
    observation_id: str | None = None

    def to_causal_predicate(self) -> CausalPredicate:
        """Export belief hypothesis as a formal declarative HCIR CausalPredicate."""
        return CausalPredicate(
            variable=f"{self.subject}_{self.predicate}",
            operator="==",
            value=self.value,
            relation=self.evidence_source,
            target_entity=self.subject,
        )


class WorldStateInterpreter:
    """Interprets raw empirical DigitalTwin telemetry into cognitive belief hypotheses."""

    def interpret_snapshot(self, snapshot: WorldStateSnapshot) -> list[InterpretedBeliefHypothesis]:
        """Analyze immutable WorldStateSnapshot and emit cognitive belief hypotheses."""
        hypotheses: list[InterpretedBeliefHypothesis] = []

        for var_name, var_value in snapshot.variables.items():
            if isinstance(var_value, (int, float)):
                if "temp" in var_name.lower() and var_value > 80.0:
                    hypotheses.append(
                        InterpretedBeliefHypothesis(
                            subject=var_name,
                            predicate="status",
                            value="overheating_warning",
                            confidence=0.88,
                            evidence_source=f"snapshot_{snapshot.state_hash}",
                        )
                    )
                elif "vibration" in var_name.lower() and var_value > 0.05:
                    hypotheses.append(
                        InterpretedBeliefHypothesis(
                            subject=var_name,
                            predicate="anomaly",
                            value="excessive_vibration",
                            confidence=0.82,
                            evidence_source=f"snapshot_{snapshot.state_hash}",
                        )
                    )
                else:
                    hypotheses.append(
                        InterpretedBeliefHypothesis(
                            subject=var_name,
                            predicate="status",
                            value="nominal",
                            confidence=0.95,
                            evidence_source=f"snapshot_{snapshot.state_hash}",
                        )
                    )
            else:
                hypotheses.append(
                    InterpretedBeliefHypothesis(
                        subject=var_name,
                        predicate="state",
                        value=str(var_value),
                        confidence=0.90,
                        evidence_source=f"snapshot_{snapshot.state_hash}",
                    )
                )

        logger.debug(
            "Interpreted snapshot %s into %d belief hypotheses",
            snapshot.state_hash,
            len(hypotheses),
        )
        return hypotheses

    def export_causal_predicates(self, snapshot: WorldStateSnapshot) -> list[CausalPredicate]:
        """Export all interpreted telemetry hypotheses as declarative causal predicates."""
        hypotheses = self.interpret_snapshot(snapshot)
        return [h.to_causal_predicate() for h in hypotheses]

    def to_world_theory(self, snapshot: WorldStateSnapshot) -> HCIRSymbolicWorldTheory:
        """Synthesize an empirical HCIRSymbolicWorldTheory from snapshot telemetry."""
        theory = HCIRSymbolicWorldTheory()
        theory.goal_predicates.extend(self.export_causal_predicates(snapshot))
        return theory
