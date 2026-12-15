"""World State Interpreter — Telemetry to Cognitive Belief Inference Pipeline.

Translates empirical sensor telemetry from DigitalTwinRegistry into structured cognitive
belief hypotheses, formal Pearl causal predicates, and HCIRSymbolicWorldTheory rules.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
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
        """Export belief hypothesis as an atomic HCIR CausalPredicate preserving epistemic confidence."""
        meta: dict[str, Any] = {"evidence_source": self.evidence_source}
        if self.observation_id is not None:
            meta["observation_id"] = self.observation_id
        return CausalPredicate(
            variable=f"{self.subject}_{self.predicate}",
            operator="==",
            value=self.value,
            target_entity=self.subject,
            confidence=self.confidence,
            metadata=meta,
        )


class WorldStateInterpreter:
    """Interprets raw empirical DigitalTwin telemetry into cognitive belief hypotheses."""

    def __init__(self, sensor_schema: Mapping[str, Mapping[str, Any]] | None = None) -> None:
        self._sensor_schema: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in (sensor_schema or {}).items()
        }

    def interpret_snapshot(self, snapshot: WorldStateSnapshot) -> list[InterpretedBeliefHypothesis]:
        """Analyze immutable WorldStateSnapshot and emit validated cognitive belief hypotheses."""
        hypotheses: list[InterpretedBeliefHypothesis] = []
        ev_src = f"snapshot_{snapshot.state_hash}"

        for var_name, raw_value in snapshot.variables.items():
            schema = self._sensor_schema.get(var_name)
            var_value = raw_value
            unit_mismatch = False
            if isinstance(raw_value, Mapping) and "value" in raw_value:
                var_value = raw_value["value"]
                expected_unit = schema.get("unit") if schema is not None else None
                actual_unit = raw_value.get("unit")
                if expected_unit and actual_unit and actual_unit != expected_unit:
                    unit_mismatch = True

            if unit_mismatch:
                hypotheses.append(
                    InterpretedBeliefHypothesis(
                        subject=var_name,
                        predicate="sensor_fault",
                        value="unit_mismatch",
                        confidence=0.0,
                        evidence_source=ev_src,
                    )
                )
                continue

            if var_value is None:
                hypotheses.append(
                    InterpretedBeliefHypothesis(
                        subject=var_name,
                        predicate="status",
                        value="unknown_missing",
                        confidence=0.0,
                        evidence_source=ev_src,
                    )
                )
                continue

            if isinstance(var_value, bool):
                hypotheses.append(
                    InterpretedBeliefHypothesis(
                        subject=var_name,
                        predicate="state",
                        value=var_value,
                        confidence=0.85 if schema is not None else 0.5,
                        evidence_source=ev_src,
                    )
                )
                continue

            if isinstance(var_value, (int, float)):
                fval = float(var_value)
                if not math.isfinite(fval):
                    hypotheses.append(
                        InterpretedBeliefHypothesis(
                            subject=var_name,
                            predicate="sensor_fault",
                            value="non_finite_reading",
                            confidence=0.0,
                            evidence_source=ev_src,
                        )
                    )
                    continue

                if schema is not None:
                    min_v = schema.get("min")
                    max_v = schema.get("max")
                    if (min_v is not None and fval < float(min_v)) or (
                        max_v is not None and fval > float(max_v)
                    ):
                        hypotheses.append(
                            InterpretedBeliefHypothesis(
                                subject=var_name,
                                predicate="status",
                                value="out_of_range",
                                confidence=0.85,
                                evidence_source=ev_src,
                            )
                        )
                    else:
                        hypotheses.append(
                            InterpretedBeliefHypothesis(
                                subject=var_name,
                                predicate="status",
                                value="nominal",
                                confidence=0.95,
                                evidence_source=ev_src,
                            )
                        )
                    continue

                lower_name = var_name.lower()
                if "temp" in lower_name:
                    if fval > 80.0:
                        hypotheses.append(
                            InterpretedBeliefHypothesis(
                                subject=var_name,
                                predicate="status",
                                value="overheating_warning",
                                confidence=0.88,
                                evidence_source=ev_src,
                            )
                        )
                    elif fval >= -50.0:
                        hypotheses.append(
                            InterpretedBeliefHypothesis(
                                subject=var_name,
                                predicate="status",
                                value="nominal",
                                confidence=0.95,
                                evidence_source=ev_src,
                            )
                        )
                    else:
                        hypotheses.append(
                            InterpretedBeliefHypothesis(
                                subject=var_name,
                                predicate="status",
                                value="out_of_range",
                                confidence=0.85,
                                evidence_source=ev_src,
                            )
                        )
                elif "vibration" in lower_name:
                    if fval > 0.05:
                        hypotheses.append(
                            InterpretedBeliefHypothesis(
                                subject=var_name,
                                predicate="anomaly",
                                value="excessive_vibration",
                                confidence=0.82,
                                evidence_source=ev_src,
                            )
                        )
                    elif fval >= 0.0:
                        hypotheses.append(
                            InterpretedBeliefHypothesis(
                                subject=var_name,
                                predicate="status",
                                value="nominal",
                                confidence=0.95,
                                evidence_source=ev_src,
                            )
                        )
                    else:
                        hypotheses.append(
                            InterpretedBeliefHypothesis(
                                subject=var_name,
                                predicate="sensor_fault",
                                value="negative_vibration",
                                confidence=0.0,
                                evidence_source=ev_src,
                            )
                        )
                else:
                    # Unconfigured sensor quantity: do not label nominal at 0.95 confidence
                    hypotheses.append(
                        InterpretedBeliefHypothesis(
                            subject=var_name,
                            predicate="status",
                            value="unknown_variable",
                            confidence=0.25,
                            evidence_source=ev_src,
                        )
                    )
                continue

            hypotheses.append(
                InterpretedBeliefHypothesis(
                    subject=var_name,
                    predicate="state",
                    value=str(var_value),
                    confidence=0.85 if schema is not None else 0.25,
                    evidence_source=ev_src,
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
        theory = HCIRSymbolicWorldTheory(world_id=snapshot.world_id)
        theory.causal_predicates.extend(self.export_causal_predicates(snapshot))
        return theory
