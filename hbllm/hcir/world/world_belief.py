"""World Belief Graph — Cognitive World Belief Container.

Maintains cognitive beliefs, evidence sources, and certainty levels about the world.
Strict invariant: WorldBeliefGraph CANNOT directly mutate DigitalTwinRegistry.
Beliefs and state mutations are proposed as transactional operations or lifted to CausalPredicates.
"""

from __future__ import annotations

import logging
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.world.causal_discovery import CausalPredicate
from hbllm.hcir.world.world_state_interpreter import InterpretedBeliefHypothesis

if TYPE_CHECKING:
    from hbllm.hcir.world.causal import HCIRSymbolicWorldTheory

logger = logging.getLogger(__name__)


@dataclass
class WorldBeliefNode:
    """Individual cognitive belief held by HCIR about a world subject."""

    belief_id: str
    subject: str
    predicate: str = "has_state"
    value: Any = None
    confidence: float = 0.9
    evidence_sources: list[str] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)
    is_latent: bool = False
    distribution: dict[str, float] = field(default_factory=dict)
    contradicted: bool = False

    def update_distribution(self, likelihoods: dict[str, float]) -> dict[str, float]:
        """Perform normalized Bayesian posterior update on discrete state distribution."""
        validated: dict[str, float] = {}
        for k, raw_lh in likelihoods.items():
            lh = float(raw_lh)
            if not math.isfinite(lh) or lh < 0.0:
                raise ValueError(
                    f"Likelihood for state {k!r} must be finite and non-negative, got {raw_lh!r}"
                )
            validated[str(k)] = lh

        if not self.distribution or self.contradicted or sum(self.distribution.values()) <= 0.0:
            total = sum(validated.values())
            if total > 0.0:
                self.distribution = {k: v / total for k, v in validated.items()}
                map_state = max(self.distribution.items(), key=lambda x: x[1])
                self.value = map_state[0]
                self.confidence = map_state[1]
                self.contradicted = False
            else:
                self.distribution = {k: 0.0 for k in validated}
                self.value = None
                self.confidence = 0.0
                self.contradicted = True
            self.last_updated = time.time()
            return self.distribution

        unnormalized = {
            state: prior * validated.get(state, 1.0) for state, prior in self.distribution.items()
        }
        total = sum(unnormalized.values())
        if total > 0.0:
            self.distribution = {k: v / total for k, v in unnormalized.items()}
            map_state = max(self.distribution.items(), key=lambda x: x[1])
            self.value = map_state[0]
            self.confidence = map_state[1]
            self.contradicted = False
        else:
            # Zero total likelihood indicates unresolved contradiction rather than valid MAP.
            self.distribution = {k: 0.0 for k in unnormalized}
            self.value = None
            self.confidence = 0.0
            self.contradicted = True
        self.last_updated = time.time()
        return self.distribution

    def to_causal_predicate(self) -> CausalPredicate:
        """Export belief node as a declarative Pearl causal predicate."""
        return CausalPredicate(
            variable=f"{self.subject}_{self.predicate}",
            operator="==",
            value=self.value,
            relation=",".join(self.evidence_sources) if self.evidence_sources else "belief",
            target_entity=self.subject,
        )

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transaction updating cognitive belief node."""
        dist_copy = dict(self.distribution)
        return [
            TransactionOperation(
                op=TransactionOp.UPSERT_NODE,
                node_id=self.belief_id,
                node_data={
                    "id": self.belief_id,
                    "node_type": "belief",
                    "category": "reasoning",
                    "claim": f"{self.subject} {self.predicate} {self.value}",
                    "belief_id": self.belief_id,
                    "subject": self.subject,
                    "predicate": self.predicate,
                    "value": self.value,
                    "confidence": self.confidence,
                    "epistemic_confidence": self.confidence,
                    "distribution": dist_copy,
                    "contradicted": self.contradicted,
                    "evidence_sources": list(self.evidence_sources),
                    "is_latent": self.is_latent,
                    "last_updated": self.last_updated,
                    "properties": {
                        "belief_id": self.belief_id,
                        "subject": self.subject,
                        "predicate": self.predicate,
                        "value": self.value,
                        "confidence": self.confidence,
                        "distribution": dist_copy,
                        "contradicted": self.contradicted,
                        "is_latent": self.is_latent,
                        "last_updated": self.last_updated,
                    },
                },
            )
        ]

    @classmethod
    def from_node_data(cls, node_data: dict[str, Any]) -> WorldBeliefNode:
        """Rehydrate a WorldBeliefNode (including full posterior distribution) from HCIR payload."""
        raw_props = node_data.get("properties")
        props = raw_props if isinstance(raw_props, dict) else {}
        raw_dist = node_data.get("distribution")
        if not isinstance(raw_dist, dict):
            raw_dist = props.get("distribution")
        dist = {str(k): float(v) for k, v in raw_dist.items()} if isinstance(raw_dist, dict) else {}
        raw_conf = node_data.get("confidence")
        if raw_conf is None:
            raw_conf = node_data.get("epistemic_confidence")
        if raw_conf is None:
            raw_conf = props.get("confidence", 0.9)
        raw_val = node_data["value"] if "value" in node_data else props.get("value")
        return cls(
            belief_id=str(
                node_data.get("belief_id") or props.get("belief_id") or node_data.get("id") or ""
            ),
            subject=str(node_data.get("subject") or props.get("subject") or ""),
            predicate=str(node_data.get("predicate") or props.get("predicate") or "has_state"),
            value=raw_val,
            confidence=float(raw_conf),
            evidence_sources=list(node_data.get("evidence_sources") or []),
            last_updated=float(
                node_data.get("last_updated") or props.get("last_updated") or time.time()
            ),
            is_latent=bool(node_data.get("is_latent", props.get("is_latent", False))),
            distribution=dist,
            contradicted=bool(node_data.get("contradicted", props.get("contradicted", False))),
        )


class WorldBeliefGraph:
    """Graph container for higher-order cognitive world beliefs.

    Usage::

        belief_graph = WorldBeliefGraph(world_id="factory_a")
        belief_graph.add_belief(WorldBeliefNode(...))
    """

    def __init__(self, world_id: str = "default_world") -> None:
        self.world_id = world_id
        self._beliefs: dict[str, WorldBeliefNode] = {}
        self._seen_hypotheses: deque[tuple[str, str, str]] = deque()
        self._seen_hypothesis_set: set[tuple[str, str, str]] = set()
        self._max_seen_hypotheses: int = 4096

    def add_belief(self, belief: WorldBeliefNode) -> None:
        """Add or update a cognitive belief. Does NOT mutate DigitalTwinRegistry."""
        self._beliefs[belief.belief_id] = belief
        logger.debug(
            "WorldBeliefGraph [%s] added belief '%s' (%s %s %s)",
            self.world_id,
            belief.belief_id,
            belief.subject,
            belief.predicate,
            belief.value,
        )

    def ingest_hypotheses(self, hypotheses: list[InterpretedBeliefHypothesis]) -> None:
        """Incorporate interpreted hypotheses into belief graph without dropping provenance."""
        for hyp in hypotheses:
            belief_id = f"b_{hyp.subject}_{hyp.predicate}"
            if hyp.observation_id:
                dedup_sig: tuple[str, str, str] | None = (
                    belief_id,
                    f"obs:{hyp.observation_id}",
                    "",
                )
            elif hyp.evidence_source:
                dedup_sig = (belief_id, hyp.evidence_source, repr(hyp.value))
            else:
                dedup_sig = None
            if dedup_sig is not None:
                if dedup_sig in self._seen_hypothesis_set:
                    continue
                if len(self._seen_hypotheses) >= self._max_seen_hypotheses:
                    evicted = self._seen_hypotheses.popleft()
                    self._seen_hypothesis_set.discard(evicted)
                self._seen_hypotheses.append(dedup_sig)
                self._seen_hypothesis_set.add(dedup_sig)
            existing = self._beliefs.get(belief_id)
            sources = list(existing.evidence_sources) if existing is not None else []
            if hyp.evidence_source and hyp.evidence_source not in sources:
                sources.append(hyp.evidence_source)

            dist: dict[str, float] = (
                dict(existing.distribution)
                if existing is not None and existing.distribution
                else {}
            )
            if existing is not None and not dist and existing.value is not None:
                dist[str(existing.value)] = max(0.0, min(1.0, float(existing.confidence)))

            val_key = str(hyp.value)
            hyp_conf = max(0.0, min(1.0, float(hyp.confidence)))
            if dist:
                # Merge competing alternative mass and renormalize rather than erasing prior beliefs.
                dist[val_key] = dist.get(val_key, 0.0) + hyp_conf
                tot = sum(dist.values())
                if tot > 0.0:
                    dist = {k: v / tot for k, v in dist.items()}
                best_k, best_p = max(dist.items(), key=lambda kv: kv[1])
                eff_val: Any = (
                    hyp.value
                    if best_k == val_key
                    else (
                        existing.value
                        if existing is not None and best_k == str(existing.value)
                        else best_k
                    )
                )
                eff_conf = best_p
            else:
                dist = {val_key: 1.0} if hyp.value is not None else {}
                eff_val = hyp.value
                eff_conf = hyp_conf

            self._beliefs[belief_id] = WorldBeliefNode(
                belief_id=belief_id,
                subject=hyp.subject,
                predicate=hyp.predicate,
                value=eff_val,
                confidence=eff_conf,
                evidence_sources=sources,
                last_updated=time.time(),
                distribution=dist,
            )

    def get_belief(self, belief_id: str) -> WorldBeliefNode | None:
        """Retrieve belief by ID."""
        return self._beliefs.get(belief_id)

    def get_beliefs_for_subject(self, subject: str) -> list[WorldBeliefNode]:
        """Retrieve all beliefs targeting a specific subject."""
        return [b for b in self._beliefs.values() if b.subject == subject]

    def get_latent_beliefs(self) -> list[WorldBeliefNode]:
        """Retrieve all active latent variable beliefs."""
        return [b for b in self._beliefs.values() if b.is_latent]

    def all_beliefs(self) -> list[WorldBeliefNode]:
        """Retrieve all beliefs in the graph."""
        return list(self._beliefs.values())

    def export_causal_predicates(self) -> list[CausalPredicate]:
        """Export all beliefs as declarative causal predicates."""
        return [b.to_causal_predicate() for b in self._beliefs.values()]

    def to_transaction_operations(self) -> list[TransactionOperation]:
        """Propose atomic HCIR transactions persisting the belief graph."""
        ops: list[TransactionOperation] = []
        for b in self._beliefs.values():
            ops.extend(b.to_transaction_operations())
        return ops

    def to_world_theory(self) -> HCIRSymbolicWorldTheory:
        """Synthesize an empirical HCIRSymbolicWorldTheory from current beliefs."""
        from hbllm.hcir.world.causal import HCIRSymbolicWorldTheory

        theory = HCIRSymbolicWorldTheory()
        theory.goal_predicates.extend(self.export_causal_predicates())
        return theory
