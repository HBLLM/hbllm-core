"""
Causal Operator — CausalGraph traversal & identifiability analysis.

Discovers causal chains in the frozen HCIR view by following CAUSES edges
with explicit support for conjunctive AND-hyperedges, temporal lag consistency,
backdoor confounder checks, convergent path fusion, deterministic sorted
traversal, and typed causal vs associational conclusions.

Independence Level: L1 (no LLM)
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from hbllm.hcir.graph import (
    EventNode,
    HCIREdge,
    HCIREdgeType,
)
from hbllm.hcir.reasoning.operators.base import (
    CanonicalConclusionIdentity,
    CognitiveContext,
    CognitiveResult,
    ConclusionKind,
    EpistemicTruthValue,
    ProblemType,
    ProvenanceChain,
    ReasoningProblem,
    ResourceCost,
    ResultStatus,
    TypedConclusion,
    sanitize_unit_float,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _CausalLink:
    """Single directed hyperedge transition from source(s) to target."""

    edge_id: str
    sources: tuple[str, ...]
    target: str
    weight: float
    conjunctive: bool
    factors: tuple[str, ...]
    lag_valid: bool


class CausalOperator:
    """Multi-hop causal chain discovery over HCIR edges.

    Respects conjunctive AND-hyperedges (`{A, B} -> C` requires all sources to
    be active rather than firing on `A` alone), checks backdoor confounders and
    temporal precedence, separates heuristic path scores from identified causal
    claims, and bounds queue expansions deterministically.
    """

    def __init__(
        self,
        max_depth: int = 4,
        min_probability: float = 0.2,
        top_k: int = 5,
    ) -> None:
        self._max_depth = max_depth
        self._min_probability = min_probability
        self._top_k = top_k

    @property
    def operator_id(self) -> str:
        return "causal"

    @property
    def operator_name(self) -> str:
        return "Causal Chain Discovery Engine"

    @property
    def prerequisites(self) -> tuple[str, ...]:
        return ()

    def can_handle(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> float:
        type_scores: dict[ProblemType, float] = {
            ProblemType.CAUSAL: 0.95,
            ProblemType.EXPLANATION: 0.6,
            ProblemType.DIAGNOSIS: 0.7,
            ProblemType.PREDICTION: 0.4,
            ProblemType.COUNTERFACTUAL: 0.3,
        }
        base = type_scores.get(problem.problem_type, 0.05)

        view = context.graph_view
        causal_edge_count = sum(
            1
            for eid in sorted(view.all_edge_ids())
            if (e := view.get_edge(eid)) is not None and e.edge_type == HCIREdgeType.CAUSES
        )
        if causal_edge_count == 0:
            return 0.0

        return min(1.0, base + min(0.3, causal_edge_count * 0.05))

    def estimated_cost(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> ResourceCost:
        n = context.graph_view.node_count
        e = context.graph_view.edge_count
        return ResourceCost(
            wall_clock_ms=max(2.0, (n + e) * 0.2),
            nodes_read=n,
            edges_read=e,
        )

    @staticmethod
    def _event_lag_valid(view: Any, src_id: str, tgt_id: str) -> bool:
        src_node = view.get_node(src_id)
        tgt_node = view.get_node(tgt_id)
        if isinstance(src_node, EventNode) and isinstance(tgt_node, EventNode):
            if (
                src_node.event_timestamp is not None
                and tgt_node.event_timestamp is not None
                and src_node.event_timestamp > tgt_node.event_timestamp
            ):
                return False
        return True

    def execute(
        self,
        problem: ReasoningProblem,
        context: CognitiveContext,
    ) -> CognitiveResult:
        """Discover causal chains in the frozen HCIR view with identifiability checks."""
        start = time.time()
        view = context.graph_view

        causal_adj: dict[str, list[_CausalLink]] = {}
        parents_of: dict[str, set[str]] = {}
        children_of: dict[str, set[str]] = {}

        for eid in sorted(view.all_edge_ids()):
            edge = view.get_edge(eid)
            if edge is None or edge.edge_type != HCIREdgeType.CAUSES:
                continue
            props = edge.properties if isinstance(getattr(edge, "properties", None), dict) else {}
            factors = tuple(str(f) for f in (props.get("factors") or ()) if str(f).strip())
            conj_mode = str(props.get("conjunction", "and")).strip().lower()
            weight = sanitize_unit_float(edge.weight, default=0.5, field_name="causal.edge.weight")
            if weight <= 0.0:
                continue

            sources = tuple(sorted(edge.sources))
            is_conj = len(sources) > 1 and conj_mode != "or"
            for tgt in sorted(edge.targets):
                parents_of.setdefault(tgt, set()).update(sources)
                for src in sources:
                    children_of.setdefault(src, set()).add(tgt)
                    lag_ok = all(self._event_lag_valid(view, s, tgt) for s in sources)
                    causal_adj.setdefault(src, []).append(
                        _CausalLink(
                            edge_id=eid,
                            sources=sources,
                            target=tgt,
                            weight=weight,
                            conjunctive=is_conj,
                            factors=factors,
                            lag_valid=lag_ok,
                        )
                    )

        if not causal_adj:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                metadata={"reason": "No causal edges in view"},
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                ),
            )

        for src in causal_adj:
            causal_adj[src].sort(key=lambda lk: (-lk.weight, lk.target, lk.edge_id))

        start_nodes = sorted(
            set(problem.focus_node_ids) if problem.focus_node_ids else set(causal_adj.keys())
        )
        active_context_nodes: set[str] = set(problem.focus_node_ids) | set(
            problem.evidence_node_ids
        )
        if not active_context_nodes:
            active_context_nodes = set(causal_adj.keys())

        def _ancestors(node_id: str) -> set[str]:
            seen: set[str] = set()
            q = deque(sorted(parents_of.get(node_id, ())))
            while q and len(seen) < 64:
                cur = q.popleft()
                if cur in seen:
                    continue
                seen.add(cur)
                for p in sorted(parents_of.get(cur, ())):
                    if p not in seen:
                        q.append(p)
            return seen

        all_chains: list[dict[str, Any]] = []
        unfulfilled_hyperedges: list[dict[str, Any]] = []
        max_expansions = max(256, int(context.budget.simulation_steps) * 20)
        expansions = 0

        for start_id in start_nodes:
            if start_id not in causal_adj:
                continue

            queue: deque[tuple[str, list[str], float, list[str], set[str]]] = deque()
            initial_active = set(active_context_nodes) | {start_id}
            queue.append((start_id, [start_id], 1.0, [], initial_active))

            while queue and expansions < max_expansions:
                expansions += 1
                current, path, prob, chain_factors, active_set = queue.popleft()

                if len(path) > 1:
                    source_root = path[0]
                    confounders = sorted(
                        (_ancestors(source_root) & _ancestors(current)) - set(path)
                    )
                    is_identified = len(confounders) == 0
                    all_chains.append(
                        {
                            "source": source_root,
                            "target": current,
                            "path": list(path),
                            "depth": len(path) - 1,
                            "probability": prob,
                            "heuristic_score": prob,
                            "identifiability": (
                                "identified_effect" if is_identified else "confounded_backdoor"
                            ),
                            "confounders": confounders,
                            **(
                                {"factors": list(dict.fromkeys(chain_factors))}
                                if chain_factors
                                else {}
                            ),
                        }
                    )

                if len(path) - 1 >= self._max_depth:
                    continue

                for link in causal_adj.get(current, ()):
                    if not link.lag_valid:
                        continue
                    if link.target in path:
                        continue
                    if link.conjunctive:
                        missing = [s for s in link.sources if s not in active_set]
                        if missing:
                            unfulfilled_hyperedges.append(
                                {
                                    "edge_id": link.edge_id,
                                    "present_source": current,
                                    "missing_co_causes": missing,
                                    "target": link.target,
                                }
                            )
                            continue

                    new_prob = sanitize_unit_float(prob * link.weight, default=0.0)
                    if new_prob >= self._min_probability:
                        next_factors = [*chain_factors, *link.factors]
                        next_active = active_set | {link.target}
                        queue.append(
                            (link.target, [*path, link.target], new_prob, next_factors, next_active)
                        )

        if not all_chains:
            return CognitiveResult(
                status=ResultStatus.NO_RESULT,
                operator_id=self.operator_id,
                conclusions={
                    "chains_found": 0,
                    "blocked_conjunctive_hyperedges": unfulfilled_hyperedges,
                },
                metadata={
                    "reason": (
                        "Conjunctive hyperedge co-causes unsatisfied or no chain above probability threshold"
                        if unfulfilled_hyperedges
                        else "No causal chains above probability threshold"
                    )
                },
                resource_cost=ResourceCost(
                    wall_clock_ms=(time.time() - start) * 1000,
                    nodes_read=view.node_count,
                    edges_read=view.edge_count,
                ),
            )

        # Deterministic convergent pair fusion via noisy-OR bounded in [0, 1]
        pair_groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for ch in all_chains:
            pair_groups.setdefault((ch["source"], ch["target"]), []).append(ch)
        for pair_key, group in pair_groups.items():
            if len(group) > 1:
                surviving = 1.0
                for g in group:
                    surviving *= 1.0 - max(0.0, min(1.0, g["probability"]))
                fused = max(0.0, min(1.0, 1.0 - surviving))
                for g in group:
                    g["convergent_probability"] = fused

        all_chains.sort(key=lambda c: (-c["probability"], c["depth"], tuple(c["path"])))
        top_chains = all_chains[: self._top_k]

        proposed_ops: list[TransactionOperation] = []
        provenance_chains: list[ProvenanceChain] = []
        evidence_refs: list[str] = []
        typed_conclusions: list[TypedConclusion] = []

        for chain in top_chains:
            is_identified = chain["identifiability"] == "identified_effect"
            eff_prob = sanitize_unit_float(
                chain.get("convergent_probability", chain["probability"]), default=0.0
            )
            if chain["depth"] > 1 and is_identified:
                edge = HCIREdge(
                    edge_type=HCIREdgeType.CAUSES,
                    sources=[chain["source"]],
                    targets=[chain["target"]],
                    weight=eff_prob,
                    properties={
                        "origin": "causal_transitivity",
                        "chain_depth": chain["depth"],
                        "path": chain["path"],
                        "identifiability": chain["identifiability"],
                        **({"factors": chain["factors"]} if "factors" in chain else {}),
                    },
                    provenance=Provenance(
                        created_by=self.operator_id,
                        source_type="inferred",
                        reason=f"Transitive causal chain: {' -> '.join(chain['path'])}",
                    ),
                )
                tx_op = TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge_data=edge.model_dump(),
                )
                proposed_ops.append(tx_op)
                tx_tuple: tuple[TransactionOperation, ...] = (tx_op,)
            else:
                tx_tuple = ()

            typed_conclusions.append(
                TypedConclusion(
                    identity=CanonicalConclusionIdentity(
                        subject=chain["source"],
                        predicate="causes",
                        object_value=chain["target"],
                        polarity=True,
                        modality="causal" if is_identified else "associational",
                        authority="inferred" if is_identified else "hypothesis",
                    ),
                    truth_value=(
                        EpistemicTruthValue.TRUE if is_identified else EpistemicTruthValue.UNKNOWN
                    ),
                    kind=(
                        ConclusionKind.CAUSAL_CLAIM if is_identified else ConclusionKind.HYPOTHESIS
                    ),
                    confidence=eff_prob if is_identified else eff_prob * 0.6,
                    probability=eff_prob,
                    evidence_ids=tuple(chain["path"]),
                    operator_id=self.operator_id,
                    proposed_transitions=tx_tuple,
                    metadata=(
                        ("identifiability", chain["identifiability"]),
                        ("confounders", tuple(chain["confounders"])),
                    ),
                )
            )

            steps = [
                f"Chain: {' -> '.join(chain['path'])}",
                f"Depth: {chain['depth']}",
                f"Heuristic path score: {chain['heuristic_score']:.3f}",
                f"Identifiability: {chain['identifiability']}",
            ]
            if chain["confounders"]:
                steps.append(f"Detected backdoor confounders: {', '.join(chain['confounders'])}")
            if "factors" in chain:
                steps.append(f"Factors: {', '.join(chain['factors'])}")

            provenance_chains.append(
                ProvenanceChain(
                    conclusion=f"{chain['source']} causes {chain['target']}",
                    evidence_node_ids=chain["path"],
                    operator_id=self.operator_id,
                    reasoning_steps=steps,
                    confidence=eff_prob,
                )
            )
            evidence_refs.extend(chain["path"])

        evidence_refs = list(dict.fromkeys(evidence_refs))
        elapsed_ms = (time.time() - start) * 1000

        return CognitiveResult(
            status=ResultStatus.SUCCESS,
            conclusions={
                "chains_found": len(all_chains),
                "blocked_conjunctive_hyperedges": unfulfilled_hyperedges,
                "top_chains": [
                    {
                        "source": c["source"],
                        "target": c["target"],
                        "depth": c["depth"],
                        "probability": round(c.get("convergent_probability", c["probability"]), 4),
                        "heuristic_score": round(c["heuristic_score"], 4),
                        "identifiability": c["identifiability"],
                        "confounders": c["confounders"],
                        "path": c["path"],
                        **({"factors": c["factors"]} if "factors" in c else {}),
                    }
                    for c in top_chains
                ],
            },
            typed_conclusions=typed_conclusions,
            confidence=top_chains[0]["probability"] if top_chains else 0.0,
            evidence_refs=evidence_refs,
            proposed_transitions=proposed_ops,
            provenance_chains=provenance_chains,
            operator_id=self.operator_id,
            resource_cost=ResourceCost(
                wall_clock_ms=elapsed_ms,
                nodes_read=view.node_count,
                edges_read=view.edge_count,
            ),
        )
