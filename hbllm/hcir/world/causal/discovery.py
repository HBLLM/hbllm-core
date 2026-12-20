"""Active Interventional Causal Discovery Engine for HCIR World Kernel."""

from __future__ import annotations

import copy
import hashlib
import logging
import math
import threading
import uuid
import weakref
from collections.abc import Sequence
from enum import Enum
from typing import Any

from hbllm.hcir.world.causal.mediation import (
    CausalMediationResult,
    MediationIdentifiabilityAssumptions,
)
from hbllm.hcir.world.causal.predicates import (
    BeliefTransitionEvent,
    BeliefTransitionType,
    CausalEvidenceRecord,
    CausalHypothesis,
    CausalOutcomeType,
    CausalPredicate,
    LogicOperator,
)
from hbllm.hcir.world.world_causal import CausalEdgeType, WorldCausalGraph

logger = logging.getLogger(__name__)

_WORKSPACE_LOCKS_GUARD = threading.Lock()
_WORKSPACE_LOCKS: dict[int, threading.RLock] = {}


def _get_workspace_lock(workspace: Any) -> threading.RLock:
    """Return canonical re-entrant lock keyed by authoritative workspace instance."""
    ws_key = id(workspace)
    with _WORKSPACE_LOCKS_GUARD:
        lock = _WORKSPACE_LOCKS.get(ws_key)
        if lock is None:
            lock = threading.RLock()
            _WORKSPACE_LOCKS[ws_key] = lock
            try:
                weakref.finalize(workspace, _WORKSPACE_LOCKS.pop, ws_key, None)
            except TypeError:
                pass
        return lock


class BaseCausalDiscoveryEngine:
    """Domain-agnostic causal discovery engine using active interventional contrastive inference."""

    def __init__(
        self,
        causal_graph: WorldCausalGraph | None = None,
        *,
        tenant_id: str = "default",
        world_id: str = "default",
        principal_id: str = "",
    ) -> None:
        self.causal_graph = causal_graph or WorldCausalGraph()
        self.tenant_id = str(tenant_id or "default")
        self.world_id = str(world_id or "default")
        self.principal_id = str(principal_id or "")
        self.hypotheses: list[CausalHypothesis] = []
        self.belief_history: list[BeliefTransitionEvent] = []
        self.interventions_count: int = 0
        self.confirmed_causal_rules: list[dict[str, Any]] = []
        self._evidence_ledger: dict[str, CausalEvidenceRecord] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _hypothesis_node_id(
        tenant_id: str,
        world_id: str,
        hypothesis_id: str,
        *,
        principal_id: str = "",
        shared: bool = False,
    ) -> str:
        """Return principal-private (default) or explicitly shared persistent hypothesis node ID."""
        scope_principal = "__shared__" if shared else str(principal_id or "")
        digest = hashlib.sha256(
            f"{tenant_id}:{world_id}:{scope_principal}:{hypothesis_id}".encode()
        ).hexdigest()[:24]
        return f"causal_hyp_{digest}"

    @staticmethod
    def _authorize_hypothesis_access(
        h_node: Any,
        *,
        tenant_id: str,
        world_id: str,
        principal_id: str,
        hypothesis_id: str,
    ) -> None:
        """Enforce principal-private hypothesis access control unless explicitly shared."""
        props = h_node.properties if isinstance(h_node.properties, dict) else {}
        node_tenant = str(h_node.scope.tenant_id or "default")
        if node_tenant != tenant_id:
            raise PermissionError(
                f"Unauthorized causal hypothesis access across tenant boundary "
                f"({principal_id!r}/{tenant_id!r} -> {hypothesis_id!r})"
            )
        node_world = str(props.get("world_id", ""))
        if node_world and node_world != world_id:
            raise PermissionError(
                f"Unauthorized causal hypothesis access across world boundary "
                f"({world_id!r} -> {node_world!r})"
            )
        is_shared = bool(props.get("shared", False))
        owner = str(props.get("principal_id", "") or props.get("owner_principal", "") or "")
        if not is_shared and owner and owner != principal_id:
            raise PermissionError(
                f"Unauthorized causal hypothesis access: principal {principal_id!r} "
                f"cannot access private hypothesis {hypothesis_id!r} owned by {owner!r}"
            )

    @staticmethod
    def _validate_typed_outcome(
        probe_result: dict[str, Any],
    ) -> tuple[CausalOutcomeType, bool | None]:
        """Strictly validate ``did_move`` and ``outcome_type`` and reject contradictions."""
        raw_did_move = probe_result.get("did_move")
        raw_outcome_type = probe_result.get("outcome_type")

        if raw_did_move is not None and not isinstance(raw_did_move, bool):
            raise ValueError(
                f"Causal probe 'did_move' must be strictly bool or None, got {type(raw_did_move).__name__}: {raw_did_move!r}"
            )

        parsed_outcome: CausalOutcomeType | None = None
        if raw_outcome_type is not None:
            if isinstance(raw_outcome_type, CausalOutcomeType):
                parsed_outcome = raw_outcome_type
            elif isinstance(raw_outcome_type, str):
                try:
                    parsed_outcome = CausalOutcomeType(raw_outcome_type)
                except ValueError as exc:
                    raise ValueError(f"Invalid CausalOutcomeType: {raw_outcome_type!r}") from exc
            else:
                raise ValueError(
                    f"Invalid CausalOutcomeType type: {type(raw_outcome_type).__name__}"
                )

        if parsed_outcome is None:
            if raw_did_move is None:
                return CausalOutcomeType.UNOBSERVED, None
            return (
                CausalOutcomeType.OBSERVED_EFFECT if raw_did_move else CausalOutcomeType.NO_EFFECT,
                raw_did_move,
            )

        if parsed_outcome in (CausalOutcomeType.UNOBSERVED, CausalOutcomeType.AMBIGUOUS):
            if raw_did_move is not None:
                raise ValueError(
                    f"Contradictory causal outcome: outcome_type={parsed_outcome.value!r} "
                    f"cannot accompany did_move={raw_did_move!r}"
                )
            return parsed_outcome, None
        if parsed_outcome == CausalOutcomeType.OBSERVED_EFFECT:
            if raw_did_move is False:
                raise ValueError(
                    "Contradictory causal outcome: outcome_type='observed_effect' with did_move=False"
                )
            return parsed_outcome, True
        if parsed_outcome == CausalOutcomeType.NO_EFFECT:
            if raw_did_move is True:
                raise ValueError(
                    "Contradictory causal outcome: outcome_type='no_effect' with did_move=True"
                )
            return parsed_outcome, False
        # CausalOutcomeType.COUNTEREXAMPLE requires explicit boolean direction.
        if raw_did_move is None:
            raise ValueError(
                "Causal outcome_type='counterexample' requires explicit boolean 'did_move'"
            )
        return parsed_outcome, raw_did_move

    def _resolve_authoritative_scope(
        self,
        *,
        workspace: Any | None,
        tenant_id: str | None,
        world_id: str | None,
        principal_id: str | None,
    ) -> tuple[str, str, str]:
        ws_tenant: str | None = None
        if workspace is not None:
            raw_ws_tenant = workspace.tenant_id
            if raw_ws_tenant:
                ws_tenant = str(raw_ws_tenant)
        if ws_tenant and tenant_id is not None and str(tenant_id) != ws_tenant:
            raise ValueError(
                f"Authoritative causal evidence scope mismatch: caller tenant_id "
                f"{tenant_id!r} != workspace tenant_id {ws_tenant!r}"
            )
        eff_tenant = ws_tenant or (str(tenant_id) if tenant_id is not None else self.tenant_id)
        eff_world = str(world_id) if world_id is not None else self.world_id
        eff_principal = str(principal_id) if principal_id is not None else self.principal_id
        return eff_tenant, eff_world, eff_principal

    def _check_existing_evidence_conflict(
        self,
        record: CausalEvidenceRecord,
        workspace: Any | None,
    ) -> CausalEvidenceRecord | None:
        """Return existing matching record or raise ValueError on conflicting payload."""
        existing = self._evidence_ledger.get(record.scoped_key())
        if existing is not None:
            if existing.conflicts_with(record):
                raise ValueError(
                    f"Conflicting causal evidence payload for identity {record.scoped_key()!r}"
                )
            return existing
        if workspace is not None:
            node = workspace.graph.get_node(record.storage_node_id())
            if node is not None and isinstance(node.properties, dict):
                persisted = CausalEvidenceRecord.from_dict(node.properties)
                if persisted.conflicts_with(record):
                    raise ValueError(
                        f"Conflicting persisted causal evidence payload for identity "
                        f"{record.scoped_key()!r}"
                    )
                self._evidence_ledger[persisted.scoped_key()] = persisted
                return persisted
        return None

    def persist_evidence_to_workspace(
        self,
        workspace: Any,
        record: CausalEvidenceRecord,
        hypothesis_id: str,
    ) -> bool:
        """Persist a scoped causal evidence identity transactionally into HCIR."""
        from hbllm.hcir.nodes import EvidenceNode
        from hbllm.hcir.transactions import TransactionOp, TransactionOperation
        from hbllm.hcir.types import Scope

        ev_node = EvidenceNode(
            id=record.storage_node_id(),
            claim_id=hypothesis_id,
            source_uri=record.scoped_key(),
            scope=Scope(tenant_id=record.tenant_id),
            properties=record.to_dict(),
        )
        tx = workspace.commit_operations(
            [
                TransactionOperation(
                    op=TransactionOp.UPSERT_NODE,
                    node_id=ev_node.id,
                    node_data=ev_node.model_dump(),
                )
            ],
            author="causal_discovery",
        )
        return bool(tx.is_committed)

    def restore_from_workspace(
        self,
        workspace: Any,
        *,
        hypotheses: Sequence[CausalHypothesis] | None = None,
        tenant_id: str | None = None,
        world_id: str | None = None,
        principal_id: str | None = None,
    ) -> int:
        """Restore durable evidence ledger and hypothesis replay state for authoritative scope."""
        from hbllm.hcir.nodes import HCIRNodeType

        eff_tenant, eff_world, eff_principal = self._resolve_authoritative_scope(
            workspace=workspace,
            tenant_id=tenant_id,
            world_id=world_id,
            principal_id=principal_id,
        )
        ws_lock = _get_workspace_lock(workspace)
        restored = 0
        with ws_lock, self._lock:
            for node in workspace.graph.nodes_by_type(HCIRNodeType.EVIDENCE):
                props = node.properties if isinstance(node.properties, dict) else {}
                if "evidence_id" not in props or "payload_digest" not in props:
                    continue
                rec = CausalEvidenceRecord.from_dict(props)
                if rec.tenant_id != eff_tenant or rec.world_id != eff_world:
                    continue
                if rec.principal_id != eff_principal:
                    continue
                prior = self._evidence_ledger.get(rec.scoped_key())
                if prior is not None and prior.conflicts_with(rec):
                    raise ValueError(
                        f"Conflicting causal evidence during restore for {rec.scoped_key()!r}"
                    )
                self._evidence_ledger[rec.scoped_key()] = rec
                restored += 1

            if hypotheses is not None:
                for h in hypotheses:
                    if h.owner_principal and not h.shared and h.owner_principal != eff_principal:
                        raise PermissionError(
                            f"Unauthorized restore of hypothesis {h.hypothesis_id!r} "
                            f"owned by {h.owner_principal!r} for principal {eff_principal!r}"
                        )
                    h_nid = self._hypothesis_node_id(
                        eff_tenant,
                        eff_world,
                        h.hypothesis_id,
                        principal_id=eff_principal,
                        shared=h.shared,
                    )
                    h_node = workspace.graph.get_node(h_nid)
                    if h_node is not None and isinstance(h_node.properties, dict):
                        self._authorize_hypothesis_access(
                            h_node,
                            tenant_id=eff_tenant,
                            world_id=eff_world,
                            principal_id=eff_principal,
                            hypothesis_id=h.hypothesis_id,
                        )
                        state = h_node.properties.get("causal_hypothesis_state")
                        if isinstance(state, dict):
                            h.restore_state(state)
        return restored

    @staticmethod
    def compute_hypothesis_entropy(hypotheses: Sequence[CausalHypothesis]) -> float:
        """Compute Shannon entropy across active non-falsified hypotheses."""
        active_confs = [h.confidence for h in hypotheses if not h.falsified and h.confidence > 0.0]
        total = sum(active_confs)
        if not active_confs or total <= 0.0:
            return 0.0
        probs = [c / total for c in active_confs]
        return -sum(p * math.log2(p) for p in probs if p > 0.0)

    def _compute_hypothesis_entropy(self) -> float:
        """Helper for self-held hypotheses."""
        return self.compute_hypothesis_entropy(self.hypotheses)

    @staticmethod
    def predict_hypothesis(
        h: CausalHypothesis,
        features: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Evaluate hypothesis prediction against observed features and optional context."""
        if h.predicate is not None:
            return h.predicate.evaluate(features, context)

        # Legacy atomic attribute evaluation
        val = features.get(h.variable)
        if val is None:
            return False
        if h.operator == "==":
            return str(val) == str(h.value)
        elif h.operator == "!=":
            return str(val) != str(h.value)
        elif h.operator == "in":
            if isinstance(h.value, (list, set, tuple)):
                return val in h.value
            return str(val) in str(h.value)
        elif h.operator == "contains":
            if isinstance(val, (list, set, tuple)):
                return h.value in val
            return str(h.value) in str(val)
        try:
            fval = float(val)
            fthresh = float(h.value)
            if h.operator == "<":
                return fval < fthresh
            elif h.operator == "<=":
                return fval <= fthresh
            elif h.operator == ">":
                return fval > fthresh
            elif h.operator == ">=":
                return fval >= fthresh
        except (ValueError, TypeError):
            return False
        return False

    @staticmethod
    def _predict_hypothesis(
        h: CausalHypothesis,
        features: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> bool:
        """Backward-compatible private alias."""
        return BaseCausalDiscoveryEngine.predict_hypothesis(h, features, context)

    def compose_hypotheses(
        self,
        hypotheses: Sequence[CausalHypothesis],
        logic_op: LogicOperator = LogicOperator.AND,
        hypothesis_id: str | None = None,
        action: Any | None = None,
        consequence: str | None = None,
    ) -> CausalHypothesis:
        """Compose multiple hypotheses into a higher-order composite hypothesis."""
        if not hypotheses:
            raise ValueError("Cannot compose empty hypotheses list")

        act = action if action is not None else hypotheses[0].action
        cons = consequence if consequence is not None else hypotheses[0].consequence
        children = [h.get_predicate() for h in hypotheses]
        composite_pred = CausalPredicate(
            logic_op=logic_op,
            children=children,
        )

        if logic_op == LogicOperator.AND:
            prior_conf = math.prod(h.confidence for h in hypotheses)
        elif logic_op == LogicOperator.OR:
            prior_conf = max(h.confidence for h in hypotheses)
        else:
            prior_conf = hypotheses[0].confidence

        comp_hyp = CausalHypothesis(
            hypothesis_id=hypothesis_id or f"hyp_comp_{uuid.uuid4().hex[:6]}",
            action=act,
            variable=hypotheses[0].variable,
            operator=hypotheses[0].operator,
            value=hypotheses[0].value,
            consequence=cons,
            confidence=max(0.05, round(prior_conf, 3)),
            predicate=composite_pred,
        )
        self.hypotheses.append(comp_hyp)
        return comp_hyp

    def specialize_hypothesis(
        self,
        parent_hypothesis: CausalHypothesis,
        discriminating_feature: str,
        operator: str,
        value: Any,
        logic_op: LogicOperator = LogicOperator.AND,
        hypothesis_id: str | None = None,
    ) -> CausalHypothesis:
        """Refine a partially predictive hypothesis by adding a discriminating condition."""
        parent_pred = parent_hypothesis.get_predicate()
        new_pred = CausalPredicate(
            variable=discriminating_feature,
            operator=operator,
            value=value,
        )
        if parent_pred.logic_op == logic_op:
            children = list(parent_pred.children) + [new_pred]
        else:
            children = [parent_pred, new_pred]

        composite_pred = CausalPredicate(
            logic_op=logic_op,
            children=children,
        )
        specialized = CausalHypothesis(
            hypothesis_id=hypothesis_id or f"hyp_spec_{uuid.uuid4().hex[:6]}",
            action=parent_hypothesis.action,
            variable=discriminating_feature,
            operator=operator,
            value=value,
            consequence=parent_hypothesis.consequence,
            confidence=max(0.1, round(parent_hypothesis.confidence * 0.8, 3)),
            predicate=composite_pred,
        )
        self.hypotheses.append(specialized)
        return specialized

    def rank_interventional_candidates(
        self,
        candidate_ids: Sequence[str],
        active_hypotheses: Sequence[CausalHypothesis],
        feature_map: dict[str, dict[str, Any]],
        exploration_penalty: float = 0.5,
        context: dict[str, Any] | None = None,
    ) -> list[tuple[str, float]]:
        """Rank interventional candidates by expected information gain (hypothesis disagreement score)."""
        active_hyps = [h for h in active_hypotheses if not h.falsified]
        if not active_hyps:
            return [(cid, 0.0) for cid in candidate_ids]

        ranked: list[tuple[str, float]] = []
        for ent_id in candidate_ids:
            percept = feature_map.get(ent_id)
            if not percept:
                continue

            predictions = [self.predict_hypothesis(h, percept, context) for h in active_hyps]

            disagreements = 0
            for i in range(len(predictions)):
                for j in range(i + 1, len(predictions)):
                    if predictions[i] != predictions[j]:
                        disagreements += 1

            times_tested = sum(
                1
                for h in active_hyps
                if ent_id in h.supporting_episodes or ent_id in h.counterexamples
            )
            score = float(disagreements) - exploration_penalty * float(times_tested)
            ranked.append((ent_id, score))

        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked

    def update_hypotheses_from_evidence(
        self,
        hypotheses: list[CausalHypothesis],
        probe_result: dict[str, Any],
        step_index: int = 0,
        confirmation_threshold: float = 0.95,
        confidence_step: float = 0.25,
        context: dict[str, Any] | None = None,
        *,
        tenant_id: str | None = None,
        world_id: str | None = None,
        principal_id: str | None = None,
        session_id: str | None = None,
        outcome_confidence: float | None = None,
        strict_falsification_threshold: float = 0.85,
        workspace: Any | None = None,
        expected_versions: dict[str, int] | None = None,
    ) -> list[BeliefTransitionEvent]:
        """Atomically update posteriors with authoritative scope, typed outcomes, and durable replay protection."""
        base_outcome, did_move_opt = self._validate_typed_outcome(probe_result)

        raw_conf = (
            outcome_confidence
            if outcome_confidence is not None
            else probe_result.get("outcome_confidence", 1.0)
        )
        if isinstance(raw_conf, bool) or not isinstance(raw_conf, (int, float)):
            raise ValueError(f"outcome_confidence must be numeric, got {raw_conf!r}")
        eff_conf = float(raw_conf)
        if not math.isfinite(eff_conf) or not (0.0 <= eff_conf <= 1.0):
            raise ValueError(f"outcome_confidence out of [0, 1]: {raw_conf!r}")

        if base_outcome in (CausalOutcomeType.UNOBSERVED, CausalOutcomeType.AMBIGUOUS):
            logger.debug(
                "Skipping causal hypothesis update: typed outcome=%s (step=%s)",
                base_outcome.value,
                step_index,
            )
            return []

        if did_move_opt is None:
            raise ValueError("Causal evidence outcome missing resolved boolean did_move")
        did_move = did_move_opt

        eff_tenant, eff_world, eff_principal = self._resolve_authoritative_scope(
            workspace=workspace,
            tenant_id=tenant_id,
            world_id=world_id,
            principal_id=principal_id,
        )
        eff_session = session_id or str(probe_result.get("session_id") or "default")
        ev_record = CausalEvidenceRecord.from_probe(
            probe_result,
            outcome_type=base_outcome,
            outcome_confidence=eff_conf,
            tenant_id=eff_tenant,
            world_id=eff_world,
            principal_id=eff_principal,
            session_id=eff_session,
        )
        scoped_ev_key = ev_record.scoped_key()
        target_id = ev_record.target_id
        has_experiment_id = bool(
            ev_record.intervention_id
            or probe_result.get("evidence_id")
            or probe_result.get("experiment_id")
        )

        eff_lock = _get_workspace_lock(workspace) if workspace is not None else self._lock
        with eff_lock, self._lock:
            # Check conflict against both in-memory ledger and durable workspace state.
            self._check_existing_evidence_conflict(ev_record, workspace)

            # Stage ALL hypothesis mutations on isolated copies, auto-reconciling
            # against authoritative persisted state (no lost updates & restart-safe replay).
            staged: list[
                tuple[CausalHypothesis, CausalHypothesis, list[BeliefTransitionEvent]]
            ] = []
            for h in hypotheses:
                if h.owner_principal and not h.shared and h.owner_principal != eff_principal:
                    raise PermissionError(
                        f"Unauthorized modification of hypothesis {h.hypothesis_id!r} "
                        f"owned by {h.owner_principal!r} for principal {eff_principal!r}"
                    )

                cand = copy.deepcopy(h)
                if workspace is not None:
                    h_nid = self._hypothesis_node_id(
                        eff_tenant,
                        eff_world,
                        cand.hypothesis_id,
                        principal_id=eff_principal,
                        shared=cand.shared,
                    )
                    h_node = workspace.graph.get_node(h_nid)
                    if h_node is not None and isinstance(h_node.properties, dict):
                        self._authorize_hypothesis_access(
                            h_node,
                            tenant_id=eff_tenant,
                            world_id=eff_world,
                            principal_id=eff_principal,
                            hypothesis_id=cand.hypothesis_id,
                        )
                        p_state = h_node.properties.get("causal_hypothesis_state")
                        if isinstance(p_state, dict):
                            persisted_ver = int(p_state.get("version", 0))
                            if expected_versions is not None and (
                                cand.hypothesis_id in expected_versions
                                and persisted_ver != expected_versions[cand.hypothesis_id]
                            ):
                                raise RuntimeError(
                                    f"Stale hypothesis CAS mismatch for {cand.hypothesis_id!r}: "
                                    f"expected v{expected_versions[cand.hypothesis_id]}, "
                                    f"found v{persisted_ver}"
                                )
                            # Reconcile automatically onto authoritative persisted state.
                            if persisted_ver >= cand.version:
                                cand.restore_state(p_state)
                elif (
                    expected_versions is not None
                    and cand.hypothesis_id in expected_versions
                    and cand.version != expected_versions[cand.hypothesis_id]
                ):
                    raise RuntimeError(
                        f"Stale hypothesis CAS mismatch for {cand.hypothesis_id!r}: "
                        f"expected v{expected_versions[cand.hypothesis_id]}, found v{cand.version}"
                    )

                cand.owner_principal = "" if cand.shared else eff_principal
                if cand.falsified:
                    continue
                if scoped_ev_key in cand.seen_evidence_keys:
                    # Keep caller's in-memory view reconciled with authoritative persisted state.
                    if cand.version > h.version:
                        h.restore_state(cand.snapshot_state())
                    continue
                # Legacy target-only dedup only applies when no explicit experiment/intervention ID exists.
                if not has_experiment_id and target_id and target_id in cand.supporting_episodes:
                    if cand.version > h.version:
                        h.restore_state(cand.snapshot_state())
                    continue

                prior_conf = cand.confidence
                predicted_move = self.predict_hypothesis(cand, probe_result, context)
                cond_str = (
                    cand.predicate.describe()
                    if cand.predicate is not None
                    else f"{cand.variable} {cand.operator} {cand.value}"
                )
                cand.seen_evidence_keys.add(scoped_ev_key)
                cand.evidence_records.append(ev_record.to_dict())
                cand.version += 1
                h_events: list[BeliefTransitionEvent] = []

                if predicted_move != did_move:
                    cand.interventions_tested += 1
                    if eff_conf >= strict_falsification_threshold:
                        cand.falsified = True
                        cand.confidence = 0.0
                        cand.beta_against += 4.0 * eff_conf
                        if target_id and target_id not in cand.counterexamples:
                            cand.counterexamples.append(target_id)
                        h_events.append(
                            BeliefTransitionEvent(
                                event_type=BeliefTransitionType.HYPOTHESIS_FALSIFIED,
                                step_index=step_index,
                                hypothesis_id=cand.hypothesis_id,
                                variable=cand.variable,
                                condition=cond_str,
                                prior_confidence=prior_conf,
                                posterior_confidence=0.0,
                                is_falsified=True,
                                evidence={
                                    "counterexample": probe_result,
                                    "evidence_record": ev_record.to_dict(),
                                    "outcome_type": CausalOutcomeType.COUNTEREXAMPLE.value,
                                    "epistemic_uncertainty": cand.epistemic_uncertainty,
                                },
                            )
                        )
                    else:
                        cand.beta_against += eff_conf
                        cand.confidence = max(
                            0.0,
                            min(
                                1.0,
                                cand.alpha_support
                                / max(1e-6, cand.alpha_support + cand.beta_against),
                            ),
                        )
                        h_events.append(
                            BeliefTransitionEvent(
                                event_type=BeliefTransitionType.CONFIDENCE_CHANGED,
                                step_index=step_index,
                                hypothesis_id=cand.hypothesis_id,
                                variable=cand.variable,
                                condition=cond_str,
                                prior_confidence=prior_conf,
                                posterior_confidence=cand.confidence,
                                is_falsified=False,
                                evidence={
                                    "noisy_counterexample": probe_result,
                                    "evidence_record": ev_record.to_dict(),
                                    "outcome_type": CausalOutcomeType.COUNTEREXAMPLE.value,
                                    "epistemic_uncertainty": cand.epistemic_uncertainty,
                                },
                            )
                        )
                else:
                    cand.interventions_tested += 1
                    cand.alpha_support += eff_conf
                    if target_id and target_id not in cand.supporting_episodes:
                        cand.supporting_episodes.append(target_id)
                    cand.confidence = min(1.0, cand.confidence + confidence_step * eff_conf)
                    h_events.append(
                        BeliefTransitionEvent(
                            event_type=BeliefTransitionType.CONFIDENCE_CHANGED,
                            step_index=step_index,
                            hypothesis_id=cand.hypothesis_id,
                            variable=cand.variable,
                            condition=cond_str,
                            prior_confidence=prior_conf,
                            posterior_confidence=cand.confidence,
                            is_falsified=False,
                            evidence={
                                "supporting_evidence": probe_result,
                                "evidence_record": ev_record.to_dict(),
                                "outcome_type": base_outcome.value,
                                "epistemic_uncertainty": cand.epistemic_uncertainty,
                            },
                        )
                    )
                    if cand.confidence >= confirmation_threshold and not cand.confirmed:
                        cand.confirmed = True
                        h_events.append(
                            BeliefTransitionEvent(
                                event_type=BeliefTransitionType.HYPOTHESIS_CONFIRMED,
                                step_index=step_index,
                                hypothesis_id=cand.hypothesis_id,
                                variable=cand.variable,
                                condition=cond_str,
                                prior_confidence=prior_conf,
                                posterior_confidence=cand.confidence,
                                is_falsified=False,
                                evidence={
                                    "confirmed_causal_law": cand.describe(),
                                    "evidence_record": ev_record.to_dict(),
                                    "epistemic_uncertainty": cand.epistemic_uncertainty,
                                },
                            )
                        )
                staged.append((h, cand, h_events))

            if not staged:
                return []

            # Authoritative atomic commit BEFORE mutating any live hypothesis or ledger.
            if workspace is not None:
                from hbllm.hcir.nodes import EvidenceNode, HypothesisNode
                from hbllm.hcir.transactions import TransactionOp, TransactionOperation
                from hbllm.hcir.types import Scope, SecurityLevel, UncertaintyVector

                ev_sec = SecurityLevel.USER if eff_principal else SecurityLevel.TENANT
                ev_node = EvidenceNode(
                    id=ev_record.storage_node_id(),
                    claim_id=staged[0][1].hypothesis_id,
                    source_uri=scoped_ev_key,
                    scope=Scope(
                        tenant_id=eff_tenant,
                        user_id=eff_principal or "default",
                        security_level=ev_sec,
                    ),
                    properties=ev_record.to_dict(),
                )
                ops: list[TransactionOperation] = [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=ev_node.id,
                        node_data=ev_node.model_dump(),
                    )
                ]
                for _, cand, _ in staged:
                    h_nid = self._hypothesis_node_id(
                        eff_tenant,
                        eff_world,
                        cand.hypothesis_id,
                        principal_id=eff_principal,
                        shared=cand.shared,
                    )
                    h_sec = (
                        SecurityLevel.TENANT
                        if cand.shared or not eff_principal
                        else SecurityLevel.USER
                    )
                    h_node = HypothesisNode(
                        id=h_nid,
                        statement=cand.describe(),
                        uncertainty=UncertaintyVector(confidence=cand.confidence),
                        scope=Scope(
                            tenant_id=eff_tenant,
                            user_id="shared" if cand.shared else (eff_principal or "default"),
                            security_level=h_sec,
                        ),
                        properties={
                            "world_id": eff_world,
                            "principal_id": "" if cand.shared else eff_principal,
                            "owner_principal": "" if cand.shared else eff_principal,
                            "shared": bool(cand.shared),
                            "version": int(cand.version),
                            "causal_hypothesis_state": cand.snapshot_state(),
                        },
                    )
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.UPSERT_NODE,
                            node_id=h_nid,
                            node_data=h_node.model_dump(),
                        )
                    )
                tx = workspace.commit_operations(ops, author="causal_discovery")
                if not tx.is_committed:
                    raise RuntimeError(
                        f"Causal evidence atomic commit rejected (status={tx.status}, "
                        f"evidence={scoped_ev_key})"
                    )

            # Commit succeeded (or pure in-memory mode): apply staged revisions atomically.
            self._evidence_ledger[scoped_ev_key] = ev_record
            events: list[BeliefTransitionEvent] = []
            for live_h, cand, h_events in staged:
                live_h.restore_state(cand.snapshot_state())
                events.extend(h_events)
            return events

    def induce_causal_rule(
        self,
        confirmed_hyp: CausalHypothesis,
        rule_store: list[dict[str, Any]],
        causal_graph: WorldCausalGraph | None = None,
        step_index: int = 0,
    ) -> tuple[dict[str, Any], BeliefTransitionEvent]:
        """Synthesize confirmed hypothesis into a generalized HCIR causal rule."""
        action_val = (
            confirmed_hyp.action.value
            if isinstance(confirmed_hyp.action, Enum)
            else str(confirmed_hyp.action)
        )
        is_composite = (
            confirmed_hyp.predicate is not None and confirmed_hyp.predicate.is_composite()
        )
        cond_str = (
            confirmed_hyp.predicate.describe()
            if confirmed_hyp.predicate is not None
            else f"{confirmed_hyp.variable} {confirmed_hyp.operator} {confirmed_hyp.value}"
        )

        factors: list[str] = []
        if is_composite and confirmed_hyp.predicate:
            factors = [c.describe() for c in confirmed_hyp.predicate.children]
        elif confirmed_hyp.predicate and confirmed_hyp.predicate.is_relational():
            factors = [confirmed_hyp.predicate.describe()]
        else:
            factors = [f"{confirmed_hyp.variable} {confirmed_hyp.operator} {confirmed_hyp.value}"]

        for existing in rule_store:
            # Check atomic match
            if not is_composite and (
                existing.get("action") == action_val
                and existing.get("consequence") == confirmed_hyp.consequence
                and existing.get("precondition", {}).get("property") == confirmed_hyp.variable
                and existing.get("precondition", {}).get("operator") == confirmed_hyp.operator
                and existing.get("precondition", {}).get("value") == confirmed_hyp.value
            ):
                add_count = max(1, len(confirmed_hyp.supporting_episodes))
                existing["empirical_support_count"] = (
                    existing.get("empirical_support_count", 1) + add_count
                )
                existing["confidence"] = min(
                    1.0, max(existing.get("confidence", 0.5), confirmed_hyp.confidence)
                )
                event = BeliefTransitionEvent(
                    event_type=BeliefTransitionType.RULE_REVISED,
                    step_index=step_index,
                    hypothesis_id=confirmed_hyp.hypothesis_id,
                    variable=confirmed_hyp.variable,
                    condition=cond_str,
                    prior_confidence=confirmed_hyp.confidence,
                    posterior_confidence=existing["confidence"],
                    is_falsified=False,
                    evidence={"rule": existing},
                )
                return existing, event
            # Check composite match
            elif (
                is_composite
                and existing.get("action") == action_val
                and existing.get("consequence") == confirmed_hyp.consequence
                and existing.get("is_composite")
                and existing.get("precondition", {}).get("composite_description") == cond_str
            ):
                add_count = max(1, len(confirmed_hyp.supporting_episodes))
                existing["empirical_support_count"] = (
                    existing.get("empirical_support_count", 1) + add_count
                )
                existing["confidence"] = min(
                    1.0, max(existing.get("confidence", 0.5), confirmed_hyp.confidence)
                )
                event = BeliefTransitionEvent(
                    event_type=BeliefTransitionType.RULE_REVISED,
                    step_index=step_index,
                    hypothesis_id=confirmed_hyp.hypothesis_id,
                    variable=confirmed_hyp.variable,
                    condition=cond_str,
                    prior_confidence=confirmed_hyp.confidence,
                    posterior_confidence=existing["confidence"],
                    is_falsified=False,
                    evidence={"rule": existing},
                )
                return existing, event

        rule: dict[str, Any] = {
            "rule_id": f"causal_rule_{len(rule_store) + 1}",
            "action": action_val,
            "is_composite": is_composite,
            "predicate": confirmed_hyp.predicate.to_dict() if confirmed_hyp.predicate else None,
            "precondition": {
                "property": confirmed_hyp.variable,
                "operator": confirmed_hyp.operator,
                "value": confirmed_hyp.value,
                "composite_description": cond_str if is_composite else "",
            },
            "consequence": confirmed_hyp.consequence,
            "confidence": confirmed_hyp.confidence,
            "empirical_support_count": len(confirmed_hyp.supporting_episodes),
        }
        rule_store.append(rule)

        target_graph = causal_graph or self.causal_graph
        if target_graph is not None:
            source_node = (
                cond_str
                if is_composite
                else f"{confirmed_hyp.variable}_{confirmed_hyp.operator}_{confirmed_hyp.value}"
            )
            target_node = str(confirmed_hyp.consequence)
            target_graph.add_causal_relation(
                source_id=source_node,
                target_id=target_node,
                relationship=CausalEdgeType.CAUSES,
                weight=confirmed_hyp.confidence,
                factors=factors,
            )

        event = BeliefTransitionEvent(
            event_type=BeliefTransitionType.RULE_GENERALIZED,
            step_index=step_index,
            hypothesis_id=confirmed_hyp.hypothesis_id,
            variable=confirmed_hyp.variable,
            condition=cond_str,
            prior_confidence=confirmed_hyp.confidence,
            posterior_confidence=1.0,
            is_falsified=False,
            evidence={"generalized_rule": rule},
        )
        return rule, event

    @staticmethod
    def test_generalization(
        test_objects: list[dict[str, Any]],
        confirmed_rules: list[dict[str, Any]],
    ) -> tuple[float, list[dict[str, Any]]]:
        """Test acquired causal rules against held-out entities or worlds."""
        if not confirmed_rules:
            return 0.0, []

        phys_rules = [
            r
            for r in confirmed_rules
            if r.get("precondition", {}).get("property")
            in ("surface_friction", "mass_sensation", "static_threshold", "clearance_diameter")
            or r.get("is_composite")
        ]
        rule = phys_rules[0] if phys_rules else confirmed_rules[0]

        eval_records = []
        correct = 0

        is_composite = bool(rule.get("is_composite")) and bool(rule.get("predicate"))
        comp_predicate: CausalPredicate | None = None
        if is_composite and rule.get("predicate"):
            comp_predicate = CausalPredicate.from_dict(rule["predicate"])

        precond = rule["precondition"]
        prop_key = precond.get("property", "")
        threshold = float(precond.get("value", 0.0)) if precond.get("value") is not None else 0.0
        operator = precond.get("operator", "==")

        for obj_info in test_objects:
            actual_mass = float(obj_info.get("mass", 5.0))
            actual_friction = float(obj_info.get("surface_friction", 1.0))
            actual_static = float(obj_info.get("static_threshold", 0.0))
            actual_clearance = float(obj_info.get("clearance_diameter", 0.4))

            if is_composite and comp_predicate is not None:
                predicted_moves = comp_predicate.evaluate(obj_info)
            else:
                if prop_key == "surface_friction":
                    feat_val: Any = actual_friction
                elif prop_key == "mass_sensation":
                    feat_val = actual_mass
                elif prop_key == "static_threshold":
                    feat_val = actual_static
                elif prop_key == "clearance_diameter":
                    feat_val = actual_clearance
                else:
                    feat_val = obj_info.get(prop_key, "")

                if operator == "<":
                    predicted_moves = float(feat_val) < threshold
                elif operator == "<=":
                    predicted_moves = float(feat_val) <= threshold
                elif operator == ">":
                    predicted_moves = float(feat_val) > threshold
                elif operator == ">=":
                    predicted_moves = float(feat_val) >= threshold
                elif operator == "==":
                    predicted_moves = str(feat_val) == str(threshold)
                else:
                    predicted_moves = False

            if prop_key == "clearance_diameter":
                actual_moves = actual_clearance <= 0.5
            else:
                effective_resistance = max(actual_mass * actual_friction, actual_static)
                actual_moves = 5.0 > effective_resistance

            is_correct = predicted_moves == actual_moves
            if is_correct:
                correct += 1

            eval_records.append(
                {
                    "id": obj_info.get("id", f"eval_obj_{len(eval_records) + 1}"),
                    "color": obj_info.get("color"),
                    "shape": obj_info.get("shape"),
                    "mass": actual_mass,
                    "surface_friction": actual_friction,
                    "predicted_moves": predicted_moves,
                    "actual_moves": actual_moves,
                    "is_correct": is_correct,
                }
            )

        accuracy = round(correct / len(test_objects), 4) if test_objects else 0.0
        return accuracy, eval_records

    def evaluate_generalization(
        self,
        test_objects: list[dict[str, Any]],
    ) -> tuple[float, list[dict[str, Any]]]:
        """Test acquired causal rules against held-out entities or worlds."""
        return self.test_generalization(test_objects, self.confirmed_causal_rules)

    def compute_causal_mediation(
        self,
        observations: list[dict[str, Any]],
        treatment: str,
        mediator: str,
        outcome: str,
        covariates: list[str] | None = None,
        baseline_treatment: Any = 0,
        active_treatment: Any = 1,
        identifiability_assumptions: MediationIdentifiabilityAssumptions | None = None,
    ) -> CausalMediationResult:
        """Compute Pearl's non-parametric causal mediation effects (NDE, NIE, TE, CDE) under DAG identifiability (W079).

        Replaces naive regression decomposition with Pearl's interventional counterfactual
        mediation formula:
            TE = E[Y(x1) - Y(x0)]
            NDE = E[Y(x1, M(x0)) - Y(x0, M(x0))]
            NIE = E[Y(x1, M(x1)) - Y(x1, M(x0))]
            CDE(m) = E[Y(x1, m) - Y(x0, m)]
        """
        cov_keys = tuple(sorted(covariates or []))
        warnings: list[str] = []

        if identifiability_assumptions is None:
            identifiability = MediationIdentifiabilityAssumptions(
                no_treatment_outcome_confounding=True,
                no_mediator_outcome_confounding=True,
                no_treatment_mediator_confounding=True,
                no_cross_world_counterfactual_confounding=True,
                covariates_controlled=list(cov_keys),
            )
            if not cov_keys:
                warnings.append(
                    "No baseline covariates specified: assuming unconfounded observational exchangeability."
                )
        else:
            identifiability = identifiability_assumptions
            if not identifiability.is_fully_identified():
                warnings.append(
                    "Causal identifiability conditions violated: resulting effects represent associative decompositions."
                )

        if not observations:
            return CausalMediationResult(
                treatment=treatment,
                mediator=mediator,
                outcome=outcome,
                total_effect=0.0,
                natural_direct_effect=0.0,
                natural_indirect_effect=0.0,
                controlled_direct_effect={},
                proportion_mediated=0.0,
                identifiability=identifiability,
                is_causally_identified=identifiability.is_fully_identified(),
                unmeasured_confounding_warnings=warnings,
            )

        # 1. Stratify by baseline covariates W
        strata: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for obs in observations:
            w_val = tuple(obs.get(k) for k in cov_keys)
            strata.setdefault(w_val, []).append(obs)

        N_total = len(observations)

        # 2. Extract discrete mediator values
        all_m_vals = sorted(list({obs[mediator] for obs in observations if mediator in obs}))

        # Helper to compute E[Y(x, M(x_prime))] via Pearl's mediation integration
        def compute_counterfactual_expectation(x_val: Any, x_prime_val: Any) -> float:
            total_exp = 0.0
            for w_val, w_obs in strata.items():
                p_w = len(w_obs) / N_total
                if p_w <= 0.0:
                    continue

                # Estimate P(M=m | X=x_prime, W=w)
                x_prime_obs = [o for o in w_obs if o.get(treatment) == x_prime_val]
                p_m_given_x_prime: dict[Any, float] = {}
                if x_prime_obs:
                    for m in all_m_vals:
                        count_m = sum(1 for o in x_prime_obs if o.get(mediator) == m)
                        p_m_given_x_prime[m] = count_m / len(x_prime_obs)
                else:
                    # Fallback to unconditional mediator distribution if stratum sparse
                    for m in all_m_vals:
                        count_m = sum(1 for o in w_obs if o.get(mediator) == m)
                        p_m_given_x_prime[m] = count_m / len(w_obs) if w_obs else 0.0

                # Estimate E[Y | X=x, M=m, W=w]
                stratum_sum = 0.0
                for m, p_m in p_m_given_x_prime.items():
                    if p_m <= 0.0:
                        continue
                    cell_obs = [
                        o for o in w_obs if o.get(treatment) == x_val and o.get(mediator) == m
                    ]
                    if cell_obs:
                        e_y = sum(float(o.get(outcome, 0.0)) for o in cell_obs) / len(cell_obs)
                    else:
                        # Controlled fallback: marginal E[Y | X=x, W=w]
                        x_obs = [o for o in w_obs if o.get(treatment) == x_val]
                        e_y = (
                            sum(float(o.get(outcome, 0.0)) for o in x_obs) / len(x_obs)
                            if x_obs
                            else 0.0
                        )

                    stratum_sum += e_y * p_m

                total_exp += stratum_sum * p_w

            return total_exp

        # 3. Compute counterfactual expectations: E[Y(x1, M(x1))], E[Y(x0, M(x0))], E[Y(x1, M(x0))]
        e_y_11 = compute_counterfactual_expectation(active_treatment, active_treatment)
        e_y_00 = compute_counterfactual_expectation(baseline_treatment, baseline_treatment)
        e_y_10 = compute_counterfactual_expectation(active_treatment, baseline_treatment)

        te = e_y_11 - e_y_00
        nde = e_y_10 - e_y_00
        nie = e_y_11 - e_y_10

        # 4. Controlled Direct Effects CDE(m)
        cde_dict: dict[Any, float] = {}
        for m in all_m_vals:
            # E[Y | X=x1, M=m] - E[Y | X=x0, M=m]
            obs_x1_m = [
                o
                for o in observations
                if o.get(treatment) == active_treatment and o.get(mediator) == m
            ]
            obs_x0_m = [
                o
                for o in observations
                if o.get(treatment) == baseline_treatment and o.get(mediator) == m
            ]
            if obs_x1_m and obs_x0_m:
                e_x1 = sum(float(o.get(outcome, 0.0)) for o in obs_x1_m) / len(obs_x1_m)
                e_x0 = sum(float(o.get(outcome, 0.0)) for o in obs_x0_m) / len(obs_x0_m)
                cde_dict[m] = round(e_x1 - e_x0, 4)

        prop_mediated = nie / te if abs(te) > 1e-6 else 0.0

        return CausalMediationResult(
            treatment=treatment,
            mediator=mediator,
            outcome=outcome,
            total_effect=round(te, 4),
            natural_direct_effect=round(nde, 4),
            natural_indirect_effect=round(nie, 4),
            controlled_direct_effect=cde_dict,
            proportion_mediated=round(prop_mediated, 4),
            identifiability=identifiability,
            is_causally_identified=identifiability.is_fully_identified(),
            unmeasured_confounding_warnings=warnings,
            estimation_regime="pearl_counterfactual_stratification"
            if identifiability.is_fully_identified()
            else "observational_association",
        )
