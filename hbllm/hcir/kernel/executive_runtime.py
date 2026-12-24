"""
Executive Runtime — Lifecycle Owner & Daemon for HCIR Cognitive OS Kernel.

Manages cycle scheduling, execution modes (LIVE, SIMULATION, REPLAY, TRAINING),
background event bus subscriptions, and HCIR workspace-driven cognitive cycles.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import time
import uuid
from typing import Any

from hbllm.hcir.kernel.cognitive_kernel import CognitiveKernel
from hbllm.hcir.kernel.executive_controller import CognitiveCycleResult, KernelExecutiveController
from hbllm.hcir.kernel.runtime_state import RuntimeState
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.workspace import BranchMode

logger = logging.getLogger(__name__)


def _canonical_entity_digest(obj: Any) -> str:
    """Compute canonical SHA-256 digest of a node/edge for CAS rollback checks (CU-R08)."""
    dump_fn = getattr(obj, "model_dump", None)
    data = (
        dump_fn(mode="json")
        if callable(dump_fn)
        else (dict(obj) if isinstance(obj, dict) else str(obj))
    )
    raw = json.dumps(data, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()


class ExecutiveRuntime:
    """The lifecycle runtime daemon managing Cognitive OS execution.

    Operates on a dual-rhythm cognitive architecture:
    1. Online Reactive: Cycle triggered strictly by incoming observation envelopes
       from the ObservationBus.
    2. Offline Idle Consolidation: Triggered when the sensory bus is quiet for
       Δt > idle_threshold. Runs hippocampal replay, concept maintenance,
       and theory pruning committed under author='offline_consolidation'.
    """

    def __init__(
        self,
        services: KernelServices,
        kernel: CognitiveKernel | None = None,
    ) -> None:
        self._services = services
        self._kernel = kernel or CognitiveKernel(services.workspace, services=services)
        self._controller = KernelExecutiveController(services)
        self._state = RuntimeState()
        self._services.runtime_state = self._state
        self._is_running = False
        self._session_id: str = ""

        # Dual-Rhythm Autonomy
        self._observation_bus: Any | None = None
        self._idle_threshold: float = 2.0
        self._last_observation_time: float = 0.0
        self._is_idle_consolidated: bool = False
        self._consolidation_count: int = 0
        self._autonomous_task: asyncio.Task[None] | None = None
        self._observation_event: asyncio.Event = asyncio.Event()
        self._engine: Any | None = None
        self._concept_learner: Any | None = None
        self._episodic_cortex: Any | None = None
        self._library_learner: Any | None = None

    @property
    def services(self) -> KernelServices:
        return self._services

    @property
    def kernel(self) -> CognitiveKernel:
        return self._kernel

    @property
    def controller(self) -> KernelExecutiveController:
        return self._controller

    @property
    def state(self) -> RuntimeState:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def last_observation_time(self) -> float:
        return self._last_observation_time

    @property
    def idle_threshold(self) -> float:
        return self._idle_threshold

    @property
    def consolidation_count(self) -> int:
        return self._consolidation_count

    @property
    def is_idle_consolidated(self) -> bool:
        return self._is_idle_consolidated

    def _record_journal_event(self, *, author: str, session_id: str, data: dict[str, Any]) -> None:
        journal = self._services.cognitive_journal
        if journal is None:
            return
        from hbllm.hcir.cognitive_journal import CognitiveEvent
        from hbllm.hcir.semantic_normalizer import CognitiveEventKind

        journal.record(
            CognitiveEvent(
                kind=CognitiveEventKind.COGNITIVE_STATE_CHANGED,
                author=author,
                session_id=session_id,
                data=data,
            )
        )

    async def start(self) -> None:
        """Start the executive runtime lifecycle daemon."""
        if self._is_running:
            return
        self._is_running = True

        # Recover any incomplete offline consolidation runs left by a prior crash (CU-R08).
        try:
            recovered = self.recover_incomplete_consolidations()
            if recovered:
                logger.warning(
                    "Recovered %d incomplete offline consolidation run(s): %s",
                    len(recovered),
                    recovered,
                )
        except Exception as exc:
            logger.warning("Incomplete consolidation recovery error: %s", exc)

        # Start the bus bridge if available
        if self._services.bus_bridge is not None:
            try:
                await self._services.bus_bridge.start()
            except Exception as exc:
                logger.warning("Failed to start bus bridge: %s", exc)

        logger.info(
            "ExecutiveRuntime started [mode: %s, tenant: %s]",
            self._state.branch_mode,
            self._state.tenant_id,
        )

    async def stop(self) -> None:
        """Stop the executive runtime lifecycle daemon."""
        await self.stop_autonomous_loop()
        # Stop the bus bridge if available
        if self._services.bus_bridge is not None:
            try:
                await self._services.bus_bridge.stop()
            except Exception as exc:
                logger.warning("Failed to stop bus bridge: %s", exc)

        self._is_running = False
        logger.info("ExecutiveRuntime stopped")

    async def run_cycle(
        self,
        candidate_actions: list[Any] | None = None,
        branch_mode: BranchMode = BranchMode.LIVE,
    ) -> CognitiveCycleResult:
        """Execute a cognitive cycle through the runtime daemon."""
        self._state.cycle_count += 1
        self._state.active_cycle_id = f"cycle_{self._state.cycle_count}"
        self._state.branch_mode = branch_mode

        self._record_journal_event(
            author="executive_runtime",
            session_id=self._session_id,
            data={
                "cycle_id": self._state.active_cycle_id,
                "cycle_count": self._state.cycle_count,
                "branch_mode": branch_mode.value,
            },
        )

        result = await self._controller.run_cycle(candidate_actions=candidate_actions)

        # Notify tiered workspace of commit
        tiered = self._services.tiered_workspace
        if tiered is not None:
            tiered.notify_commit()

        # Record cycle execution to MigrationMetrics if available
        metrics = self._services.migration_metrics
        if metrics is not None:
            policy = self._services.migration_policy
            mode = getattr(policy, "mode", None)
            from hbllm.hcir.kernel.governance.policies.migration_policy import MigrationMode

            migration_mode = mode if isinstance(mode, MigrationMode) else MigrationMode.HCIR
            metrics.record_execution(
                capability_name="executive_runtime.cycle",
                mode=migration_mode,
                backend="hcir",
                elapsed_ms=result.elapsed_ms,
            )

        logger.debug(
            "ExecutiveRuntime finished cycle #%d in %d ms", result.cycle_index, result.elapsed_ms
        )
        return result

    # ── Session Lifecycle ────────────────────────────────────────────

    async def start_session(self, session_id: str) -> None:
        """Begin a new cognitive session.

        Creates a task frame in the working tier and logs the session
        start event.
        """
        self._session_id = session_id

        tiered = self._services.tiered_workspace
        if tiered is not None:
            tiered.create_task_frame(f"session_{session_id}")

        self._record_journal_event(
            author="executive_runtime", session_id=session_id, data={"event": "session_started"}
        )

        logger.info("Session started: %s", session_id)

    async def end_session(self) -> int:
        """End the current cognitive session and archive brain workspace to persistent storage."""
        tiered = self._services.tiered_workspace
        archived = tiered.archive_brain() if tiered is not None else 0
        self._record_journal_event(
            author="executive_runtime",
            session_id=self._session_id,
            data={"event": "session_ended", "archived_count": archived},
        )

        logger.info("Session ended: %s (archived %d nodes)", self._session_id, archived)
        self._session_id = ""
        return archived

    # ── Dual-Rhythm Autonomy ──────────────────────────────────────────

    def attach_observation_bus(self, bus: Any) -> None:
        """Bind an ObservationBus to receive incoming multimodal envelopes for reactive execution."""
        self._observation_bus = bus
        subscribe_fn = getattr(bus, "subscribe", None)
        if callable(subscribe_fn):
            subscribe_fn(self._on_observation)
        self._last_observation_time = time.monotonic()

    def _on_observation(self, envelope: Any) -> None:
        """Handle incoming observation: update timestamps and reset idle consolidation flag."""
        self._last_observation_time = time.monotonic()
        self._is_idle_consolidated = False
        self._observation_event.set()

    def notify_observation(self) -> None:
        """Manually signal sensory observation to reset idle consolidation timer."""
        self._last_observation_time = time.monotonic()
        self._is_idle_consolidated = False
        self._observation_event.set()

    def attach_engine(self, engine: Any) -> None:
        """Bind the AutonomousEpistemicEngine instance."""
        self._engine = engine
        cortex = getattr(engine, "episodic_cortex", None)
        if cortex is not None:
            self._episodic_cortex = cortex
        learner = getattr(engine, "library_learner", None)
        if learner is not None:
            self._library_learner = learner

    def attach_concept_learner(self, learner: Any) -> None:
        """Bind the SGE ConceptLearner instance."""
        self._concept_learner = learner

    def attach_episodic_cortex(self, cortex: Any) -> None:
        """Bind the HippocampalEpisodicCortex instance."""
        self._episodic_cortex = cortex

    def attach_library_learner(self, learner: Any) -> None:
        """Bind the DreamCoder LibraryLearner instance."""
        self._library_learner = learner
        fb = getattr(self._services, "feedback_assimilator", None)
        if fb is not None:
            fb.attach_library_learner(learner)

    def _run_guarded(self, label: str, fn: Any) -> tuple[bool, Any, str]:
        try:
            res = fn()
            return True, res, ""
        except Exception as exc:
            logger.warning("%s error during offline consolidation: %s", label, exc)
            return False, None, str(exc)

    async def run_offline_consolidation(self, *, read_only: bool = False) -> Any | None:
        """Execute an offline idle consolidation cycle with honest stage/commit accounting.

        Executes:
        1. Hippocampal replay of recent verified episodic traces (never positive reward on unknown)
        2. Concept maintenance (splits/merges) in ConceptLearner
        3. Schema and hypothesis pruning in HCIRSymbolicWorldTheory
        4. Procedural skill & wake-sleep DreamCoder anti-unification consolidation
        5. Memory hygiene & principled forgetting (decay and interference pruning)
        6. State snapshotting and persistent tier commit under author='offline_consolidation'
        """
        if read_only or bool(getattr(self._state, "read_only", False)):
            logger.info("Skipping offline consolidation in read_only mode (CU-017).")
            return None

        from hbllm.hcir.kernel.protocols import (
            ConceptMaintainable,
            Consolidatable,
            Prunable,
            Replayable,
            SleepConsolidatable,
        )

        neuromod = self._services.neuromodulation
        replay_window = 3
        if neuromod is not None:
            neuromod.enter_sleep_mode()
            consolidation_factor = float(neuromod.get_consolidation_aggressiveness())
            replay_window = max(1, min(8, round(3 * consolidation_factor)))

        stage_outcomes: dict[str, dict[str, Any]] = {}
        had_failure = False

        try:
            # 1. Hippocampal replay & mPFC schema consolidation (CLS) — ADLI-009:
            # Only replay verified successful trajectories with positive reward; never assign
            # terminal_reward=1.0 to arbitrary past_episodes.
            if isinstance(self._episodic_cortex, Replayable):

                def _replay_step() -> tuple[int, int]:
                    succ_trajs = (
                        getattr(self._episodic_cortex, "successful_trajectories", None) or []
                    )
                    mpfc = getattr(self._engine, "mpfc_schema_engine", None)
                    replayed = 0
                    rejected_unverified = 0
                    for traj in succ_trajs[-replay_window:]:
                        if not traj:
                            continue
                        if isinstance(traj, dict):
                            raw_reward = traj.get("terminal_reward", None)
                            verified_flag = traj.get("verified", None)
                            outcome_verified_flag = traj.get("outcome_verified", None)
                        else:
                            raw_reward = getattr(traj, "terminal_reward", None)
                            verified_flag = getattr(traj, "verified", None)
                            outcome_verified_flag = getattr(traj, "outcome_verified", None)
                        # CU-R08: Require explicit boolean True for BOTH verification flags (never default True!).
                        if verified_flag is not True or outcome_verified_flag is not True:
                            rejected_unverified += 1
                            continue
                        if (
                            raw_reward is None
                            or isinstance(raw_reward, bool)
                            or not isinstance(raw_reward, (int, float))
                        ):
                            rejected_unverified += 1
                            continue
                        rew = float(raw_reward)
                        if not math.isfinite(rew) or rew <= 0.0:
                            rejected_unverified += 1
                            continue
                        self._episodic_cortex.replay_forward_and_reverse(traj, terminal_reward=rew)
                        if mpfc is not None:
                            mpfc.consolidate_replayed_trajectory(traj, terminal_reward=rew)
                        replayed += 1
                    return replayed, rejected_unverified

                ok, val, err = self._run_guarded("Hippocampal replay", _replay_step)
                rep_cnt, rej_cnt = val if isinstance(val, tuple) and len(val) == 2 else (0, 0)
                stage_outcomes["hippocampal_replay"] = {
                    "ok": ok,
                    "replayed": rep_cnt,
                    "rejected_unverified": rej_cnt,
                    "error": err,
                }
                if not ok:
                    had_failure = True

            # 2. Concept maintenance
            if isinstance(self._concept_learner, ConceptMaintainable):
                ok, _, err = self._run_guarded(
                    "Concept maintenance", self._concept_learner.maintain
                )
                stage_outcomes["concept_maintenance"] = {"ok": ok, "error": err}
                if not ok:
                    had_failure = True

            # 3. Schema pruning
            theory = getattr(self._engine, "symbolic_theory", None)
            if isinstance(theory, Prunable):
                ok, _, err = self._run_guarded("Schema pruning", theory.prune_stale_hypotheses)
                stage_outcomes["schema_pruning"] = {"ok": ok, "error": err}
                if not ok:
                    had_failure = True

            # 4. Procedural skill, option consolidation, & DreamCoder sleep library learning
            if self._engine is not None:
                wm = getattr(self._engine, "working_memory", None)
                opt_eng = getattr(self._engine, "option_discovery", None)
                discovered = getattr(opt_eng, "discovered_options", None)
                if wm is not None and isinstance(discovered, dict):

                    def _proc_step() -> None:
                        for oid, opt in discovered.items():
                            if oid not in getattr(wm, "procedural_library", {}) and callable(
                                fn := getattr(opt, "to_declarative_skill", None)
                            ):
                                wm.register_procedural_skill(oid, fn())

                    ok, _, err = self._run_guarded("Procedural skill consolidation", _proc_step)
                    stage_outcomes["procedural_skills"] = {"ok": ok, "error": err}
                    if not ok:
                        had_failure = True

            learner = self._library_learner or (
                getattr(self._engine, "library_learner", None) if self._engine else None
            )
            if isinstance(learner, SleepConsolidatable):

                def _sleep_step() -> Any:
                    if self._episodic_cortex is not None and callable(
                        ingest_fn := getattr(learner, "ingest_episodic_trajectories", None)
                    ):
                        ingest_fn(
                            getattr(self._episodic_cortex, "successful_trajectories", None) or [],
                            abstract_surface=True,
                        )
                    return learner.sleep_consolidation(
                        self._services.tiered_workspace or self._services.workspace,
                        tenant_id=self._state.tenant_id,
                    )

                ok, sleep_res, err = self._run_guarded(
                    "Library learning sleep consolidation", _sleep_step
                )
                commit_rej = bool(
                    isinstance(sleep_res, dict) and sleep_res.get("commit_rejected", False)
                )
                rb_failed = bool(
                    isinstance(sleep_res, dict) and sleep_res.get("rollback_failed", False)
                )
                stage_ok = ok and not commit_rej and not rb_failed
                stage_outcomes["library_learning"] = {
                    "ok": stage_ok,
                    "commit_rejected": commit_rej,
                    "rollback_failed": rb_failed,
                    "error": err,
                }
                if not stage_ok:
                    had_failure = True

            # 5. Memory hygiene & principled forgetting
            if self._services.tiered_workspace is not None:
                ok, _, err = self._run_guarded(
                    "Memory hygiene", self._services.tiered_workspace.run_memory_hygiene_cycle
                )
                stage_outcomes["memory_hygiene"] = {"ok": ok, "error": err}
                if not ok:
                    had_failure = True

            # 6. Propose and commit consolidation state
            dest_ws = None
            grant = None
            tiered = self._services.tiered_workspace
            if tiered is not None:
                dest_ws = tiered.persistent
                grant = tiered.system_grant
            else:
                dest_ws = self._services.workspace

            tx = None
            commit_ok = True
            consolidation_run_id = f"cons_{uuid.uuid4().hex[:12]}"
            pre_snapshot_digest = ""
            failed_batch_index: int | None = None
            batches_total = 0
            batches_committed = 0
            committed_tx_ids: list[str] = []
            partial_writes_occurred = False
            if dest_ws is not None:
                hash_fn = getattr(getattr(dest_ws, "graph", None), "canonical_hash", None)
                if callable(hash_fn):
                    try:
                        pre_snapshot_digest = str(hash_fn())
                    except Exception:
                        pre_snapshot_digest = ""
                ops: list[Any] = []
                if isinstance(self._engine, Consolidatable):
                    ops = self._engine.to_transaction_operations()

                from hbllm.hcir.nodes import ConceptNode
                from hbllm.hcir.transactions import TransactionOp, TransactionOperation
                from hbllm.hcir.types import Scope

                marker = ConceptNode(
                    id=f"consolidation_marker_{self._consolidation_count + 1}",
                    label=f"consolidation_{self._consolidation_count + 1}",
                    definition="Offline idle consolidation snapshot",
                    domain="cognitive_maintenance",
                    scope=Scope(tenant_id=self._state.tenant_id),
                    properties={
                        "timestamp": time.time(),
                        "consolidation_index": self._consolidation_count + 1,
                        "cycle_count": self._state.cycle_count,
                        "partial_failure": had_failure,
                    },
                )
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=marker.id,
                        node_data=marker.model_dump(),
                    )
                )
                stale_marker_idx = self._consolidation_count + 1 - 5
                if stale_marker_idx >= 1:
                    stale_id = f"consolidation_marker_{stale_marker_idx}"
                    if dest_ws.get_node(stale_id) is not None:
                        ops.append(
                            TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=stale_id)
                        )

                filter_fn = getattr(self._engine, "_filter_unchanged_upserts", None)
                if callable(filter_fn):
                    ops = filter_fn(dest_ws, ops)
                if self._state.tenant_id and self._state.tenant_id != "default":
                    target_scope = Scope(tenant_id=self._state.tenant_id).model_dump()
                    for op in ops:
                        nid = str(getattr(op, "node_id", "") or "")
                        nd = getattr(op, "node_data", None)
                        if isinstance(nd, dict):
                            sc = nd.get("scope")
                            # CU-R08: Only assign tenant scope to consolidation markers; never rewrite foreign/default nodes!
                            if nid.startswith("consolidation_marker_") and (
                                not isinstance(sc, dict)
                                or sc.get("tenant_id", "default") == "default"
                            ):
                                nd["scope"] = dict(target_scope)
                batch_size = 400
                batches_total = (len(ops) + batch_size - 1) // batch_size if ops else 0
                batch_journal_entries: list[dict[str, Any]] = []
                if batches_total > 0:
                    self._record_journal_event(
                        author="offline_consolidation",
                        session_id=self._session_id,
                        data={
                            "event": "offline_consolidation_intent",
                            "consolidation_run_id": consolidation_run_id,
                            "pre_snapshot_digest": pre_snapshot_digest,
                            "batches_total": batches_total,
                            "op_count": len(ops),
                            "tenant_id": self._state.tenant_id,
                        },
                    )
                for batch_idx, i in enumerate(range(0, len(ops), batch_size)):
                    batch_ops = ops[i : i + batch_size]
                    added_ids: list[str] = []
                    added_edge_ids: list[str] = []
                    prev_nodes: dict[str, dict[str, Any]] = {}
                    prev_edges: dict[str, dict[str, Any]] = {}
                    get_fn = getattr(dest_ws, "get_node", None)
                    dest_graph = getattr(dest_ws, "graph", None)
                    get_edge_fn = getattr(dest_graph, "get_edge", None)
                    edges_from_fn = getattr(dest_graph, "edges_from", None)
                    edges_to_fn = getattr(dest_graph, "edges_to", None)
                    for op in batch_ops:
                        raw_op = getattr(op, "op", "")
                        op_name = str(getattr(raw_op, "value", raw_op) or "").lower()
                        eid = str(getattr(op, "edge_id", "") or "")
                        if not eid and isinstance(getattr(op, "edge_data", None), dict):
                            eid = str(op.edge_data.get("id") or "")
                        if op_name in ("add_edge", "upsert_edge", "remove_edge", "update_edge"):
                            if eid:
                                existing_edge = get_edge_fn(eid) if callable(get_edge_fn) else None
                                if existing_edge is None:
                                    if (
                                        op_name in ("add_edge", "upsert_edge")
                                        and eid not in added_edge_ids
                                    ):
                                        added_edge_ids.append(eid)
                                else:
                                    edump = getattr(existing_edge, "model_dump", None)
                                    if callable(edump):
                                        prev_edges[eid] = edump()
                                    elif isinstance(existing_edge, dict):
                                        prev_edges[eid] = dict(existing_edge)
                            continue
                        nid = str(getattr(op, "node_id", "") or "")
                        if not nid and isinstance(getattr(op, "node_data", None), dict):
                            nid = str(op.node_data.get("id") or "")
                        if not nid:
                            continue
                        existing_node = get_fn(nid) if callable(get_fn) else None
                        if existing_node is None:
                            if nid not in added_ids:
                                added_ids.append(nid)
                        else:
                            dump_fn = getattr(existing_node, "model_dump", None)
                            if callable(dump_fn):
                                prev_nodes[nid] = dump_fn()
                            elif isinstance(existing_node, dict):
                                prev_nodes[nid] = dict(existing_node)
                            for inc_fn in (edges_from_fn, edges_to_fn):
                                if callable(inc_fn):
                                    for edge in inc_fn(nid):
                                        inc_eid = str(getattr(edge, "id", "") or "")
                                        edump = getattr(edge, "model_dump", None)
                                        if inc_eid and callable(edump):
                                            prev_edges[inc_eid] = edump()
                    pre_intent = {
                        "consolidation_run_id": consolidation_run_id,
                        "batch_index": batch_idx,
                        "added_node_ids": added_ids,
                        "added_edge_ids": added_edge_ids,
                        "prev_nodes": prev_nodes,
                        "prev_edges": prev_edges,
                    }
                    self._record_journal_event(
                        author="offline_consolidation",
                        session_id=self._session_id,
                        data={"event": "offline_consolidation_batch_intent", **pre_intent},
                    )
                    try:
                        batch_tx = dest_ws.commit_operations(
                            batch_ops,
                            author="offline_consolidation",
                            grant=grant,
                            tenant_id=self._state.tenant_id,
                        )
                    except Exception:
                        commit_ok = False
                        had_failure = True
                        failed_batch_index = batch_idx
                        # CU-R08: An exception during commit may leave unknown partial effects;
                        # persist uncertain intent so reconciliation sees all potentially touched ids.
                        partial_writes_occurred = True
                        uncertain_entry = {
                            **pre_intent,
                            "tx_id": "",
                            "uncertain": True,
                            "post_node_digests": {},
                            "post_edge_digests": {},
                        }
                        batch_journal_entries.append(uncertain_entry)
                        self._record_journal_event(
                            author="offline_consolidation",
                            session_id=self._session_id,
                            data={
                                "event": "offline_consolidation_batch_uncertain",
                                **uncertain_entry,
                            },
                        )
                        break
                    tx = batch_tx
                    if getattr(batch_tx, "is_committed", False) is not True:
                        commit_ok = False
                        had_failure = True
                        failed_batch_index = batch_idx
                        partial_writes_occurred = batches_committed > 0
                        break
                    batches_committed += 1
                    tx_id = getattr(batch_tx, "id", "")
                    if tx_id:
                        committed_tx_ids.append(str(tx_id))
                    post_node_digests: dict[str, str] = {}
                    for nid in (*added_ids, *prev_nodes.keys()):
                        nd_after = get_fn(nid) if callable(get_fn) else None
                        if nd_after is not None:
                            post_node_digests[nid] = _canonical_entity_digest(nd_after)
                    post_edge_digests: dict[str, str] = {}
                    for eid in (*added_edge_ids, *prev_edges.keys()):
                        ed_after = get_edge_fn(eid) if callable(get_edge_fn) else None
                        if ed_after is not None:
                            post_edge_digests[eid] = _canonical_entity_digest(ed_after)
                    entry = {
                        **pre_intent,
                        "tx_id": str(tx_id),
                        "post_node_digests": post_node_digests,
                        "post_edge_digests": post_edge_digests,
                    }
                    batch_journal_entries.append(entry)
                    self._record_journal_event(
                        author="offline_consolidation",
                        session_id=self._session_id,
                        data={"event": "offline_consolidation_batch_committed", **entry},
                    )
                if commit_ok and tiered is not None:
                    tiered.notify_commit()

            reconciled = False
            if partial_writes_occurred and dest_ws is not None:
                reconciled = self.reconcile_partial_consolidation(
                    dest_ws,
                    consolidation_run_id=consolidation_run_id,
                    pre_snapshot_digest=pre_snapshot_digest,
                    committed_tx_ids=committed_tx_ids,
                    batch_entries=batch_journal_entries,
                    grant=grant,
                )

            if commit_ok and not had_failure:
                self._consolidation_count += 1
                self._is_idle_consolidated = True
                event_name = "offline_consolidation_completed"
            else:
                self._is_idle_consolidated = False
                event_name = "offline_consolidation_partial_or_failed"

            journal_data: dict[str, Any] = {
                "event": event_name,
                "consolidation_run_id": consolidation_run_id,
                "pre_snapshot_digest": pre_snapshot_digest,
                "consolidation_count": self._consolidation_count,
                "replay_window": replay_window,
                "transaction_id": getattr(tx, "id", ""),
                "committed_tx_ids": committed_tx_ids,
                "batches_committed": batches_committed,
                "batches_total": batches_total,
                "failed_batch_index": failed_batch_index,
                "partial_writes_occurred": partial_writes_occurred,
                "reconciled": reconciled,
                "requires_reconciliation": partial_writes_occurred and not reconciled,
                "commit_ok": commit_ok,
                "stages": stage_outcomes,
            }
            if neuromod is not None:
                journal_data["neuromodulation"] = neuromod.state.to_dict()

            self._record_journal_event(
                author="offline_consolidation",
                session_id=self._session_id,
                data=journal_data,
            )

            logger.info(
                "Offline consolidation event=%s #%d (commit_ok=%s, author='offline_consolidation')",
                event_name,
                self._consolidation_count,
                commit_ok,
            )
            return tx
        finally:
            if neuromod is not None:
                neuromod.exit_sleep_mode()

    def reconcile_partial_consolidation(
        self,
        dest_ws: Any,
        *,
        consolidation_run_id: str,
        pre_snapshot_digest: str,
        committed_tx_ids: list[str],
        batch_entries: list[dict[str, Any]] | None = None,
        grant: Any | None = None,
    ) -> bool:
        """Apply run-scoped compensating rollback preserving unrelated writes (CU-R08).

        Prefers exact compensating TransactionOperations derived from recorded
        ``batch_entries`` (retracting only nodes added by this run and restoring
        only nodes modified by this run). Falls back to ``rollback_to_snapshot``
        only if no batch entries are present and the workspace exposes it.
        """
        if batch_entries:
            try:
                from hbllm.hcir.transactions import TransactionOp, TransactionOperation

                had_recorded_mutations = False
                total_compensated_ops = 0
                all_commits_ok = True
                quarantined_conflicts: list[str] = []
                get_fn = getattr(dest_ws, "get_node", None)
                dest_graph = getattr(dest_ws, "graph", None)
                get_edge_fn = getattr(dest_graph, "get_edge", None)
                # Undo in reverse batch order, committing EACH batch sequentially so multi-batch
                # modifications to the same node/edge restore cleanly without false CAS conflicts.
                for entry in reversed(batch_entries):
                    added_eids = list(entry.get("added_edge_ids") or ())
                    added_nids = list(entry.get("added_node_ids") or ())
                    prev_n = entry.get("prev_nodes") or {}
                    prev_e = entry.get("prev_edges") or {}
                    if added_eids or added_nids or prev_n or prev_e:
                        had_recorded_mutations = True
                    # CU-R08: Never blindly overwrite/delete uncertain-outcome batches!
                    if entry.get("uncertain") is True:
                        for eid in (*added_eids, *prev_e.keys()):
                            quarantined_conflicts.append(f"uncertain:edge:{eid}")
                        for nid in (*added_nids, *prev_n.keys()):
                            quarantined_conflicts.append(f"uncertain:node:{nid}")
                        continue
                    post_n_digs = entry.get("post_node_digests") or {}
                    post_e_digs = entry.get("post_edge_digests") or {}
                    batch_comp_ops: list[TransactionOperation] = []
                    for eid in added_eids:
                        exp_d = post_e_digs.get(eid)
                        if exp_d and callable(get_edge_fn):
                            cur_e = get_edge_fn(str(eid))
                            if cur_e is None or _canonical_entity_digest(cur_e) != exp_d:
                                quarantined_conflicts.append(f"edge:{eid}")
                                continue
                        batch_comp_ops.append(
                            TransactionOperation(op=TransactionOp.REMOVE_EDGE, edge_id=str(eid))
                        )
                    for nid in added_nids:
                        exp_d = post_n_digs.get(nid)
                        if exp_d and callable(get_fn):
                            cur_n = get_fn(str(nid))
                            if cur_n is None or _canonical_entity_digest(cur_n) != exp_d:
                                quarantined_conflicts.append(f"node:{nid}")
                                continue
                        batch_comp_ops.append(
                            TransactionOperation(op=TransactionOp.REMOVE_NODE, node_id=str(nid))
                        )
                    for nid, prev_data in prev_n.items():
                        exp_d = post_n_digs.get(nid)
                        if exp_d and callable(get_fn):
                            cur_n = get_fn(str(nid))
                            if cur_n is None or _canonical_entity_digest(cur_n) != exp_d:
                                quarantined_conflicts.append(f"node:{nid}")
                                continue
                        batch_comp_ops.append(
                            TransactionOperation(
                                op=TransactionOp.UPSERT_NODE,
                                node_id=str(nid),
                                node_data=dict(prev_data),
                            )
                        )
                    for eid, prev_edata in prev_e.items():
                        exp_d = post_e_digs.get(eid)
                        if exp_d and callable(get_edge_fn):
                            cur_e = get_edge_fn(str(eid))
                            if cur_e is None or _canonical_entity_digest(cur_e) != exp_d:
                                quarantined_conflicts.append(f"edge:{eid}")
                                continue
                        batch_comp_ops.append(
                            TransactionOperation(
                                op=TransactionOp.UPSERT_EDGE,
                                edge_id=str(eid),
                                edge_data=dict(prev_edata),
                            )
                        )
                    if batch_comp_ops:
                        comp_tx = dest_ws.commit_operations(
                            batch_comp_ops,
                            author="offline_consolidation_reconcile",
                            grant=grant,
                            tenant_id=self._state.tenant_id,
                        )
                        total_compensated_ops += len(batch_comp_ops)
                        if getattr(comp_tx, "is_committed", False) is not True:
                            all_commits_ok = False
                            break
                ok = (
                    all_commits_ok
                    and not quarantined_conflicts
                    and (total_compensated_ops > 0 or not had_recorded_mutations)
                )
                self._record_journal_event(
                    author="offline_consolidation",
                    session_id=self._session_id,
                    data={
                        "event": "offline_consolidation_reconciled",
                        "consolidation_run_id": consolidation_run_id,
                        "compensated_ops": total_compensated_ops,
                        "quarantined_conflicts": quarantined_conflicts,
                        "ok": ok,
                    },
                )
                return ok
            except Exception as exc:
                logger.error(
                    "Failed compensating reconciliation for %s: %s",
                    consolidation_run_id,
                    exc,
                )
                return False

        rollback_fn = getattr(dest_ws, "rollback_to_snapshot", None)
        if not callable(rollback_fn) or not pre_snapshot_digest:
            logger.warning(
                "Partial consolidation %s requires manual reconciliation (txs=%s)",
                consolidation_run_id,
                committed_tx_ids,
            )
            return False
        try:
            res = rollback_fn(pre_snapshot_digest)
            ok = res is not False
            logger.info(
                "Reconciled partial consolidation %s via snapshot %s (ok=%s)",
                consolidation_run_id,
                pre_snapshot_digest[:12],
                ok,
            )
            return ok
        except Exception as exc:
            logger.error(
                "Failed to reconcile partial consolidation %s: %s",
                consolidation_run_id,
                exc,
            )
            return False

    def recover_incomplete_consolidations(self) -> list[str]:
        """Scan cognitive_journal for incomplete consolidation runs and reconcile them (CU-R08).

        Reconstructs per-batch state from intent, commit, uncertainty, and reconciliation
        events. Runs with uncertain/intent-only batches or failed reconciliation are
        quarantined (NOT marked terminal or returned as recovered) so subsequent scans
        keep unresolved work observable without calling global snapshot rollback.
        """
        journal = self._services.cognitive_journal
        if journal is None or not callable(getattr(journal, "replay", None)):
            return []
        tiered = self._services.tiered_workspace
        dest_ws = tiered.persistent if tiered is not None else self._services.workspace
        grant = tiered.system_grant if tiered is not None else None
        if dest_ws is None:
            return []

        intents: dict[str, dict[str, Any]] = {}
        batches_by_run: dict[str, dict[int, dict[str, Any]]] = {}
        terminal_runs: set[str] = set()
        quarantined_state: dict[str, tuple[bool, tuple[int, ...]]] = {}
        for ev in journal.replay(from_seq=0):
            data = getattr(ev, "data", None)
            if not isinstance(data, dict):
                continue
            ev_name = str(data.get("event") or "")
            run_id = str(data.get("consolidation_run_id") or "")
            if not run_id:
                continue
            if ev_name == "offline_consolidation_intent":
                intents[run_id] = data
            elif ev_name == "offline_consolidation_batch_intent":
                b_idx = int(data.get("batch_index", len(batches_by_run.get(run_id, {}))))
                batches_by_run.setdefault(run_id, {}).setdefault(b_idx, {**data, "uncertain": True})
            elif ev_name == "offline_consolidation_batch_uncertain":
                b_idx = int(data.get("batch_index", len(batches_by_run.get(run_id, {}))))
                batches_by_run.setdefault(run_id, {})[b_idx] = {**data, "uncertain": True}
            elif ev_name == "offline_consolidation_batch_committed":
                b_idx = int(data.get("batch_index", len(batches_by_run.get(run_id, {}))))
                batches_by_run.setdefault(run_id, {})[b_idx] = dict(data)
            elif ev_name == "offline_consolidation_completed":
                terminal_runs.add(run_id)
            elif ev_name == "offline_consolidation_recovered":
                if data.get("reconciled") is True and data.get("requires_reconciliation") is False:
                    terminal_runs.add(run_id)
            elif ev_name == "offline_consolidation_partial_or_failed":
                if data.get("requires_reconciliation") is False and (
                    data.get("reconciled") is True or data.get("partial_writes_occurred") is False
                ):
                    terminal_runs.add(run_id)
            elif ev_name == "offline_consolidation_quarantined":
                raw_idxs = data.get("batch_indices") or ()
                norm_idxs = (
                    tuple(sorted(int(i) for i in raw_idxs))
                    if isinstance(raw_idxs, (list, tuple))
                    else ()
                )
                quarantined_state[run_id] = (bool(data.get("has_uncertain_batch")), norm_idxs)

        recovered_runs: list[str] = []
        for run_id, intent_data in intents.items():
            if run_id in terminal_runs:
                continue
            batch_map = batches_by_run.get(run_id, {})
            batch_entries = [batch_map[k] for k in sorted(batch_map)]
            committed_tx_ids = [str(b.get("tx_id") or "") for b in batch_entries if b.get("tx_id")]
            pre_digest = str(intent_data.get("pre_snapshot_digest") or "")
            has_uncertain = any(b.get("uncertain") is True for b in batch_entries)
            batch_indices = tuple(sorted(batch_map))
            q_sig = (has_uncertain, batch_indices)
            if not batch_entries or has_uncertain:
                reconciled = False
            else:
                reconciled = self.reconcile_partial_consolidation(
                    dest_ws,
                    consolidation_run_id=run_id,
                    pre_snapshot_digest=pre_digest,
                    committed_tx_ids=committed_tx_ids,
                    batch_entries=batch_entries,
                    grant=grant,
                )
            if reconciled:
                self._record_journal_event(
                    author="offline_consolidation",
                    session_id=self._session_id,
                    data={
                        "event": "offline_consolidation_recovered",
                        "consolidation_run_id": run_id,
                        "pre_snapshot_digest": pre_digest,
                        "batches_found": len(batch_entries),
                        "reconciled": True,
                        "requires_reconciliation": False,
                    },
                )
                recovered_runs.append(run_id)
            elif quarantined_state.get(run_id) != q_sig:
                self._record_journal_event(
                    author="offline_consolidation",
                    session_id=self._session_id,
                    data={
                        "event": "offline_consolidation_quarantined",
                        "consolidation_run_id": run_id,
                        "pre_snapshot_digest": pre_digest,
                        "batches_found": len(batch_entries),
                        "batch_indices": list(batch_indices),
                        "has_uncertain_batch": has_uncertain,
                        "reconciled": False,
                        "requires_reconciliation": True,
                    },
                )
        return recovered_runs

    async def start_autonomous_loop(
        self,
        idle_threshold: float = 2.0,
        check_interval: float = 0.05,
    ) -> asyncio.Task[None]:
        """Start the background autonomous worker monitoring idle threshold for offline consolidation."""
        await self.stop_autonomous_loop()
        self._idle_threshold = idle_threshold
        if self._last_observation_time <= 0:
            self._last_observation_time = time.monotonic()
        self._is_running = True
        self._autonomous_task = asyncio.create_task(
            self._autonomous_worker(check_interval=check_interval)
        )
        return self._autonomous_task

    async def stop_autonomous_loop(self) -> None:
        """Stop the background autonomous consolidation worker."""
        if self._autonomous_task is not None:
            self._autonomous_task.cancel()
            try:
                await self._autonomous_task
            except (asyncio.CancelledError, Exception):
                pass
            self._autonomous_task = None

    async def _autonomous_worker(self, check_interval: float = 0.05) -> None:
        """Background event-driven worker monitoring sensory inactivity without polling loops."""
        try:
            while self._is_running:
                try:
                    await asyncio.wait_for(
                        self._observation_event.wait(),
                        timeout=self._idle_threshold,
                    )
                    self._observation_event.clear()
                except asyncio.TimeoutError:
                    if self._last_observation_time > 0 and not self._is_idle_consolidated:
                        await self.run_offline_consolidation()
        except asyncio.CancelledError:
            pass
