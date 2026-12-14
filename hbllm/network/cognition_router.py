"""
Cognition Router — distributes cognitive tasks across specialized brain instances.

Enables parallel reasoning by routing different task types to
specialized cognitive clusters based on domain expertise.

Architecture:
- Brain A → reasoning (math, logic, planning)
- Brain B → research (information retrieval, summarization)
- Brain C → creative (writing, brainstorming)
- Brain D → verification (fact-checking, code review)
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class CognitionWorker:
    """A registered cognitive worker with specialization and generation binding."""

    worker_id: str
    specializations: list[str]  # domains this worker excels at
    capacity: int = 10  # max concurrent tasks
    current_load: int = 0
    performance: dict[str, float] = field(default_factory=dict)  # domain → score
    is_healthy: bool = True
    last_heartbeat: float = field(default_factory=time.monotonic)
    generation: int = 1


@dataclass
class CognitionTask:
    """A cognitive task to be routed."""

    task_id: str
    domain: str  # reasoning | research | creative | verification | general
    priority: int = 5  # 1 = highest, 10 = lowest
    payload: dict[str, Any] = field(default_factory=dict)
    assigned_worker: str | None = None
    created_at: float = field(default_factory=time.time)


class CognitionRouter:
    """Routes cognitive tasks to healthy specialized workers with owned reservations."""

    def __init__(self, *, heartbeat_timeout_s: float = 60.0, max_history: int = 1000) -> None:
        self._workers: dict[str, CognitionWorker] = {}
        self._task_history: deque[CognitionTask] = deque(maxlen=max(1, max_history))
        self._total_tasks_routed = 0
        self._domain_map: dict[str, list[str]] = {}
        self._active_tasks: dict[str, tuple[str, int, str]] = {}
        self._heartbeat_timeout_s = float(heartbeat_timeout_s)

    # ─── Worker Management ───────────────────────────────────────────

    def register_worker(
        self,
        worker_id: str,
        specializations: list[str],
        capacity: int = 10,
    ) -> CognitionWorker:
        """Register or replace a cognitive worker with bounded capacity and clean ownership."""
        if capacity <= 0:
            raise ValueError(f"Worker capacity must be > 0, got {capacity}")
        clean_specs = list(dict.fromkeys(specializations))

        prev = self._workers.get(worker_id)
        next_gen = (prev.generation + 1) if prev is not None else 1
        if prev is not None:
            # Invalidate prior-generation active reservations & clean old domains
            for tid, (wid, gen, _dom) in list(self._active_tasks.items()):
                if wid == worker_id and gen != next_gen:
                    self._active_tasks.pop(tid, None)
            for dom, wids in list(self._domain_map.items()):
                if worker_id in wids:
                    wids.remove(worker_id)
                    if not wids:
                        del self._domain_map[dom]

        worker = CognitionWorker(
            worker_id=worker_id,
            specializations=clean_specs,
            capacity=int(capacity),
            performance=dict(prev.performance) if prev is not None else {},
            generation=next_gen,
        )
        self._workers[worker_id] = worker
        for domain in clean_specs:
            self._domain_map.setdefault(domain, []).append(worker_id)
        logger.info("Registered worker %s (gen=%d): %s", worker_id, next_gen, clean_specs)
        return worker

    def deregister_worker(self, worker_id: str) -> None:
        worker = self._workers.pop(worker_id, None)
        if worker:
            for tid, (wid, _gen, _dom) in list(self._active_tasks.items()):
                if wid == worker_id:
                    self._active_tasks.pop(tid, None)
            for domain, wids in list(self._domain_map.items()):
                if worker_id in wids:
                    wids.remove(worker_id)
                    if not wids:
                        del self._domain_map[domain]

    def heartbeat(self, worker_id: str) -> None:
        if worker_id in self._workers:
            self._workers[worker_id].last_heartbeat = time.monotonic()
            self._workers[worker_id].is_healthy = True

    def _refresh_health(self) -> None:
        if self._heartbeat_timeout_s <= 0:
            return
        now = time.monotonic()
        for worker in self._workers.values():
            if worker.is_healthy and (now - worker.last_heartbeat) > self._heartbeat_timeout_s:
                worker.is_healthy = False

    # ─── Routing ─────────────────────────────────────────────────────

    def route(self, task: CognitionTask) -> CognitionWorker | None:
        """Route a task to the best available healthy worker, rejecting duplicate live task IDs."""
        if task.task_id in self._active_tasks:
            logger.warning("Rejecting duplicate active task reservation '%s'", task.task_id)
            return None

        self._refresh_health()
        available = [
            w for w in self._workers.values() if w.is_healthy and w.current_load < w.capacity
        ]

        if not available:
            logger.warning("No available workers for task %s", task.task_id)
            return None

        selected = (
            self._find_specialist(task.domain, available)
            or self._find_best_performer(task.domain, available)
            or min(available, key=lambda w: (w.current_load / w.capacity, w.worker_id))
        )
        self._assign(task, selected)
        return selected

    def release(self, worker_id: str, task_id: str, success: bool = True) -> bool:
        """Release worker capacity ONLY when caller holds valid ownership of active task_id."""
        ownership = self._active_tasks.get(task_id)
        if ownership is None:
            return False
        owner_id, owner_gen, domain = ownership
        if owner_id != worker_id:
            return False
        worker = self._workers.get(worker_id)
        if worker is None or worker.generation != owner_gen:
            self._active_tasks.pop(task_id, None)
            return False

        self._active_tasks.pop(task_id, None)
        worker.current_load = max(0, worker.current_load - 1)
        prev_score = worker.performance.get(domain, 0.5)
        obs = 1.0 if success else 0.0
        worker.performance[domain] = 0.8 * prev_score + 0.2 * obs
        return True

    def _find_specialist(
        self, domain: str, available: list[CognitionWorker]
    ) -> CognitionWorker | None:
        specialists = [w for w in available if domain in w.specializations]
        if not specialists:
            return None
        return min(
            specialists,
            key=lambda w: (
                w.current_load / w.capacity,
                -w.performance.get(domain, 0.5),
                w.worker_id,
            ),
        )

    def _find_best_performer(
        self, domain: str, available: list[CognitionWorker]
    ) -> CognitionWorker | None:
        scored = [
            (w.performance.get(domain, 0.5), -(w.current_load / w.capacity), w) for w in available
        ]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        if scored and scored[0][0] > 0.5:
            return scored[0][2]
        return None

    def _assign(self, task: CognitionTask, worker: CognitionWorker) -> None:
        task.assigned_worker = worker.worker_id
        worker.current_load += 1
        self._active_tasks[task.task_id] = (worker.worker_id, worker.generation, task.domain)
        self._task_history.append(task)
        self._total_tasks_routed += 1
        logger.debug(
            "Assigned task %s → worker %s (gen=%d)",
            task.task_id,
            worker.worker_id,
            worker.generation,
        )

    # ─── Parallel Execution ──────────────────────────────────────────

    def split_and_route(
        self,
        subtasks: list[CognitionTask],
    ) -> dict[str, list[CognitionTask]]:
        """Route multiple subtasks ordered by priority (1 = highest, 10 = lowest)."""
        assignments: dict[str, list[CognitionTask]] = {}
        for task in sorted(subtasks, key=lambda t: t.priority):
            worker = self.route(task)
            if worker:
                assignments.setdefault(worker.worker_id, []).append(task)
        return assignments

    # ─── Stats ───────────────────────────────────────────────────────

    def get_cluster_status(self) -> dict[str, Any]:
        self._refresh_health()
        workers = [
            {
                "id": w.worker_id,
                "specializations": list(w.specializations),
                "load": f"{w.current_load}/{w.capacity}",
                "healthy": w.is_healthy,
            }
            for w in self._workers.values()
        ]
        return {
            "total_workers": len(self._workers),
            "total_tasks_routed": self._total_tasks_routed,
            "active_tasks": len(self._active_tasks),
            "workers": workers,
        }
