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
import math
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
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
    assigned_generation: int | None = None
    reservation_token: str | None = None
    created_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class TaskReservation:
    """Immutable lease binding a routed task to a specific worker generation and token."""

    task_id: str
    worker_id: str
    worker_generation: int
    reservation_token: str
    domain: str


def _snapshot_worker(worker: CognitionWorker) -> CognitionWorker:
    return replace(
        worker,
        specializations=list(worker.specializations),
        performance=dict(worker.performance),
    )


class CognitionRouter:
    """Routes cognitive tasks to healthy specialized workers with owned reservations."""

    def __init__(self, *, heartbeat_timeout_s: float = 60.0, max_history: int = 1000) -> None:
        if (
            isinstance(heartbeat_timeout_s, bool)
            or not isinstance(heartbeat_timeout_s, (int, float))
            or not math.isfinite(float(heartbeat_timeout_s))
            or float(heartbeat_timeout_s) < 0.0
        ):
            raise ValueError(f"Invalid heartbeat_timeout_s: {heartbeat_timeout_s!r}")
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 1:
            raise ValueError(f"Invalid max_history: {max_history!r}")
        self._lock = threading.RLock()
        self._workers: dict[str, CognitionWorker] = {}
        self._worker_generations: dict[str, int] = {}
        self._task_history: deque[CognitionTask] = deque(maxlen=max_history)
        self._total_tasks_routed = 0
        self._domain_map: dict[str, list[str]] = {}
        self._active_tasks: dict[str, TaskReservation] = {}
        self._heartbeat_timeout_s = float(heartbeat_timeout_s)

    # ─── Worker Management ───────────────────────────────────────────

    def register_worker(
        self,
        worker_id: str,
        specializations: list[str],
        capacity: int = 10,
    ) -> CognitionWorker:
        """Register or replace a cognitive worker with bounded capacity and monotonic generation."""
        if not isinstance(worker_id, str) or not worker_id.strip():
            raise ValueError(f"worker_id must be a non-empty string, got {worker_id!r}")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
            raise ValueError(f"Worker capacity must be > 0, got {capacity!r}")
        clean_specs = list(dict.fromkeys(specializations))

        with self._lock:
            prev = self._workers.get(worker_id)
            next_gen = self._worker_generations.get(worker_id, 0) + 1
            self._worker_generations[worker_id] = next_gen
            if prev is not None:
                for tid, res in list(self._active_tasks.items()):
                    if res.worker_id == worker_id and res.worker_generation != next_gen:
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
            return _snapshot_worker(worker)

    def deregister_worker(self, worker_id: str) -> None:
        with self._lock:
            worker = self._workers.pop(worker_id, None)
            if worker:
                for tid, res in list(self._active_tasks.items()):
                    if res.worker_id == worker_id:
                        self._active_tasks.pop(tid, None)
                for domain, wids in list(self._domain_map.items()):
                    if worker_id in wids:
                        wids.remove(worker_id)
                        if not wids:
                            del self._domain_map[domain]

    def heartbeat(self, worker_id: str, *, generation: int | None = None) -> bool:
        """Record a heartbeat for *worker_id*, optionally fenced by *generation*."""
        with self._lock:
            worker = self._workers.get(worker_id)
            if worker is None:
                return False
            if generation is not None and worker.generation != generation:
                return False
            worker.last_heartbeat = time.monotonic()
            worker.is_healthy = True
            return True

    def _refresh_health_locked(self) -> None:
        if self._heartbeat_timeout_s <= 0.0:
            return
        now = time.monotonic()
        for worker in self._workers.values():
            if worker.is_healthy and (now - worker.last_heartbeat) > self._heartbeat_timeout_s:
                worker.is_healthy = False

    # ─── Routing ─────────────────────────────────────────────────────

    def route(self, task: CognitionTask) -> CognitionWorker | None:
        """Route a task to the best available healthy worker, binding an exclusive token."""
        if not isinstance(task.task_id, str) or not task.task_id.strip():
            raise ValueError(f"task.task_id must be a non-empty string, got {task.task_id!r}")
        with self._lock:
            if task.task_id in self._active_tasks:
                logger.warning("Rejecting duplicate active task reservation '%s'", task.task_id)
                return None

            self._refresh_health_locked()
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
            self._assign_locked(task, selected)
            return _snapshot_worker(selected)

    def route_with_reservation(self, task: CognitionTask) -> TaskReservation | None:
        """Route a task and return the immutable TaskReservation handle directly."""
        if not isinstance(task.task_id, str) or not task.task_id.strip():
            raise ValueError(f"task.task_id must be a non-empty string, got {task.task_id!r}")
        with self._lock:
            worker = self.route(task)
            if worker is None:
                return None
            return self._active_tasks.get(task.task_id)

    def release(
        self,
        worker_id: str,
        task_id: str,
        reservation_token: str,
        *,
        success: bool = True,
        generation: int | None = None,
    ) -> bool:
        """Release worker capacity ONLY when caller supplies matching reservation_token and owner."""
        if not isinstance(reservation_token, str) or not reservation_token:
            return False
        with self._lock:
            res = self._active_tasks.get(task_id)
            if res is None:
                return False
            if res.worker_id != worker_id:
                return False
            if not secrets.compare_digest(res.reservation_token, reservation_token):
                return False
            if generation is not None and res.worker_generation != generation:
                return False

            worker = self._workers.get(worker_id)
            if worker is None or worker.generation != res.worker_generation:
                self._active_tasks.pop(task_id, None)
                return False

            self._active_tasks.pop(task_id, None)
            worker.current_load = max(0, worker.current_load - 1)
            prev_score = worker.performance.get(res.domain, 0.5)
            obs = 1.0 if bool(success) else 0.0
            worker.performance[res.domain] = 0.8 * prev_score + 0.2 * obs
            return True

    def release_reservation(self, reservation: TaskReservation, *, success: bool = True) -> bool:
        """Release worker capacity using an immutable TaskReservation returned at dispatch."""
        return self.release(
            reservation.worker_id,
            reservation.task_id,
            reservation.reservation_token,
            success=success,
            generation=reservation.worker_generation,
        )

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
        scored.sort(key=lambda item: (-item[0], -item[1], item[2].worker_id))
        if scored and scored[0][0] > 0.5:
            return scored[0][2]
        return None

    def _assign_locked(self, task: CognitionTask, worker: CognitionWorker) -> None:
        token = secrets.token_hex(16)
        task.assigned_worker = worker.worker_id
        task.assigned_generation = worker.generation
        task.reservation_token = token
        worker.current_load += 1
        self._active_tasks[task.task_id] = TaskReservation(
            task_id=task.task_id,
            worker_id=worker.worker_id,
            worker_generation=worker.generation,
            reservation_token=token,
            domain=task.domain,
        )
        redacted_task = replace(task, reservation_token=None, payload=dict(task.payload))
        self._task_history.append(redacted_task)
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
        with self._lock:
            for task in sorted(subtasks, key=lambda t: t.priority):
                worker = self.route(task)
                if worker:
                    assignments.setdefault(worker.worker_id, []).append(task)
        return assignments

    # ─── Stats ───────────────────────────────────────────────────────

    def get_cluster_status(self) -> dict[str, Any]:
        with self._lock:
            self._refresh_health_locked()
            workers = [
                {
                    "id": w.worker_id,
                    "generation": w.generation,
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
