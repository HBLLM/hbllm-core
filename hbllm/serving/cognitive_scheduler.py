"""
Cognitive Scheduler — Central resource arbitration for background tasks.

The Cognitive Scheduler is the "OS scheduler" for HBLLM. It ensures that
background cognitive work (memory consolidation, goal planning, plugin
watchers, proactive reasoning) doesn't starve the interactive path.

Architecture::

    Interactive Path (user messages)
        ↓
    ConversationBus  →  Executive  (PRIORITY: HIGH)

    Background Path (autonomous work)
        ↓
    ServingTaskScheduler  →  TaskQueue  →  Worker Pool  (PRIORITY: LOW)
        ↓
    Arbiter decides: run now / defer / drop

Resources managed:
    - LLM inference slots (bounded by concurrent call limit)
    - Memory I/O (reads/writes to SQLite/vector DBs)
    - CPU-bound work (SNN, code execution)
    - Network I/O (API calls, web research)

Priority levels::

    INTERACTIVE  → User is waiting for a response (immediate)
    BACKGROUND   → Autonomous tasks (can wait 5-30s)
    MAINTENANCE  → Consolidation, cleanup, compaction (can wait minutes)
    IDLE         → Curiosity, exploration (only when fully idle)

Usage::

    from hbllm.serving.cognitive_scheduler import ServingTaskScheduler

    scheduler = ServingTaskScheduler(max_concurrent_llm=3)
    await scheduler.start()

    # Submit interactive work (bypasses queue)
    result = await scheduler.submit_interactive(coro)

    # Submit background work
    task_id = await scheduler.submit_background(coro, name="consolidation")

    # Submit maintenance work
    task_id = await scheduler.schedule_recurring(
        coro_factory, interval_s=300, name="memory-compaction"
    )
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Priority & Task State
# ═══════════════════════════════════════════════════════════════════════════


class TaskPriority(IntEnum):
    """Scheduling priority (higher value = higher priority)."""

    IDLE = 0  # Curiosity, exploration
    MAINTENANCE = 1  # Consolidation, compaction
    BACKGROUND = 2  # Autonomous reasoning, plugin work
    INTERACTIVE = 3  # User-facing responses


class TaskState:
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    DEFERRED = "deferred"
    EXPIRED = "expired"
    REJECTED = "rejected"
    UNKNOWN = "unknown"
    UNAVAILABLE = "unavailable"
    PARTIAL = "partial"
    PENDING_INTERVENTION = "pending_intervention"
    CONFLICTED = "conflicted"
    UNSUPPORTED = "unsupported"


# ═══════════════════════════════════════════════════════════════════════════
# Scheduled Task
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class ScheduledTask:
    """A task managed by the ServingTaskScheduler."""

    id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    name: str = ""
    priority: TaskPriority = TaskPriority.BACKGROUND
    state: str = TaskState.PENDING
    coro: Any = None  # The coroutine to execute
    result: Any = None
    error: str | None = None
    tenant_id: str | None = None
    principal_id: str | None = None
    generation: int = 0
    recurring_id: str | None = None
    deadline_mono: float | None = None
    allowed_effect_class: str = "pure_alu"
    accepted: bool = True
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    completed_at: float = 0.0
    timeout_s: float = 120.0

    @property
    def elapsed_ms(self) -> float:
        if self.started_at == 0:
            return 0.0
        end = self.completed_at or time.time()
        return (end - self.started_at) * 1000


# ═══════════════════════════════════════════════════════════════════════════
# Resource Slots
# ═══════════════════════════════════════════════════════════════════════════


class ResourceSlots:
    """Bounded semaphore pool for different resource types."""

    def __init__(
        self,
        max_llm: int = 3,
        max_memory_io: int = 5,
        max_cpu: int = 2,
        max_network: int = 5,
    ) -> None:
        self.llm = asyncio.Semaphore(max_llm)
        self.memory_io = asyncio.Semaphore(max_memory_io)
        self.cpu = asyncio.Semaphore(max_cpu)
        self.network = asyncio.Semaphore(max_network)

        self._counts = {
            "llm": max_llm,
            "memory_io": max_memory_io,
            "cpu": max_cpu,
            "network": max_network,
        }

    def stats(self) -> dict[str, Any]:
        return {k: v for k, v in self._counts.items()}


# ═══════════════════════════════════════════════════════════════════════════
# Cognitive Scheduler
# ═══════════════════════════════════════════════════════════════════════════


class ServingTaskScheduler:
    """Central resource arbitrator for background cognitive tasks.

    Ensures background work (consolidation, planning, proactive
    reasoning, plugin watchers) doesn't starve the interactive path.
    """

    def __init__(
        self,
        max_concurrent_llm: int = 3,
        max_concurrent_background: int = 5,
        max_queue_size: int = 100,
        *,
        persistence_path: str | None = None,
        require_typed_receipt: bool = False,
    ) -> None:
        self._resources = ResourceSlots(max_llm=max_concurrent_llm)
        self._max_concurrent_bg = max_concurrent_background
        self._max_queue = max_queue_size
        self._persistence_path = persistence_path
        self._require_typed_receipt = require_typed_receipt

        # Priority queue (sorted by priority descending, then creation time)
        self._queue: asyncio.PriorityQueue[tuple[int, float, ScheduledTask]] = (
            asyncio.PriorityQueue(maxsize=max_queue_size)
        )

        # Active tasks (including in-flight asyncio.Task handles for real cancellation, CU-R09)
        self._active: dict[str, ScheduledTask] = {}
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._active_by_recurring: dict[str, set[str]] = {}
        self._completed: list[ScheduledTask] = []  # Ring buffer of last 50

        # Background workers & generation-fenced recurring tasks
        self._workers: list[asyncio.Task[None]] = []
        self._recurring: dict[str, asyncio.Task[None]] = {}
        self._recurring_specs: dict[str, dict[str, Any]] = {}
        self._recurring_generations: dict[str, int] = {}
        self._cancelled_recurring: set[str] = set()
        self._task_states: dict[str, ScheduledTask] = {}

        self._started = False
        self._interactive_count = 0
        self._background_count = 0
        if self._persistence_path:
            self._load_persisted_state()

    def _persist_state(self) -> None:
        """Persist recurring specs & terminal/in-flight task states for restart recovery (CU-R09)."""
        if not self._persistence_path:
            return
        import json as _json
        from pathlib import Path as _Path

        try:
            p = _Path(self._persistence_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "recurring_specs": self._recurring_specs,
                "recurring_generations": self._recurring_generations,
                "tasks": {
                    tid: {
                        "id": t.id,
                        "name": t.name,
                        "state": t.state,
                        "error": t.error,
                        "tenant_id": t.tenant_id,
                        "principal_id": t.principal_id,
                        "recurring_id": t.recurring_id,
                        "generation": t.generation,
                        "created_at": t.created_at,
                        "completed_at": t.completed_at,
                    }
                    for tid, t in list(self._task_states.items())[-200:]
                },
            }
            import os as _os
            import tempfile as _tempfile

            raw_json = _json.dumps(payload, indent=2)
            fd, tmp_name = _tempfile.mkstemp(dir=str(p.parent), prefix=".sched_", suffix=".tmp")
            try:
                with _os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(raw_json)
                    fh.flush()
                    _os.fsync(fh.fileno())
                _os.replace(tmp_name, p)
            except BaseException:
                try:
                    _os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception as exc:
            logger.warning("Scheduler persistence write failed: %s", exc)

    def _load_persisted_state(self) -> None:
        """Load persisted scheduler state; mark interrupted RUNNING tasks as UNKNOWN (CU-R09)."""
        if not self._persistence_path:
            return
        import json as _json
        from pathlib import Path as _Path

        p = _Path(self._persistence_path)
        if not p.is_file():
            return
        try:
            data = _json.loads(p.read_text(encoding="utf-8"))
            self._recurring_specs = dict(data.get("recurring_specs") or {})
            self._recurring_generations = {
                str(k): int(v) for k, v in (data.get("recurring_generations") or {}).items()
            }
            for tid, row in (data.get("tasks") or {}).items():
                st = str(row.get("state") or TaskState.UNKNOWN)
                err = row.get("error")
                if st in (TaskState.RUNNING, TaskState.PENDING):
                    st = TaskState.UNKNOWN
                    err = err or "interrupted_by_restart_reconciliation_required"
                self._task_states[str(tid)] = ScheduledTask(
                    id=str(tid),
                    name=str(row.get("name") or ""),
                    state=st,
                    error=err,
                    tenant_id=row.get("tenant_id"),
                    principal_id=row.get("principal_id"),
                    recurring_id=row.get("recurring_id"),
                    generation=int(row.get("generation") or 0),
                    created_at=float(row.get("created_at") or 0.0),
                    completed_at=float(row.get("completed_at") or 0.0),
                )
        except Exception as exc:
            logger.warning("Scheduler persistence load failed: %s", exc)

    @staticmethod
    def next_dst_aware_run_utc(
        local_hour: int, local_minute: int, timezone_name: str, *, after_epoch: float | None = None
    ) -> float:
        """Compute next UTC epoch for a local wall-clock time honoring DST transitions (CU-R09/E39)."""
        from datetime import datetime, timedelta, timezone
        from zoneinfo import ZoneInfo

        tz = ZoneInfo(timezone_name)
        base_utc = (
            datetime.fromtimestamp(after_epoch, tz=timezone.utc)
            if after_epoch is not None
            else datetime.now(tz=timezone.utc)
        )
        local_now = base_utc.astimezone(tz)
        candidate_local = local_now.replace(
            hour=local_hour, minute=local_minute, second=0, microsecond=0
        )
        if candidate_local <= local_now:
            candidate_local = (local_now + timedelta(days=1)).replace(
                hour=local_hour, minute=local_minute, second=0, microsecond=0
            )
        return candidate_local.astimezone(timezone.utc).timestamp()

    # ── Lifecycle ────────────────────────────────────────────────────────

    async def start(self, num_workers: int = 3) -> None:
        """Start the scheduler with background worker pool."""
        if self._started:
            return

        for i in range(num_workers):
            worker = asyncio.create_task(self._worker_loop(f"worker-{i}"))
            self._workers.append(worker)

        self._started = True
        logger.info(
            "ServingTaskScheduler started (%d workers, %d max LLM slots)",
            num_workers,
            self._resources._counts["llm"],
        )

    async def stop(self) -> None:
        """Stop all workers and cancel pending tasks."""
        self._started = False

        # Cancel recurring tasks
        for name, task in self._recurring.items():
            task.cancel()
        self._recurring.clear()

        # Cancel workers
        for w in self._workers:
            w.cancel()
        self._workers.clear()

        # Cancel active tasks
        for task_id, task in self._active.items():
            task.state = TaskState.CANCELLED
        self._active.clear()

        logger.info("ServingTaskScheduler stopped")

    # ── Submit Methods ───────────────────────────────────────────────────

    async def submit_interactive(self, coro: Coroutine[Any, Any, Any]) -> Any:
        """Submit work on the interactive (user-facing) path.

        Bypasses the queue entirely — runs immediately with resource
        acquisition. Interactive work always gets priority.

        Args:
            coro: Coroutine to execute.

        Returns:
            Result of the coroutine.
        """
        self._interactive_count += 1
        async with self._resources.llm:
            return await coro

    @staticmethod
    def _close_coro(coro: Any) -> None:
        if inspect.iscoroutine(coro):
            try:
                coro.close()
            except (RuntimeError, GeneratorExit) as exc:
                logger.debug("Failed closing rejected coroutine: %s", exc)

    def _record_task_state(self, task: ScheduledTask) -> None:
        self._task_states[task.id] = task
        if len(self._task_states) > 500:
            oldest = next(iter(self._task_states))
            self._task_states.pop(oldest, None)

    def get_task_status(self, task_id: str) -> str | None:
        """Return the tracked state for *task_id*, if known."""
        task = self._task_states.get(task_id)
        return task.state if task is not None else None

    async def submit_background(
        self,
        coro: Coroutine[Any, Any, Any],
        *,
        name: str = "",
        priority: TaskPriority = TaskPriority.BACKGROUND,
        timeout_s: float = 120.0,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        deadline_mono: float | None = None,
        recurring_id: str | None = None,
        generation: int = 0,
        allowed_effect_class: str = "pure_alu",
    ) -> str:
        """Submit background work to the scheduler queue with explicit scope and budget."""
        task = ScheduledTask(
            name=name or f"bg-{self._background_count}",
            priority=priority,
            coro=coro,
            timeout_s=timeout_s,
            tenant_id=tenant_id,
            principal_id=principal_id,
            deadline_mono=deadline_mono,
            recurring_id=recurring_id,
            generation=generation,
            allowed_effect_class=allowed_effect_class,
        )

        # Priority queue sorts ascending — negate priority for descending
        sort_key = (-int(priority), task.created_at)
        try:
            self._queue.put_nowait((sort_key[0], sort_key[1], task))
        except asyncio.QueueFull:
            logger.warning("Scheduler queue full — rejecting task '%s'", task.name)
            self._close_coro(coro)
            task.coro = None
            task.state = TaskState.REJECTED
            task.accepted = False
            task.error = "queue_full"
            self._record_task_state(task)
            return task.id

        self._record_task_state(task)
        self._background_count += 1
        logger.debug("Queued background task '%s' (priority=%s)", task.name, priority.name)
        return task.id

    async def submit_maintenance(
        self,
        coro: Coroutine[Any, Any, Any],
        *,
        name: str = "",
        timeout_s: float = 300.0,
    ) -> str:
        """Submit maintenance work (lowest interactive priority)."""
        return await self.submit_background(
            coro,
            name=name,
            priority=TaskPriority.MAINTENANCE,
            timeout_s=timeout_s,
        )

    def schedule_recurring(
        self,
        coro_factory: Callable[[], Coroutine[Any, Any, Any]],
        interval_s: float,
        *,
        name: str = "recurring",
        priority: TaskPriority = TaskPriority.MAINTENANCE,
        tenant_id: str | None = None,
        principal_id: str | None = None,
        allowed_effect_class: str = "pure_alu",
    ) -> str:
        """Schedule a recurring task with generation fencing."""
        task_id = str(uuid.uuid4())[:12]
        gen = self._recurring_generations.get(task_id, 0) + 1
        self._recurring_generations[task_id] = gen
        self._cancelled_recurring.discard(task_id)

        async def _loop() -> None:
            while self._started and task_id not in self._cancelled_recurring:
                try:
                    await asyncio.sleep(interval_s)
                    if self._started and task_id not in self._cancelled_recurring:
                        coro = coro_factory()
                        await self.submit_background(
                            coro,
                            name=f"{name}-tick",
                            priority=priority,
                            tenant_id=tenant_id,
                            principal_id=principal_id,
                            recurring_id=task_id,
                            generation=gen,
                            allowed_effect_class=allowed_effect_class,
                        )
                except asyncio.CancelledError:
                    return
                except Exception:
                    logger.exception("Error in recurring task '%s'", name)
                    await asyncio.sleep(5.0)

        self._recurring[task_id] = asyncio.create_task(_loop())
        logger.info(
            "Scheduled recurring task '%s' every %.0fs (id=%s, gen=%d)",
            name,
            interval_s,
            task_id,
            gen,
        )
        return task_id

    def cancel_recurring(self, task_id: str) -> bool:
        """Cancel a recurring task, fence queued ticks, and cancel in-flight worker tasks (CU-R09)."""
        if len(self._cancelled_recurring) > 2048:
            self._cancelled_recurring.pop()
        self._cancelled_recurring.add(task_id)
        had_gen = self._recurring_generations.pop(task_id, None) is not None
        task = self._recurring.pop(task_id, None)
        if task:
            task.cancel()
        in_flight_ids = list(self._active_by_recurring.pop(task_id, ()))
        cancelled_active = False
        for aid in in_flight_ids:
            atask = self._active_tasks.pop(aid, None)
            if atask is not None and not atask.done():
                atask.cancel()
                cancelled_active = True
        return bool(task) or had_gen or cancelled_active

    # ── Worker Loop ──────────────────────────────────────────────────────

    async def _worker_loop(self, worker_name: str) -> None:
        """Background worker that processes the task queue."""
        while self._started:
            try:
                # Block until a task is available
                neg_priority, created_at, task = await asyncio.wait_for(
                    self._queue.get(), timeout=5.0
                )
            except asyncio.TimeoutError:
                continue
            except asyncio.CancelledError:
                return

            if task.state == TaskState.CANCELLED:
                self._close_coro(task.coro)
                task.coro = None
                continue

            if task.recurring_id is not None and (
                task.recurring_id in self._cancelled_recurring
                or self._recurring_generations.get(task.recurring_id) != task.generation
            ):
                self._close_coro(task.coro)
                task.coro = None
                task.state = TaskState.CANCELLED
                task.error = "recurring_fenced"
                task.completed_at = time.time()
                self._completed.append(task)
                if len(self._completed) > 50:
                    self._completed = self._completed[-50:]
                self._persist_state()
                continue

            if task.deadline_mono is not None and time.monotonic() > task.deadline_mono:
                self._close_coro(task.coro)
                task.coro = None
                task.state = TaskState.EXPIRED
                task.error = "deadline_exceeded"
                task.completed_at = time.time()
                self._completed.append(task)
                if len(self._completed) > 50:
                    self._completed = self._completed[-50:]
                self._persist_state()
                continue

            task.state = TaskState.RUNNING
            task.started_at = time.time()
            self._active[task.id] = task

            # Acquire resource slot with deadline awareness, then recheck fence & deadline (CU-R09).
            acquired = False
            run_task: asyncio.Task[Any] | None = None
            try:
                if task.deadline_mono is not None:
                    wait_rem = task.deadline_mono - time.monotonic()
                    if wait_rem <= 0.0:
                        self._close_coro(task.coro)
                        task.coro = None
                        task.state = TaskState.EXPIRED
                        task.error = "deadline_exceeded_before_slot"
                        continue
                    await asyncio.wait_for(self._resources.llm.acquire(), timeout=wait_rem)
                else:
                    await self._resources.llm.acquire()
                acquired = True

                # Recheck recurring fence & deadline AFTER semaphore wait!
                if task.recurring_id is not None and (
                    task.recurring_id in self._cancelled_recurring
                    or self._recurring_generations.get(task.recurring_id) != task.generation
                ):
                    self._close_coro(task.coro)
                    task.coro = None
                    task.state = TaskState.CANCELLED
                    task.error = "recurring_fenced_after_slot"
                    continue
                if task.deadline_mono is not None and time.monotonic() > task.deadline_mono:
                    self._close_coro(task.coro)
                    task.coro = None
                    task.state = TaskState.EXPIRED
                    task.error = "deadline_exceeded_during_slot_wait"
                    continue

                eff_timeout = task.timeout_s
                if task.deadline_mono is not None:
                    eff_timeout = min(
                        eff_timeout, max(0.001, task.deadline_mono - time.monotonic())
                    )

                run_task = asyncio.create_task(task.coro)
                task.coro = None
                self._active_tasks[task.id] = run_task
                if task.recurring_id is not None:
                    self._active_by_recurring.setdefault(task.recurring_id, set()).add(task.id)

                task.result = await asyncio.wait_for(run_task, timeout=eff_timeout)
                if isinstance(task.result, dict):
                    if "status" in task.result:
                        st = str(task.result.get("status") or "").strip().lower()
                        err_msg = str(task.result.get("error") or st or "unknown_status")
                        if st in ("ok", "success", "completed", "committed", "verified"):
                            if self._require_typed_receipt:
                                has_receipt_proof = (
                                    bool(task.result.get("receipt_id"))
                                    or bool(task.result.get("transaction_id"))
                                    or task.result.get("verified") is True
                                    or task.result.get("goal_verified") is True
                                )
                                if not has_receipt_proof:
                                    task.state = TaskState.UNKNOWN
                                    task.error = "unverified_status_without_receipt"
                                else:
                                    task.state = TaskState.COMPLETED
                            else:
                                task.state = TaskState.COMPLETED
                        elif st in ("failed", "error", "denied", "rejected"):
                            task.state = TaskState.FAILED
                            task.error = err_msg
                        elif st in ("cancelled", "canceled"):
                            task.state = TaskState.CANCELLED
                            task.error = str(task.result.get("error") or "cancelled")
                        elif st in ("expired", "budget_exceeded", "timeout"):
                            task.state = TaskState.EXPIRED
                            task.error = err_msg
                        elif st in ("pending_intervention", "awaiting_approval"):
                            task.state = TaskState.PENDING_INTERVENTION
                            task.error = err_msg
                        elif st == "unavailable":
                            task.state = TaskState.UNAVAILABLE
                            task.error = err_msg
                        elif st == "partial":
                            task.state = TaskState.PARTIAL
                            task.error = err_msg
                        elif st == "conflicted":
                            task.state = TaskState.CONFLICTED
                            task.error = err_msg
                        elif st == "unsupported":
                            task.state = TaskState.UNSUPPORTED
                            task.error = err_msg
                        elif st in ("cancelled_after_dispatch", "budget_exceeded_after_dispatch"):
                            task.state = TaskState.UNKNOWN
                            task.error = err_msg
                        else:
                            task.state = TaskState.UNKNOWN
                            task.error = err_msg
                    elif "error" in task.result and task.result.get("error"):
                        # CU-R09: Error-only dicts from CapabilityResolver are FAILED, never COMPLETED!
                        task.state = TaskState.FAILED
                        task.error = str(task.result["error"])
                    elif self._require_typed_receipt:
                        task.state = TaskState.UNKNOWN
                        task.error = "missing_typed_terminal_status"
                    else:
                        task.state = TaskState.COMPLETED
                elif self._require_typed_receipt:
                    task.state = TaskState.UNKNOWN
                    task.error = (
                        "none_result_without_receipt"
                        if task.result is None
                        else "untyped_non_dict_result"
                    )
                else:
                    task.state = TaskState.COMPLETED
            except asyncio.TimeoutError:
                if run_task is not None and not run_task.done():
                    run_task.cancel()
                if task.coro is not None:
                    self._close_coro(task.coro)
                    task.coro = None
                task.state = (
                    TaskState.EXPIRED
                    if (task.deadline_mono is not None and time.monotonic() >= task.deadline_mono)
                    else TaskState.FAILED
                )
                task.error = (
                    "deadline_exceeded"
                    if task.state == TaskState.EXPIRED
                    else f"Timed out after {task.timeout_s:.3f}s"
                )
                logger.warning("Task '%s' timed out/expired (%s)", task.name, task.state)
            except asyncio.CancelledError:
                if run_task is not None and not run_task.done():
                    run_task.cancel()
                if task.coro is not None:
                    self._close_coro(task.coro)
                    task.coro = None
                task.state = TaskState.CANCELLED
                if not self._started:
                    return
            except Exception as e:
                if task.coro is not None:
                    self._close_coro(task.coro)
                    task.coro = None
                task.state = TaskState.FAILED
                task.error = str(e)
                logger.exception("Task '%s' failed", task.name)
            finally:
                if acquired:
                    self._resources.llm.release()
                self._active_tasks.pop(task.id, None)
                if task.recurring_id is not None:
                    rec_set = self._active_by_recurring.get(task.recurring_id)
                    if rec_set is not None:
                        rec_set.discard(task.id)
                        if not rec_set:
                            self._active_by_recurring.pop(task.recurring_id, None)
                task.completed_at = time.time()
                self._active.pop(task.id, None)
                self._completed.append(task)
                if len(self._completed) > 50:
                    self._completed = self._completed[-50:]
                self._persist_state()

    # ── Introspection ────────────────────────────────────────────────────

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def stats(self) -> dict[str, Any]:
        """Scheduler statistics."""
        completed = [t for t in self._completed if t.state == TaskState.COMPLETED]
        failed = [t for t in self._completed if t.state == TaskState.FAILED]
        return {
            "active_tasks": len(self._active),
            "queued_tasks": self._queue.qsize(),
            "recurring_tasks": len(self._recurring),
            "interactive_served": self._interactive_count,
            "background_submitted": self._background_count,
            "completed": len(completed),
            "failed": len(failed),
            "avg_latency_ms": (
                sum(t.elapsed_ms for t in completed) / len(completed) if completed else 0.0
            ),
            "resources": self._resources.stats(),
        }

    def get_active_tasks(self) -> list[dict[str, Any]]:
        """Get details of currently running tasks."""
        return [
            {
                "id": t.id,
                "name": t.name,
                "priority": t.priority.name,
                "state": t.state,
                "elapsed_ms": t.elapsed_ms,
            }
            for t in self._active.values()
        ]
