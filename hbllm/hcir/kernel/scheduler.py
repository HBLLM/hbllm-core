"""
Cognitive Scheduler — attention-driven instruction dispatch.

Attention is the direct input to the scheduler.
No hidden heuristics — priority comes from HCIR runtime state.

    Attention → Priority Queue → Scheduler → Execution

The scheduler manages lightweight Process/Thread abstractions
to track concurrent cognitive execution streams.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from heapq import heapify, heappop, heappush

from hbllm.hcir.kernel.scheduler_policy import CognitiveScoreCalculator

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Process & Thread Abstractions
# ═══════════════════════════════════════════════════════════════════════════


class ProcessState(StrEnum):
    """Lifecycle states of a cognitive process."""

    READY = "ready"
    RUNNING = "running"
    BLOCKED = "blocked"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class CognitiveThread:
    """A lightweight execution thread within a cognitive process.

    Holds an instruction stream reference and execution cursor.
    """

    thread_id: str = field(default_factory=lambda: f"thr_{uuid.uuid4().hex[:8]}")
    instruction_stream_ref: str = ""  # Reference to bytecode stream
    program_counter: int = 0
    state: ProcessState = ProcessState.READY
    created_at: float = field(default_factory=time.time)


@dataclass
class CognitiveProcess:
    """A cognitive process groups related threads.

    Maps to a conversation, a goal resolution, or a simulation run.
    """

    process_id: str = field(default_factory=lambda: f"proc_{uuid.uuid4().hex[:8]}")
    conversation_id: str = ""
    tenant_id: str = "default"
    threads: list[CognitiveThread] = field(default_factory=list)
    state: ProcessState = ProcessState.READY
    priority: float = 0.5  # From attention.salience
    created_at: float = field(default_factory=time.time)

    def add_thread(self, thread: CognitiveThread) -> None:
        self.threads.append(thread)

    @property
    def active_threads(self) -> list[CognitiveThread]:
        return [
            t
            for t in self.threads
            if t.state in (ProcessState.READY, ProcessState.RUNNING, ProcessState.CANCEL_REQUESTED)
        ]


# ═══════════════════════════════════════════════════════════════════════════
# Scheduler Entry (Priority Queue Item)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(order=True)
class SchedulerEntry:
    """A prioritized entry in the scheduler's dispatch queue.

    Lower ``sort_key`` = higher priority (dispatched first).
    """

    sort_key: float  # -(salience * activation) for max-heap behavior
    process_id: str = field(compare=False)
    thread_id: str = field(compare=False)
    enqueued_at: float = field(compare=False, default_factory=time.time)
    generation: int = field(compare=False, default=0)


ScheduledTask = SchedulerEntry


# ═══════════════════════════════════════════════════════════════════════════
# Cognitive Scheduler
# ═══════════════════════════════════════════════════════════════════════════


class CognitiveBudget:
    """Thread-safe nonnegative token budget supporting reservation and settlement.

    Tracks consumed and reserved token capacity. Refuses negative, boolean, or
    non-integer charges and blocks admission when exhausted.
    """

    def __init__(self, total_tokens: int = 100_000) -> None:
        if isinstance(total_tokens, bool) or not isinstance(total_tokens, int):
            raise TypeError(
                f"total_tokens must be a non-negative int, got {type(total_tokens).__name__}"
            )
        if total_tokens < 0:
            raise ValueError(f"total_tokens must be non-negative, got {total_tokens}")
        self.total_tokens = total_tokens
        self.consumed_tokens: int = 0
        self.reserved_tokens: int = 0
        self.overrun_debt: int = 0
        self._lock = threading.RLock()

    @staticmethod
    def _validate_cost(cost: int) -> int:
        if isinstance(cost, bool) or not isinstance(cost, int):
            raise TypeError(f"cost must be a non-negative int, got {type(cost).__name__}")
        if cost < 0:
            raise ValueError(f"cost must be non-negative, got {cost}")
        return cost

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self.total_tokens - self.consumed_tokens - self.reserved_tokens)

    @property
    def utilization(self) -> float:
        with self._lock:
            if self.total_tokens == 0:
                return 1.0
            return (self.consumed_tokens + self.reserved_tokens) / self.total_tokens

    def can_afford(self, cost: int) -> bool:
        validated = self._validate_cost(cost)
        with self._lock:
            if self.overrun_debt > 0:
                return False
            return (self.consumed_tokens + self.reserved_tokens + validated) <= self.total_tokens

    def reserve(self, cost: int) -> bool:
        """Atomically reserve tokens for queued/running work."""
        validated = self._validate_cost(cost)
        with self._lock:
            if self.overrun_debt > 0:
                return False
            if (self.consumed_tokens + self.reserved_tokens + validated) > self.total_tokens:
                return False
            self.reserved_tokens += validated
            return True

    def release(self, cost: int) -> None:
        """Release previously reserved tokens (e.g., cancelled or unregistered work)."""
        validated = self._validate_cost(cost)
        with self._lock:
            self.reserved_tokens = max(0, self.reserved_tokens - validated)
            projected_total = self.consumed_tokens + self.reserved_tokens
            self.overrun_debt = max(0, projected_total - self.total_tokens)

    def settle(self, reserved_cost: int, actual_cost: int | None = None) -> bool:
        """Convert reserved tokens to consumed tokens while conserving outstanding reservations.

        Preserves true consumption and all other active reservations. When ``actual_cost``
        pushes ``consumed_tokens + remaining_reserved > total_tokens``, records explicit
        ``overrun_debt`` (halting further admission) and returns ``False``.
        """
        res_v = self._validate_cost(reserved_cost)
        act_v = res_v if actual_cost is None else self._validate_cost(actual_cost)
        with self._lock:
            new_reserved = max(0, self.reserved_tokens - res_v)
            new_consumed = self.consumed_tokens + act_v
            projected_total = new_consumed + new_reserved
            self.reserved_tokens = new_reserved
            self.consumed_tokens = new_consumed
            if projected_total > self.total_tokens:
                self.overrun_debt = max(self.overrun_debt, projected_total - self.total_tokens)
                return False
            self.overrun_debt = 0
            return True

    def consume(self, cost: int) -> bool:
        """Consume tokens immediately. Returns False if budget exceeded or overdrawn."""
        validated = self._validate_cost(cost)
        with self._lock:
            if self.overrun_debt > 0:
                return False
            if (self.consumed_tokens + self.reserved_tokens + validated) > self.total_tokens:
                return False
            self.consumed_tokens += validated
            return True

    def reset(self, *, force: bool = False) -> None:
        with self._lock:
            if self.reserved_tokens > 0 and not force:
                raise RuntimeError(
                    f"Cannot reset CognitiveBudget while {self.reserved_tokens} tokens remain reserved"
                )
            self.consumed_tokens = 0
            self.reserved_tokens = 0
            self.overrun_debt = 0


class KernelInstructionScheduler:
    """Attention-driven instruction scheduler with budget and task-lifecycle enforcement.

    Tracks explicit queued and running `(process_id, thread_id)` state, derives
    concurrency strictly from live running tasks, and integrates atomic budget
    reservations, settlement, and cancellation refunds.
    """

    def __init__(
        self,
        max_concurrent: int = 10,
        budget: CognitiveBudget | None = None,
    ) -> None:
        if (
            isinstance(max_concurrent, bool)
            or not isinstance(max_concurrent, int)
            or max_concurrent < 1
        ):
            raise ValueError(f"max_concurrent must be a positive int, got {max_concurrent!r}")
        self._lock = threading.RLock()
        self._processes: dict[str, CognitiveProcess] = {}
        self._queue: list[SchedulerEntry] = []  # Min-heap
        self._queued_costs: dict[tuple[str, str], int] = {}
        self._running_costs: dict[tuple[str, str], int] = {}
        self._running_generations: dict[tuple[str, str], int] = {}
        self._cancel_requested: set[tuple[str, str]] = set()
        self._unregistered_pending: set[str] = set()
        self._generation_counter: int = 0
        self._max_concurrent = max_concurrent
        self._budget = budget

    def register_process(self, process: CognitiveProcess) -> None:
        """Register a cognitive process, refusing replacement of live processes."""
        with self._lock:
            existing = self._processes.get(process.process_id)
            if existing is not None:
                has_live_work = any(k[0] == process.process_id for k in self._queued_costs) or any(
                    k[0] == process.process_id for k in self._running_costs
                )
                if has_live_work or existing.state not in (
                    ProcessState.COMPLETED,
                    ProcessState.FAILED,
                    ProcessState.CANCELLED,
                ):
                    raise ValueError(
                        f"Process '{process.process_id}' already registered and still active "
                        f"(state={existing.state})"
                    )
            self._unregistered_pending.discard(process.process_id)
            self._processes[process.process_id] = process

    def unregister_process(self, process_id: str) -> CognitiveProcess | None:
        """Remove queued work immediately and request cancellation for still-running threads.

        Running slots and budget reservations remain held until ``acknowledge_cancel``
        confirms worker quiescence.
        """
        with self._lock:
            proc = self._processes.get(process_id)
            for key in [k for k in self._queued_costs if k[0] == process_id]:
                cost = self._queued_costs.pop(key, 0)
                if self._budget is not None and cost > 0:
                    self._budget.release(cost)
                _, th = self._find_thread(key[0], key[1])
                if th is not None and th.state == ProcessState.READY:
                    th.state = ProcessState.CANCELLED
            self._queue = [e for e in self._queue if e.process_id != process_id]
            heapify(self._queue)
            running_keys = [k for k in self._running_costs if k[0] == process_id]
            if running_keys:
                self._unregistered_pending.add(process_id)
                for key in running_keys:
                    self._cancel_requested.add(key)
                    _, th = self._find_thread(key[0], key[1])
                    if th is not None and th.state == ProcessState.RUNNING:
                        th.state = ProcessState.CANCEL_REQUESTED
                if proc is not None:
                    proc.state = ProcessState.CANCEL_REQUESTED
                return proc
            return self._processes.pop(process_id, None)

    def get_process(self, process_id: str) -> CognitiveProcess | None:
        with self._lock:
            return self._processes.get(process_id)

    def _find_thread(
        self, process_id: str, thread_id: str
    ) -> tuple[CognitiveProcess | None, CognitiveThread | None]:
        proc = self._processes.get(process_id)
        if proc is None:
            return None, None
        for thread in proc.threads:
            if thread.thread_id == thread_id:
                return proc, thread
        return proc, None

    def enqueue(
        self,
        process_id: str,
        thread_id: str,
        salience: float = 0.5,
        activation: float = 0.5,
        expected_value: float = 1.0,
        resource_cost: float = 1.0,
        interruption_cost: float = 1.0,
        *,
        estimated_cost: int = 0,
    ) -> bool:
        """Enqueue a registered READY thread after enforcing budget and uniqueness checks."""
        if (
            not math.isfinite(salience)
            or not math.isfinite(activation)
            or not math.isfinite(expected_value)
            or not math.isfinite(resource_cost)
            or not math.isfinite(interruption_cost)
            or resource_cost <= 0.0
            or interruption_cost <= 0.0
        ):
            raise ValueError("Scheduler scoring parameters must be finite and positive")

        if self._budget is not None:
            cost_int = CognitiveBudget._validate_cost(estimated_cost)
        else:
            cost_int = CognitiveBudget._validate_cost(estimated_cost)

        with self._lock:
            task_key = (process_id, thread_id)
            if task_key in self._queued_costs or task_key in self._running_costs:
                return False

            proc, thread = self._find_thread(process_id, thread_id)
            if proc is None or thread is None:
                return False
            if proc.state in (
                ProcessState.COMPLETED,
                ProcessState.FAILED,
                ProcessState.CANCEL_REQUESTED,
                ProcessState.CANCELLED,
            ):
                return False
            if thread.state != ProcessState.READY:
                return False

            if self._budget is not None:
                if self._budget.overrun_debt > 0 or self._budget.remaining <= 0:
                    logger.warning(
                        "Budget exhausted/overdrawn: refusing enqueue for %s:%s",
                        process_id,
                        thread_id,
                    )
                    return False
                if cost_int > 0 and not self._budget.reserve(cost_int):
                    logger.warning(
                        "Budget exceeded: cannot enqueue thread %s (cost=%d, remaining=%d)",
                        thread_id,
                        cost_int,
                        self._budget.remaining,
                    )
                    return False

            score = CognitiveScoreCalculator.score_task(
                expected_value=expected_value,
                urgency=salience,
                confidence=activation,
                resource_cost=resource_cost,
                interruption_cost=interruption_cost,
            )
            entry = SchedulerEntry(
                sort_key=-score,
                process_id=process_id,
                thread_id=thread_id,
            )
            self._queued_costs[task_key] = cost_int
            heappush(self._queue, entry)
            return True

    def dispatch(self) -> SchedulerEntry | None:
        """Dispatch the highest-priority valid READY entry if concurrency and budget allow.

        Refuses to dispatch already-queued work while ``budget.overrun_debt > 0``;
        queued items stay parked until debt is resolved or cancelled/unregistered.
        """
        with self._lock:
            if len(self._running_costs) >= self._max_concurrent:
                return None
            if self._budget is not None and self._budget.overrun_debt > 0:
                return None

            while self._queue:
                entry = heappop(self._queue)
                task_key = (entry.process_id, entry.thread_id)
                if task_key not in self._queued_costs:
                    continue
                reserved_cost = self._queued_costs.pop(task_key)
                proc, thread = self._find_thread(entry.process_id, entry.thread_id)
                if (
                    proc is None
                    or thread is None
                    or proc.state
                    in (
                        ProcessState.COMPLETED,
                        ProcessState.FAILED,
                        ProcessState.CANCEL_REQUESTED,
                        ProcessState.CANCELLED,
                    )
                    or thread.state != ProcessState.READY
                    or task_key in self._running_costs
                ):
                    if self._budget is not None and reserved_cost > 0:
                        self._budget.release(reserved_cost)
                    continue

                self._generation_counter += 1
                gen = self._generation_counter
                self._running_costs[task_key] = reserved_cost
                self._running_generations[task_key] = gen
                proc.state = ProcessState.RUNNING
                thread.state = ProcessState.RUNNING
                return SchedulerEntry(
                    sort_key=entry.sort_key,
                    process_id=entry.process_id,
                    thread_id=entry.thread_id,
                    enqueued_at=entry.enqueued_at,
                    generation=gen,
                )
            return None

    def _cleanup_unregistered_if_quiescent(self, process_id: str) -> None:
        if process_id in self._unregistered_pending and not any(
            k[0] == process_id for k in self._running_costs
        ):
            self._unregistered_pending.discard(process_id)
            self._processes.pop(process_id, None)

    def cancel(self, process_id: str, thread_id: str) -> bool:
        """Cancel queued work immediately or request cancellation of running work.

        Running tasks move to ``CANCEL_REQUESTED`` and retain their concurrency slot
        and budget reservation until ``acknowledge_cancel`` confirms worker exit.
        """
        with self._lock:
            task_key = (process_id, thread_id)
            if task_key in self._queued_costs:
                cost = self._queued_costs.pop(task_key)
                if self._budget is not None and cost > 0:
                    self._budget.release(cost)
                self._queue = [
                    e
                    for e in self._queue
                    if not (e.process_id == process_id and e.thread_id == thread_id)
                ]
                heapify(self._queue)
                proc, thread = self._find_thread(process_id, thread_id)
                if thread is not None and thread.state == ProcessState.READY:
                    thread.state = ProcessState.CANCELLED
                if (
                    proc is not None
                    and not proc.active_threads
                    and proc.state == ProcessState.RUNNING
                ):
                    proc.state = ProcessState.CANCELLED
                return True
            if task_key in self._running_costs:
                self._cancel_requested.add(task_key)
                proc, thread = self._find_thread(process_id, thread_id)
                if thread is not None and thread.state == ProcessState.RUNNING:
                    thread.state = ProcessState.CANCEL_REQUESTED
                if (
                    proc is not None
                    and proc.state == ProcessState.RUNNING
                    and not any(
                        t.state in (ProcessState.READY, ProcessState.RUNNING) for t in proc.threads
                    )
                ):
                    proc.state = ProcessState.CANCEL_REQUESTED
                return True
            return False

    def acknowledge_cancel(
        self,
        process_id: str,
        thread_id: str,
        *,
        actual_cost: int = 0,
        generation: int | None = None,
    ) -> bool:
        """Confirm a cancelled running worker has reached quiescence and settle/free its slot.

        Requires an active cancellation request on ``(process_id, thread_id)``
        and an exact matching dispatch ``generation`` token.
        """
        act_v = CognitiveBudget._validate_cost(actual_cost)
        with self._lock:
            task_key = (process_id, thread_id)
            if task_key not in self._running_costs or task_key not in self._cancel_requested:
                return False
            cur_gen = self._running_generations.get(task_key)
            if generation is None or cur_gen != generation:
                return False
            reserved_cost = self._running_costs.pop(task_key)
            self._running_generations.pop(task_key, None)
            self._cancel_requested.discard(task_key)
            if self._budget is not None and (reserved_cost > 0 or act_v > 0):
                self._budget.settle(reserved_cost, actual_cost=act_v)
            proc, thread = self._find_thread(process_id, thread_id)
            if thread is not None:
                thread.state = ProcessState.CANCELLED
            if proc is not None:
                if not proc.active_threads:
                    proc.state = ProcessState.CANCELLED
                elif (
                    process_id not in self._unregistered_pending
                    and any(t.state == ProcessState.READY for t in proc.threads)
                    and not any(t.state == ProcessState.RUNNING for t in proc.threads)
                ):
                    proc.state = ProcessState.READY
            self._cleanup_unregistered_if_quiescent(process_id)
            return True

    def complete(
        self,
        process_id: str,
        thread_id: str,
        *,
        actual_cost: int | None = None,
        generation: int | None = None,
    ) -> bool:
        """Idempotently mark a running thread completed and settle its budget reservation.

        Requires an exact matching dispatch ``generation`` token.
        """
        if actual_cost is not None:
            CognitiveBudget._validate_cost(actual_cost)
        with self._lock:
            task_key = (process_id, thread_id)
            if task_key not in self._running_costs:
                return False
            cur_gen = self._running_generations.get(task_key)
            if generation is None or cur_gen != generation:
                return False
            reserved_cost = self._running_costs.pop(task_key)
            self._running_generations.pop(task_key, None)
            self._cancel_requested.discard(task_key)
            if self._budget is not None and (reserved_cost > 0 or actual_cost is not None):
                self._budget.settle(reserved_cost, actual_cost=actual_cost)
            proc, thread = self._find_thread(process_id, thread_id)
            if thread is not None:
                thread.state = ProcessState.COMPLETED
            if proc is not None and not proc.active_threads:
                proc.state = ProcessState.COMPLETED
            self._cleanup_unregistered_if_quiescent(process_id)
            return True

    def fail(
        self,
        process_id: str,
        thread_id: str,
        *,
        actual_cost: int | None = None,
        generation: int | None = None,
    ) -> bool:
        """Idempotently mark a running thread failed and settle/refund its budget reservation.

        Requires an exact matching dispatch ``generation`` token.
        """
        if actual_cost is not None:
            CognitiveBudget._validate_cost(actual_cost)
        with self._lock:
            task_key = (process_id, thread_id)
            if task_key not in self._running_costs:
                return False
            cur_gen = self._running_generations.get(task_key)
            if generation is None or cur_gen != generation:
                return False
            reserved_cost = self._running_costs.pop(task_key)
            self._running_generations.pop(task_key, None)
            self._cancel_requested.discard(task_key)
            if self._budget is not None:
                if actual_cost is not None:
                    self._budget.settle(reserved_cost, actual_cost=actual_cost)
                elif reserved_cost > 0:
                    self._budget.release(reserved_cost)
            proc, thread = self._find_thread(process_id, thread_id)
            if thread is not None:
                thread.state = ProcessState.FAILED
            self._cleanup_unregistered_if_quiescent(process_id)
            return True

    @property
    def queue_size(self) -> int:
        with self._lock:
            return len(self._queued_costs)

    @property
    def running_count(self) -> int:
        with self._lock:
            return len(self._running_costs)

    @property
    def process_count(self) -> int:
        with self._lock:
            return len(self._processes)

    @property
    def budget(self) -> CognitiveBudget | None:
        return self._budget

    def enqueue_with_cost(
        self,
        process_id: str,
        thread_id: str,
        salience: float = 0.5,
        activation: float = 0.5,
        estimated_cost: int = 0,
        expected_value: float = 1.0,
        resource_cost: float = 1.0,
        interruption_cost: float = 1.0,
    ) -> bool:
        """Enqueue a thread with validated budget checking and atomic reservation."""
        validated_cost = CognitiveBudget._validate_cost(estimated_cost)
        effective_resource_cost = resource_cost * (
            1.0 + (validated_cost / 1000.0) if validated_cost > 0 else 1.0
        )
        return self.enqueue(
            process_id,
            thread_id,
            salience=salience,
            activation=activation,
            expected_value=expected_value,
            resource_cost=effective_resource_cost,
            interruption_cost=interruption_cost,
            estimated_cost=validated_cost,
        )
