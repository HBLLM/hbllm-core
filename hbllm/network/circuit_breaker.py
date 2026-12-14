"""
Circuit Breaker — prevents cascading failures by detecting unhealthy nodes.

States:
  CLOSED  → Normal operation, requests pass through
  OPEN    → Node is failing, requests are rejected immediately
  HALF_OPEN → Testing if node has recovered

Transitions:
  CLOSED → OPEN: After `failure_threshold` consecutive failures
  OPEN → HALF_OPEN: After `recovery_timeout` seconds
  HALF_OPEN → CLOSED: If test request succeeds
  HALF_OPEN → OPEN: If test request fails
"""

from __future__ import annotations

import json
import logging
import math
import os
import random
import tempfile
import time
from collections.abc import Callable, Coroutine
from enum import StrEnum
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CircuitState(StrEnum):
    """States of a circuit breaker."""

    CLOSED = "closed"  # Normal — requests flow through
    OPEN = "open"  # Failing — requests rejected
    HALF_OPEN = "half_open"  # Testing — one request allowed through
    PARTIAL_OPEN = "partial_open"  # Recovering — partial traffic allowed


class CircuitOpenError(Exception):
    """Raised when a request is rejected because the circuit is open."""

    def __init__(self, node_id: str, time_until_retry: float):
        self.node_id = node_id
        self.time_until_retry = time_until_retry
        super().__init__(f"Circuit open for node '{node_id}'. Retry in {time_until_retry:.1f}s")


class CircuitBreaker:
    """
    Circuit breaker for a single node.

    Tracks failures and automatically opens the circuit when a threshold is hit.
    After a recovery timeout, allows a test request through (half-open state).
    """

    def __init__(
        self,
        node_id: str,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
        max_recovery_timeout: float = 300.0,
        half_open_max_calls: int = 1,
        health_check: Callable[[], Coroutine[Any, Any, bool]] | None = None,
    ):
        if (
            isinstance(failure_threshold, bool)
            or not isinstance(failure_threshold, int)
            or failure_threshold < 1
        ):
            raise ValueError(f"failure_threshold must be int >= 1, got {failure_threshold!r}")
        if (
            isinstance(half_open_max_calls, bool)
            or not isinstance(half_open_max_calls, int)
            or half_open_max_calls < 1
        ):
            raise ValueError(f"half_open_max_calls must be int >= 1, got {half_open_max_calls!r}")
        if (
            isinstance(recovery_timeout, bool)
            or not isinstance(recovery_timeout, (int, float))
            or not math.isfinite(float(recovery_timeout))
            or float(recovery_timeout) < 0.0
        ):
            raise ValueError(f"recovery_timeout must be finite >= 0, got {recovery_timeout!r}")
        if (
            isinstance(max_recovery_timeout, bool)
            or not isinstance(max_recovery_timeout, (int, float))
            or not math.isfinite(float(max_recovery_timeout))
            or float(max_recovery_timeout) < 0.0
        ):
            raise ValueError(
                f"max_recovery_timeout must be finite >= 0, got {max_recovery_timeout!r}"
            )
        self.node_id = node_id
        self.failure_threshold = failure_threshold
        self.base_recovery_timeout = float(recovery_timeout)
        self.max_recovery_timeout = max(float(max_recovery_timeout), float(recovery_timeout))
        self.half_open_max_calls = half_open_max_calls
        self.health_check = health_check

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._success_count = 0
        self._last_failure_time = 0.0
        self._last_failure_epoch = 0.0
        self._half_open_calls = 0
        self._generation = 0
        self._half_open_generation = 0
        self._current_recovery_timeout = self.base_recovery_timeout

        # Metrics
        self.total_failures = 0
        self.total_successes = 0
        self.stale_completions_ignored = 0
        self.stale_failures_ignored = 0
        self.stale_successes_ignored = 0
        self.last_state_change = time.time()

    @property
    def generation(self) -> int:
        """Monotonic circuit epoch incremented on transitions, reset(), and load_dict()."""
        return self._generation

    @property
    def state(self) -> CircuitState:
        """Current circuit state, with automatic OPEN → HALF_OPEN transition."""
        if self._state == CircuitState.OPEN:
            elapsed = time.monotonic() - self._last_failure_time
            if elapsed >= self._current_recovery_timeout:
                self._change_state(CircuitState.HALF_OPEN)
                self._half_open_calls = 0
                self._half_open_generation += 1
                logger.info("Circuit for '%s': OPEN → HALF_OPEN (testing recovery)", self.node_id)
        return self._state

    def _change_state(self, new_state: CircuitState) -> None:
        if self._state != new_state:
            self._generation += 1
        self._state = new_state
        self.last_state_change = time.time()

    @property
    def time_until_retry(self) -> float:
        """Seconds until the circuit transitions to HALF_OPEN."""
        if self._state != CircuitState.OPEN:
            return 0.0
        elapsed = time.monotonic() - self._last_failure_time
        return max(0.0, self._current_recovery_timeout - elapsed)

    def can_execute(self) -> bool:
        """Check if a request can pass through the circuit."""
        state = self.state  # Triggers auto-transition
        if state == CircuitState.CLOSED:
            return True
        if state == CircuitState.HALF_OPEN:
            return self._half_open_calls < self.half_open_max_calls
        if state == CircuitState.PARTIAL_OPEN:
            # Allow 50% of traffic during recovery
            return random.random() < 0.5
        return False  # OPEN

    def record_success(self, *, expected_generation: int | None = None) -> None:
        """Record a successful request, ignoring stale completions from prior generations."""
        cur_state = self.state
        if expected_generation is not None and expected_generation != self._generation:
            self.stale_completions_ignored += 1
            self.stale_successes_ignored += 1
            return
        self.total_successes += 1
        if cur_state == CircuitState.HALF_OPEN:
            self._success_count += 1
            if self._success_count >= self.half_open_max_calls:
                self._change_state(CircuitState.PARTIAL_OPEN)
                self._half_open_calls = 0
                self._failure_count = 0
                self._success_count = 0
                logger.info("Circuit for '%s': HALF_OPEN → PARTIAL_OPEN (recovering)", self.node_id)
        elif cur_state == CircuitState.PARTIAL_OPEN:
            self._success_count += 1
            if self._success_count >= 5:  # fully recover after 5 successes
                self._change_state(CircuitState.CLOSED)
                self._half_open_calls = 0
                self._failure_count = 0
                self._success_count = 0
                self._current_recovery_timeout = self.base_recovery_timeout
                logger.info("Circuit for '%s': PARTIAL_OPEN → CLOSED (recovered)", self.node_id)
        elif cur_state == CircuitState.CLOSED:
            self._failure_count = 0

    def record_failure(self, *, expected_generation: int | None = None) -> None:
        """Record a failed request, ignoring stale completions from prior generations."""
        prev_state = self.state
        if expected_generation is not None and expected_generation != self._generation:
            self.stale_completions_ignored += 1
            self.stale_failures_ignored += 1
            return
        self.total_failures += 1
        self._failure_count += 1
        if prev_state == CircuitState.OPEN:
            # Already open — do not endlessly extend backoff for late in-flight failures
            return

        self._last_failure_time = time.monotonic()
        self._last_failure_epoch = time.time()

        if prev_state in (CircuitState.HALF_OPEN, CircuitState.PARTIAL_OPEN):
            self._half_open_calls = 0
            self._half_open_generation += 1
            self._change_state(CircuitState.OPEN)
            self._apply_backoff()
            logger.warning("Circuit for '%s': %s → OPEN (still failing)", self.node_id, prev_state)
        elif self._failure_count >= self.failure_threshold:
            self._half_open_calls = 0
            self._change_state(CircuitState.OPEN)
            self._apply_backoff()
            logger.warning(
                "Circuit for '%s': CLOSED → OPEN (after %d failures)",
                self.node_id,
                self._failure_count,
            )

    def _apply_backoff(self) -> None:
        """Apply exponential backoff with bounded jitter up to max_recovery_timeout."""
        new_timeout = min(self._current_recovery_timeout * 2.0, self.max_recovery_timeout)
        jitter = new_timeout * 0.2 * random.random()
        self._current_recovery_timeout = min(self.max_recovery_timeout, new_timeout + jitter)

    def _release_probe_slot(self, reserved_probe: bool, probe_gen: int) -> None:
        if (
            reserved_probe
            and self._state == CircuitState.HALF_OPEN
            and self._half_open_generation == probe_gen
        ):
            self._half_open_calls = max(0, self._half_open_calls - 1)

    async def call(
        self,
        func: Callable[..., Coroutine[Any, Any, Any]],
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        """Execute a function through the circuit breaker with all-state generation fencing."""
        if not self.can_execute():
            raise CircuitOpenError(self.node_id, self.time_until_retry)

        admit_gen = self._generation
        reserved_probe = False
        probe_gen = self._half_open_generation
        if self._state == CircuitState.HALF_OPEN:
            if self._half_open_calls >= self.half_open_max_calls:
                raise CircuitOpenError(self.node_id, self.time_until_retry)
            self._half_open_calls += 1
            reserved_probe = True

        health_rejected = False
        try:
            if reserved_probe and self.health_check is not None:
                is_healthy = await self.health_check()
                if not is_healthy:
                    if not reserved_probe or self._half_open_generation == probe_gen:
                        self.record_failure(expected_generation=admit_gen)
                    health_rejected = True
                    raise CircuitOpenError(self.node_id, self.time_until_retry)

            result = await func(*args, **kwargs)
            if not reserved_probe or self._half_open_generation == probe_gen:
                self.record_success(expected_generation=admit_gen)
            else:
                self._release_probe_slot(reserved_probe, probe_gen)
                self.stale_completions_ignored += 1
                self.stale_successes_ignored += 1
            return result
        except CircuitOpenError:
            if not health_rejected:
                # Downstream nested CircuitOpenError must release our HALF_OPEN slot cleanly
                self._release_probe_slot(reserved_probe, probe_gen)
            raise
        except BaseException as exc:
            if isinstance(exc, Exception):
                if not reserved_probe or self._half_open_generation == probe_gen:
                    self.record_failure(expected_generation=admit_gen)
                else:
                    self._release_probe_slot(reserved_probe, probe_gen)
                    self.stale_completions_ignored += 1
                    self.stale_failures_ignored += 1
            else:
                self._release_probe_slot(reserved_probe, probe_gen)
            raise

    def reset(self) -> None:
        """Manually reset the circuit to CLOSED state."""
        self._generation += 1
        self._change_state(CircuitState.CLOSED)
        self._failure_count = 0
        self._success_count = 0
        self._half_open_calls = 0
        self._half_open_generation += 1
        self._current_recovery_timeout = self.base_recovery_timeout
        logger.info("Circuit for '%s' manually reset to CLOSED", self.node_id)

    def to_dict(self) -> dict[str, Any]:
        """Serialize circuit breaker state without persisting stale process-local probe counts."""
        return {
            "node_id": self.node_id,
            "state": self._state.value,
            "failure_count": self._failure_count,
            "success_count": self._success_count,
            "last_failure_time": self._last_failure_time,
            "last_failure_epoch": self._last_failure_epoch,
            "remaining_recovery_s": self.time_until_retry,
            "half_open_calls": 0,
            "current_recovery_timeout": self._current_recovery_timeout,
            "total_failures": self.total_failures,
            "total_successes": self.total_successes,
            "last_state_change": self.last_state_change,
        }

    def load_dict(self, data: dict[str, Any]) -> None:
        """Atomically restore circuit breaker state, resetting ephemeral in-flight probes."""
        if not isinstance(data, dict) or "state" not in data:
            raise ValueError("Invalid circuit breaker snapshot payload")

        parsed_state = CircuitState(data["state"])

        def _non_neg_int(key: str, default: int = 0) -> int:
            raw = data.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, int):
                if isinstance(raw, float) and raw.is_integer():
                    raw = int(raw)
                else:
                    raise ValueError(f"Invalid integer snapshot field {key}: {raw!r}")
            if raw < 0:
                raise ValueError(f"Negative integer snapshot field {key}: {raw!r}")
            return int(raw)

        def _finite_non_neg_float(key: str, default: float = 0.0) -> float:
            raw = data.get(key, default)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                raise ValueError(f"Invalid numeric snapshot field {key}: {raw!r}")
            val = float(raw)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid numeric snapshot field {key}: {raw!r}")
            return val

        failure_count = _non_neg_int("failure_count", 0)
        success_count = _non_neg_int("success_count", 0)
        current_recovery_timeout = _finite_non_neg_float(
            "current_recovery_timeout", self.base_recovery_timeout
        )
        total_failures = _non_neg_int("total_failures", 0)
        total_successes = _non_neg_int("total_successes", 0)
        last_state_change = _finite_non_neg_float("last_state_change", time.time())
        last_failure_epoch = _finite_non_neg_float("last_failure_epoch", 0.0)
        if last_failure_epoch > 0.0:
            elapsed_wall = max(0.0, time.time() - last_failure_epoch)
            last_failure_time = time.monotonic() - elapsed_wall
        elif "remaining_recovery_s" in data:
            remaining = _finite_non_neg_float("remaining_recovery_s", 0.0)
            elapsed_equiv = max(0.0, current_recovery_timeout - remaining)
            last_failure_time = time.monotonic() - elapsed_equiv
        else:
            last_failure_time = _finite_non_neg_float("last_failure_time", 0.0)

        # Validate half_open_calls if present (even though in-flight probes do not survive restart)
        if "half_open_calls" in data:
            _non_neg_int("half_open_calls", 0)

        # Commit validated fields atomically
        self._state = parsed_state
        self._failure_count = failure_count
        self._success_count = success_count
        self._current_recovery_timeout = min(
            self.max_recovery_timeout, max(0.0, current_recovery_timeout)
        )
        self._last_failure_epoch = last_failure_epoch
        self._last_failure_time = last_failure_time
        self._half_open_calls = 0
        self._generation += 1
        self._half_open_generation += 1
        self.total_failures = total_failures
        self.total_successes = total_successes
        self.last_state_change = last_state_change

    def __repr__(self) -> str:
        return (
            f"<CircuitBreaker node={self.node_id} state={self.state.value} "
            f"failures={self._failure_count}/{self.failure_threshold}>"
        )


class CircuitBreakerRegistry:
    """
    Manages circuit breakers for all nodes.
    """

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 30.0,
    ):
        self._breakers: dict[str, CircuitBreaker] = {}
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout

    def get(self, node_id: str) -> CircuitBreaker:
        """Get or create a circuit breaker for a node."""
        if node_id not in self._breakers:
            self._breakers[node_id] = CircuitBreaker(
                node_id=node_id,
                failure_threshold=self._failure_threshold,
                recovery_timeout=self._recovery_timeout,
            )
        return self._breakers[node_id]

    def get_open_circuits(self) -> list[str]:
        """Get node IDs with open circuits."""
        return [
            node_id
            for node_id, breaker in self._breakers.items()
            if breaker.state == CircuitState.OPEN
        ]

    def reset_all(self) -> None:
        """Reset all circuit breakers."""
        for breaker in self._breakers.values():
            breaker.reset()

    def save_state(self, path: str | Path) -> None:
        """Atomically persist all circuit breaker states to a JSON file."""
        state = {node_id: breaker.to_dict() for node_id, breaker in self._breakers.items()}
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=".cb_state_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
            Path(tmp_name).replace(path)
        finally:
            if Path(tmp_name).exists():
                Path(tmp_name).unlink(missing_ok=True)
        logger.info("Saved %d circuit breaker states to %s", len(state), path)

    def load_state(self, path: str | Path) -> None:
        """Restore circuit breaker states from a JSON file cleanly."""
        path = Path(path)
        if not path.exists():
            logger.debug("No circuit breaker state file at %s, starting fresh", path)
            return

        try:
            with open(path) as f:
                state = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            logger.warning("Failed to load circuit breaker state from %s: %s", path, e)
            return
        if not isinstance(state, dict):
            logger.warning("Ignoring malformed non-dict circuit breaker state in %s", path)
            return

        restored = 0
        for node_id, data in state.items():
            if not isinstance(data, dict) or "state" not in data:
                continue
            try:
                candidate = CircuitBreaker(
                    node_id=node_id,
                    failure_threshold=self._failure_threshold,
                    recovery_timeout=self._recovery_timeout,
                )
                candidate.load_dict(data)
                self._breakers[node_id] = candidate
                restored += 1
            except (KeyError, TypeError, ValueError) as exc:
                logger.warning("Skipping invalid circuit snapshot for '%s': %s", node_id, exc)
        logger.info("Restored %d circuit breaker states from %s", restored, path)
