"""Tests for CircuitBreaker — state transitions and failure detection."""

import asyncio
import time

import pytest

from hbllm.network.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerRegistry,
    CircuitOpenError,
    CircuitState,
)

# ── Single CircuitBreaker ────────────────────────────────────────────────────


def test_initial_state():
    cb = CircuitBreaker("node_1")
    assert cb.state == CircuitState.CLOSED
    assert cb.can_execute()


def test_closed_after_success():
    cb = CircuitBreaker("node_1")
    cb.record_success()
    assert cb.state == CircuitState.CLOSED


def test_open_after_failures():
    cb = CircuitBreaker("node_1", failure_threshold=3)
    cb.record_failure()
    cb.record_failure()
    assert cb.state == CircuitState.CLOSED  # Not yet
    cb.record_failure()
    assert cb.state == CircuitState.OPEN
    assert not cb.can_execute()


def test_circuit_open_error():
    cb = CircuitBreaker("node_1", failure_threshold=1, recovery_timeout=60.0)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    with pytest.raises(CircuitOpenError) as exc_info:
        import asyncio

        asyncio.run(cb.call(lambda: None))

    assert "node_1" in str(exc_info.value)
    assert exc_info.value.time_until_retry > 0


def test_half_open_transition():
    cb = CircuitBreaker("node_1", failure_threshold=1, recovery_timeout=0.01)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    # Backoff doubles timeout to ~0.02+jitter, so sleep longer
    time.sleep(0.05)
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.can_execute()


def test_half_open_to_partial_open():
    cb = CircuitBreaker("node_1", failure_threshold=1, recovery_timeout=0.01)
    cb.record_failure()
    # Backoff doubles timeout to ~0.02+jitter, so sleep longer
    time.sleep(0.05)
    assert cb.state == CircuitState.HALF_OPEN

    cb.record_success()
    assert cb.state == CircuitState.PARTIAL_OPEN


def test_partial_open_to_closed():
    cb = CircuitBreaker("node_1", failure_threshold=1, recovery_timeout=0.01)
    cb.record_failure()
    # Backoff doubles timeout to ~0.02+jitter, so sleep longer
    time.sleep(0.05)
    assert cb.state == CircuitState.HALF_OPEN
    cb.record_success()  # transitions to PARTIAL_OPEN
    assert cb.state == CircuitState.PARTIAL_OPEN

    for _ in range(5):
        cb.record_success()

    assert cb.state == CircuitState.CLOSED


def test_half_open_to_open():
    cb = CircuitBreaker("node_1", failure_threshold=1, recovery_timeout=0.01)
    cb.record_failure()
    # Backoff doubles timeout to ~0.02+jitter, so sleep longer
    time.sleep(0.05)
    assert cb.state == CircuitState.HALF_OPEN

    cb.record_failure()
    assert cb.state == CircuitState.OPEN


def test_success_resets_failure_count():
    cb = CircuitBreaker("node_1", failure_threshold=3)
    cb.record_failure()
    cb.record_failure()
    cb.record_success()
    cb.record_failure()
    # Should still be closed — success reset the counter
    assert cb.state == CircuitState.CLOSED


def test_manual_reset():
    cb = CircuitBreaker("node_1", failure_threshold=1)
    cb.record_failure()
    assert cb.state == CircuitState.OPEN

    cb.reset()
    assert cb.state == CircuitState.CLOSED
    assert cb.can_execute()


@pytest.mark.asyncio
async def test_call_success():
    cb = CircuitBreaker("node_1")

    async def ok():
        return 42

    result = await cb.call(ok)
    assert result == 42
    assert cb.state == CircuitState.CLOSED


@pytest.mark.asyncio
async def test_call_failure():
    cb = CircuitBreaker("node_1", failure_threshold=2)

    async def fail():
        raise ValueError("boom")

    with pytest.raises(ValueError):
        await cb.call(fail)

    with pytest.raises(ValueError):
        await cb.call(fail)

    assert cb.state == CircuitState.OPEN


def test_time_until_retry():
    cb = CircuitBreaker("node_1", failure_threshold=1, recovery_timeout=5.0)
    cb.record_failure()
    # Backoff doubles to ~10.0 + up to 20% jitter, so max is ~12.0
    assert 4.0 < cb.time_until_retry <= 12.5


def test_repr():
    cb = CircuitBreaker("node_1")
    r = repr(cb)
    assert "node_1" in r
    assert "closed" in r


# ── Registry ────────────────────────────────────────────────────────────────


def test_registry_get_or_create():
    reg = CircuitBreakerRegistry()
    cb = reg.get("node_a")
    assert cb.node_id == "node_a"
    assert reg.get("node_a") is cb  # Same instance


def test_registry_open_circuits():
    reg = CircuitBreakerRegistry(failure_threshold=1)
    reg.get("ok_node")
    reg.get("bad_node").record_failure()

    open_list = reg.get_open_circuits()
    assert "bad_node" in open_list
    assert "ok_node" not in open_list


def test_registry_reset_all():
    reg = CircuitBreakerRegistry(failure_threshold=1)
    reg.get("n1").record_failure()
    reg.get("n2").record_failure()
    assert len(reg.get_open_circuits()) == 2

    reg.reset_all()
    assert len(reg.get_open_circuits()) == 0


# ── State Persistence ──────────────────────────────────────────────────────


def test_circuit_breaker_to_dict():
    """to_dict captures all mutable state fields."""
    cb = CircuitBreaker("node_x", failure_threshold=2)
    cb.record_failure()
    cb.record_failure()

    d = cb.to_dict()
    assert d["node_id"] == "node_x"
    assert d["state"] == "open"
    assert d["failure_count"] == 2
    assert d["total_failures"] == 2


def test_circuit_breaker_load_dict():
    """load_dict restores state from a snapshot."""
    cb = CircuitBreaker("node_y")
    snapshot = {
        "state": "open",
        "failure_count": 5,
        "success_count": 0,
        "last_failure_time": 12345.0,
        "half_open_calls": 0,
        "current_recovery_timeout": 60.0,
        "total_failures": 10,
        "total_successes": 20,
        "last_state_change": 99999.0,
    }
    cb.load_dict(snapshot)

    assert cb._state == CircuitState.OPEN
    assert cb._failure_count == 5
    assert cb.total_failures == 10
    assert cb.total_successes == 20
    assert cb._current_recovery_timeout == 60.0


def test_circuit_breaker_roundtrip():
    """to_dict → load_dict preserves all state."""
    original = CircuitBreaker("node_z", failure_threshold=3)
    original.record_failure()
    original.record_failure()
    original.record_failure()
    assert original.state == CircuitState.OPEN

    snapshot = original.to_dict()

    restored = CircuitBreaker("node_z", failure_threshold=3)
    restored.load_dict(snapshot)

    assert restored._state == original._state
    assert restored._failure_count == original._failure_count
    assert restored.total_failures == original.total_failures
    assert restored._current_recovery_timeout == original._current_recovery_timeout


def test_registry_save_and_load_state(tmp_path):
    """Registry round-trips state through a JSON file."""
    state_file = tmp_path / "cb_state.json"

    reg1 = CircuitBreakerRegistry(failure_threshold=1)
    reg1.get("node_a").record_failure()
    reg1.get("node_b")  # healthy
    reg1.save_state(state_file)

    assert state_file.exists()

    reg2 = CircuitBreakerRegistry(failure_threshold=1)
    reg2.load_state(state_file)

    assert reg2.get("node_a")._state == CircuitState.OPEN
    assert reg2.get("node_a").total_failures == 1
    assert reg2.get("node_b")._state == CircuitState.CLOSED


def test_registry_load_missing_file(tmp_path):
    """Loading from a non-existent file is a no-op."""
    reg = CircuitBreakerRegistry()
    reg.load_state(tmp_path / "nonexistent.json")
    assert len(reg._breakers) == 0


def test_registry_load_corrupt_file(tmp_path):
    """Loading from a corrupt file logs a warning and continues."""
    corrupt = tmp_path / "bad.json"
    corrupt.write_text("{invalid json!!!}")

    reg = CircuitBreakerRegistry()
    reg.load_state(corrupt)
    assert len(reg._breakers) == 0


@pytest.mark.asyncio
async def test_hb124_half_open_restart_nested_open_and_generation_fencing(tmp_path):
    """HB-124: restart resets ephemeral half_open_calls, nested CircuitOpenError & stale probes are fenced."""
    # 1. Persist HALF_OPEN with every slot occupied -> fresh restore clears in-flight calls and recovers
    cb_orig = CircuitBreaker(
        "svc", failure_threshold=1, recovery_timeout=0.005, half_open_max_calls=1
    )
    cb_orig.record_failure()
    await asyncio.sleep(0.025)
    assert cb_orig.state == CircuitState.HALF_OPEN
    cb_orig._half_open_calls = 1
    snap = cb_orig.to_dict()
    assert snap["half_open_calls"] == 0
    # Also test restoring an external snapshot claiming half_open_calls == 1
    snap["half_open_calls"] = 1

    cb_restored = CircuitBreaker(
        "svc", failure_threshold=1, recovery_timeout=0.005, half_open_max_calls=1
    )
    cb_restored.load_dict(snap)
    assert cb_restored._half_open_calls == 0
    assert cb_restored.can_execute() is True

    async def _ok() -> str:
        return "recovered"

    assert await cb_restored.call(_ok) == "recovered"
    assert cb_restored.state == CircuitState.PARTIAL_OPEN

    # 2. Nested CircuitOpenError raised by wrapped func() must NOT strand HALF_OPEN slot
    cb_nested = CircuitBreaker(
        "outer", failure_threshold=1, recovery_timeout=0.005, half_open_max_calls=1
    )
    cb_nested.record_failure()
    await asyncio.sleep(0.025)
    assert cb_nested.state == CircuitState.HALF_OPEN

    async def _downstream_open() -> str:
        raise CircuitOpenError("downstream", 5.0)

    with pytest.raises(CircuitOpenError, match="downstream"):
        await cb_nested.call(_downstream_open)
    assert cb_nested._half_open_calls == 0
    assert cb_nested.can_execute() is True
    assert await cb_nested.call(_ok) == "recovered"

    # 3. Barrier concurrent HALF_OPEN probes: stale probe completing after generation advance cannot corrupt new gen
    cb_race = CircuitBreaker(
        "race", failure_threshold=1, recovery_timeout=0.005, half_open_max_calls=2
    )
    cb_race.record_failure()
    await asyncio.sleep(0.025)
    assert cb_race.state == CircuitState.HALF_OPEN

    probe1_started = asyncio.Event()
    release_probe1 = asyncio.Event()

    async def _slow_probe1() -> str:
        probe1_started.set()
        await release_probe1.wait()
        return "late_ok"

    async def _failing_probe2() -> str:
        raise RuntimeError("probe2 failed")

    t1 = asyncio.create_task(cb_race.call(_slow_probe1))
    await probe1_started.wait()
    with pytest.raises(RuntimeError, match="probe2 failed"):
        await cb_race.call(_failing_probe2)
    assert cb_race.state == CircuitState.OPEN
    gen_after_fail = cb_race._half_open_generation

    await asyncio.sleep(0.04)
    assert cb_race.state == CircuitState.HALF_OPEN
    gen_new_ho = cb_race._half_open_generation
    assert gen_new_ho > gen_after_fail

    # Let stale gen-1 probe1 finish; it must NOT advance new HALF_OPEN generation to PARTIAL_OPEN
    release_probe1.set()
    assert await t1 == "late_ok"
    assert cb_race.state == CircuitState.HALF_OPEN
    assert cb_race._half_open_calls == 0
    assert cb_race._half_open_generation == gen_new_ho

    # 4. Remaining recovery fallback and atomic invalid snapshot rejection (no phantom breaker)
    cb_rem = CircuitBreaker("rem", failure_threshold=1, recovery_timeout=10.0)
    cb_rem.load_dict({"state": "open", "failure_count": 1, "remaining_recovery_s": 5.0})
    assert 4.0 <= cb_rem.time_until_retry <= 5.5

    bad_path = tmp_path / "bad_snap.json"
    bad_path.write_text('{"phantom": {"state": "open", "failure_count": "NaN_bad"}}')
    reg = CircuitBreakerRegistry()
    reg.load_state(bad_path)
    assert "phantom" not in reg._breakers
    with pytest.raises(ValueError, match="Invalid"):
        cb_rem.load_dict({"state": "closed", "current_recovery_timeout": float("nan")})
    assert cb_rem._state == CircuitState.OPEN

    # 5. HB-124 Qualification: ALL in-flight completions (including CLOSED and PARTIAL_OPEN) are generation-fenced across reset()/load_dict()/transitions
    cb_all = CircuitBreaker("all_states", failure_threshold=2, recovery_timeout=0.02)
    c_started = asyncio.Event()
    c_release = asyncio.Event()

    async def _slow_closed_fail() -> str:
        c_started.set()
        await c_release.wait()
        raise RuntimeError("late closed failure")

    stale_closed_task = asyncio.create_task(cb_all.call(_slow_closed_fail))
    await c_started.wait()
    cb_all.reset()  # Advances global generation while CLOSED call is in flight
    c_release.set()
    with pytest.raises(RuntimeError, match="late closed failure"):
        await stale_closed_task
    assert cb_all.state == CircuitState.CLOSED
    assert cb_all._failure_count == 0
    assert cb_all.total_failures == 0
    assert cb_all.stale_failures_ignored == 1

    # Also test slow PARTIAL_OPEN completion completing after load_dict() epoch change
    cb_po = CircuitBreaker("po_fenced", failure_threshold=1, recovery_timeout=0.01)
    cb_po._state = CircuitState.PARTIAL_OPEN
    po_started = asyncio.Event()
    po_release = asyncio.Event()

    async def _slow_po_ok() -> str:
        po_started.set()
        await po_release.wait()
        return "late_po_ok"

    # Force deterministic admission even if random() < 0.5 by probing directly
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("random.random", lambda: 0.0)
        stale_po_task = asyncio.create_task(cb_po.call(_slow_po_ok))
        await po_started.wait()
    cb_po.load_dict(
        {"state": "closed", "failure_count": 0, "total_successes": 0, "total_failures": 0}
    )
    po_release.set()
    assert await stale_po_task == "late_po_ok"
    assert cb_po.total_successes == 0
    assert cb_po.stale_successes_ignored == 1
