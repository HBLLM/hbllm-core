"""Adversarial regression suite for Packages C3 & C4 (Math, World, Planning & Scheduler)."""

from __future__ import annotations

import asyncio
import time
from unittest.mock import MagicMock

import pytest

from hbllm.hcir.capabilities.math_capabilities import compute_math_discover, compute_math_eval
from hbllm.hcir.capabilities.planning_capabilities import execute_planning_capability
from hbllm.hcir.capabilities.world_capabilities import (
    WorldKernelCapabilityExecutor,
    execute_world_capability,
)
from hbllm.hcir.kernel.cognitive_abi import CapabilityCall, CapabilityStatus
from hbllm.hcir.kernel.services import KernelServices
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.hcir.world_kernel import WorldKernel
from hbllm.serving.cognitive_scheduler import ScheduledTask, ServingTaskScheduler, TaskState


def test_c3_cu029_math_exactness_bounds_and_units() -> None:
    exact = compute_math_eval("1/3 + 1/6", exact=True)
    assert exact["ok"] is True
    assert exact["status"] == "SUCCESS"
    assert exact["value_kind"] == "exact_rational"
    assert exact["numerator"] == 1
    assert exact["denominator"] == 2
    assert exact["result_text"] == "1/2"

    oversized = compute_math_eval("1+" * 2500 + "1")
    assert oversized["ok"] is False and oversized["status"] == "INVALID"

    bad_var = compute_math_eval("x + 1", variables={"x": float("nan")})
    assert bad_var["ok"] is False and bad_var["status"] == "INVALID"

    bool_var = compute_math_eval("x + 1", variables={"x": True})  # type: ignore[dict-item]
    assert bool_var["ok"] is False and bool_var["status"] == "INVALID"

    cplx = compute_math_eval("(-1) ** 0.5")
    assert cplx["ok"] is False and cplx["status"] == "UNSUPPORTED"

    mismatch = compute_math_eval(
        "dist + dur",
        quantities={"dist": {"value": 5, "unit": "m"}, "dur": {"value": 2, "unit": "s"}},
    )
    assert mismatch["ok"] is False
    assert mismatch["status"] == "INVALID"
    assert "mismatch" in mismatch["error"].lower()

    compat = compute_math_eval(
        "a + b",
        quantities={"a": {"value": 3, "unit": "L"}, "b": {"value": 2, "unit": "L"}},
        exact=True,
    )
    assert compat["ok"] is True
    assert compat["unit"] == "L"
    assert compat["value_kind"] == "exact_integer"
    assert compat["value"] == 5

    disc = compute_math_discover("")
    assert disc["status"] == "SUCCESS"
    assert disc["proof_verified"] is False


def test_c4_cu007_planning_fail_closed_and_real_wiring() -> None:
    empty = execute_planning_capability(
        CapabilityCall(capability_name="planning.generate_candidates", arguments={})
    )
    assert empty.status == CapabilityStatus.NO_RESULT
    assert empty.output["candidates_generated"] == 0
    assert empty.output["selected_plan"] is None

    no_planner = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.generate_candidates",
            arguments={"goal": {"id": "g1", "description": "d"}, "candidate_actions": ["A", "B"]},
        ),
        planner=None,
    )
    assert no_planner.status == CapabilityStatus.UNAVAILABLE
    assert no_planner.output["selected_plan"] is None

    failing = MagicMock()
    failing.evaluate_and_select_sync.side_effect = RuntimeError("solver boom")
    err_res = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.generate_candidates",
            arguments={"goal": {"id": "g1", "description": "d"}, "candidate_actions": ["A", "B"]},
        ),
        planner=failing,
    )
    assert err_res.status == CapabilityStatus.FAILED
    assert err_res.output["selected_plan"] is None

    missing_energy = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.validate",
            arguments={"preconditions": {"energy_required": 10}},
        )
    )
    assert missing_energy.status == CapabilityStatus.UNKNOWN
    assert missing_energy.output["valid"] is False

    cyclic = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.validate",
            arguments={"dependencies": {"a": ["b"], "b": ["a"]}},
        )
    )
    assert cyclic.status == CapabilityStatus.VALIDATION_FAILED
    assert cyclic.output["valid"] is False

    no_decomp = execute_planning_capability(
        CapabilityCall(
            capability_name="planning.expand",
            arguments={"primary_goal": {"id": "g1", "description": "d"}},
        ),
        decomposer=None,
        workspace=None,
    )
    assert no_decomp.status == CapabilityStatus.UNAVAILABLE

    ws = HCIRWorkspaceState()
    svc = KernelServices.create_default(ws)
    impl = svc.capability_resolver.resolve_implementation("planning.generate_candidates")
    assert impl is not None
    assert impl.executor.is_available is True


@pytest.mark.asyncio
async def test_c4_cu008_world_fail_closed_and_epistemic_kinds() -> None:
    caps = (
        "world.predict",
        "world.evaluate_error",
        "world.select_action",
        "world.query_state",
        "world.sync_twin",
        "world.predictive_coding_cycle",
        "world.path_integrate_odometry",
        "world.assess_metacognitive_agency",
        "world.synthesize_skills",
        "world.superposition_rollout",
    )
    for cap in caps:
        res = execute_world_capability(
            CapabilityCall(capability_name=cap, arguments={"action_intent": "move"}),
            kernel=None,
        )
        assert res.status == CapabilityStatus.UNAVAILABLE, f"{cap} did not fail closed"
        assert not (res.output or {}).get("synced")

    ws = HCIRWorkspaceState()
    kernel = WorldKernel(ws)
    ro_sync = execute_world_capability(
        CapabilityCall(
            capability_name="world.sync_twin",
            arguments={"variable_name": "temp", "value": 99, "read_only": True},
        ),
        kernel=kernel,
    )
    assert ro_sync.status == CapabilityStatus.DENIED
    assert ro_sync.output["synced"] is False

    pred = execute_world_capability(
        CapabilityCall(capability_name="world.predict", arguments={"action_intent": "move"}),
        kernel=kernel,
    )
    assert pred.status == CapabilityStatus.SUCCESS
    assert pred.output["epistemic_kind"] == "predicted"

    state = execute_world_capability(
        CapabilityCall(capability_name="world.query_state", arguments={}),
        kernel=kernel,
    )
    assert state.status == CapabilityStatus.SUCCESS
    assert state.output["epistemic_kind"] == "observed_state"

    ex = WorldKernelCapabilityExecutor(kernel)
    bad = await ex.execute({"capability": "world.sync_twin", "read_only": True})
    assert bad["status"] == "denied"
    assert bad["ok"] is False


@pytest.mark.asyncio
async def test_c4_cu019_scheduler_scope_rejection_fencing_and_expiry() -> None:
    t = ScheduledTask(name="t", tenant_id="t1", principal_id="alice", generation=2)
    assert t.tenant_id == "t1" and t.principal_id == "alice" and t.generation == 2

    sched = ServingTaskScheduler(max_queue_size=1)
    ran: list[str] = []

    async def _work(label: str) -> str:
        ran.append(label)
        return label

    # Fill queue (size=1) and verify second task is REJECTED with coroutine closed cleanly
    tid1 = await sched.submit_background(_work("first"), name="first", tenant_id="t1")
    tid2 = await sched.submit_background(_work("second"), name="second", tenant_id="t1")
    assert sched.get_task_status(tid1) == TaskState.PENDING
    assert sched.get_task_status(tid2) == TaskState.REJECTED
    while not sched._queue.empty():
        _, _, queued_task = sched._queue.get_nowait()
        sched._close_coro(queued_task.coro)
        queued_task.coro = None

    # Cancel a recurring_id that already has a queued tick -> fenced before execution
    sched2 = ServingTaskScheduler(max_queue_size=10)
    rec_id = "rec_fenced"
    sched2._recurring_generations[rec_id] = 1
    fenced_tid = await sched2.submit_background(
        _work("fenced_tick"),
        name="fenced_tick",
        recurring_id=rec_id,
        generation=1,
    )
    expired_tid = await sched2.submit_background(
        _work("expired_task"),
        name="expired_task",
        deadline_mono=time.monotonic() - 1.0,
    )
    ok_tid = await sched2.submit_background(
        _work("valid_task"),
        name="valid_task",
        tenant_id="t1",
        principal_id="alice",
        deadline_mono=time.monotonic() + 5.0,
    )
    assert sched2.cancel_recurring(rec_id) is True

    await sched2.start(num_workers=1)
    await asyncio.sleep(0.15)
    await sched2.stop()

    assert ran == ["valid_task"]
    assert sched2.get_task_status(fenced_tid) == TaskState.CANCELLED
    assert sched2.get_task_status(expired_tid) == TaskState.EXPIRED
    assert sched2.get_task_status(ok_tid) == TaskState.COMPLETED
