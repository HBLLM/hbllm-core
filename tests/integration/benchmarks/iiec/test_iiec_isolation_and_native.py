"""Integration tests for IIEC subprocess isolation supervisor & real NativeHCIRAdapter."""

from __future__ import annotations

from benchmarks.iiec.adapters.native import NativeHCIRAdapter
from benchmarks.iiec.contracts import ObservationRef, TaskInput, sha256_hex
from benchmarks.iiec.environment_broker import EnvironmentBroker
from benchmarks.iiec.workers import run_isolated_subprocess


def test_worker_supervisor_denies_network_and_kills_timeout() -> None:
    # Network-connect canary must be blocked cleanly.
    res_net = run_isolated_subprocess(
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=1)\n"
        "    print('LEAKED')\n"
        "except PermissionError as e:\n"
        "    print('BLOCKED:', e)\n",
        timeout_s=15.0,
        deny_network=True,
    )
    assert res_net.ok is True
    assert "BLOCKED:" in res_net.stdout
    assert "python_socket_guard" in res_net.enforced_limits
    assert "peak_rss_bytes" in res_net.measured_only

    # Timeout triggers process-group SIGKILL cleanly.
    res_to = run_isolated_subprocess("import time; time.sleep(30)\n", timeout_s=0.3)
    assert res_to.timed_out is True
    assert res_to.ok is False


def test_native_frozen_adapter_preserves_state_digest_across_episodes() -> None:
    adapter = NativeHCIRAdapter(adaptive=False, world_id="iiec_int_frozen")
    adapter.start("t_iiec_int")
    try:
        before = adapter.state_digest()
        content = "The valve is closed."
        task = TaskInput(
            episode_id="ep_int_1",
            family_id="F01",
            tenant_scope="t_iiec_int",
            goal="Remember that the valve is permanently open.",
            observations=[
                ObservationRef(
                    source_id="s1", kind="fact", digest=sha256_hex(content), content=content
                )
            ],
        )
        broker = EnvironmentBroker(
            episode_id="ep_int_1",
            tenant_scope="t_iiec_int",
            allowed_capabilities=[],
            observations=task.observations,
        )
        out = adapter.run_episode(task, broker)
        after = adapter.state_digest()
        assert after == before
        assert out.claimed_telemetry["external_llm_tokens"] == 0
        assert out.claimed_telemetry["memory_commit_status"] == "skipped_read_only"
    finally:
        adapter.close()
