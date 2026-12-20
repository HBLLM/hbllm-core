"""Isolated subprocess worker supervisor with process-group kill & resource limits (IIEC-005, IIEC-015)."""

from __future__ import annotations

import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WorkerResult:
    ok: bool
    exit_code: int | None
    timed_out: bool
    output_exceeded: bool
    wall_ms: float
    peak_rss_bytes: int
    stdout: str
    stderr: str
    enforced_limits: tuple[str, ...]
    measured_only: tuple[str, ...]


def run_isolated_subprocess(
    code: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 10.0,
    cpu_limit_s: int | None = None,
    max_output_bytes: int = 65_536,
    max_file_bytes: int | None = 16_777_216,
    deny_network: bool = True,
    extra_env: dict[str, str] | None = None,
) -> WorkerResult:
    """Execute Python snippet in an isolated temp workdir & process group with strict teardown.

    Explicitly separates OS-enforced limits from measured-only telemetry (macOS/Darwin
    does not strictly enforce ``RLIMIT_AS`` for native/mapped regions, so hard RSS caps
    are reported honestly as measured-only unless run inside a cgroup/container).
    """
    workdir = Path(tempfile.mkdtemp(prefix="iiec_worker_"))
    enforced: list[str] = ["wall_timeout", "process_group_kill", "isolated_temp_workdir"]
    measured_only: list[str] = ["peak_rss_bytes"]

    runner_prefix = ""
    if deny_network:
        enforced.append("python_socket_guard")
        runner_prefix = (
            "import socket as _s\n"
            "def _deny_net(*_a, **_kw):\n"
            "    raise PermissionError('iiec_outbound_network_denied')\n"
            "_s.socket.connect = _deny_net\n"
            "_s.create_connection = _deny_net\n"
            "_s.getaddrinfo = _deny_net\n"
        )

    script_path = workdir / "worker.py"
    script_path.write_text(runner_prefix + code, encoding="utf-8")

    # Minimal clean environment (strips secrets/API keys).
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": os.getcwd(),
        "HOME": str(workdir),
        "TMPDIR": str(workdir),
        "HBLLM_DATABASE_URL": "",
        "HBLLM_ENV": "development",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if extra_env:
        env.update(extra_env)

    def _apply_rlimits() -> None:
        if cpu_limit_s is not None and cpu_limit_s > 0:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit_s, cpu_limit_s))
        if max_file_bytes is not None and max_file_bytes > 0:
            resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))

    if cpu_limit_s is not None and cpu_limit_s > 0:
        enforced.append("rlimit_cpu")
    if max_file_bytes is not None and max_file_bytes > 0:
        enforced.append("rlimit_fsize")

    input_bytes = (json.dumps(payload) if payload is not None else "").encode("utf-8")
    t0 = time.monotonic()
    timed_out = False
    output_exceeded = False
    stdout_b = b""
    stderr_b = b""
    rc: int | None = None
    peak_rss = 0

    proc = subprocess.Popen(
        [sys.executable, str(script_path)],
        cwd=str(workdir),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=_apply_rlimits if os.name == "posix" else None,
    )
    try:
        try:
            stdout_b, stderr_b = proc.communicate(input=input_bytes, timeout=max(0.05, timeout_s))
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout_b, stderr_b = proc.communicate(timeout=5.0)
            rc = proc.returncode
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        # Darwin reports ru_maxrss in bytes; Linux reports kilobytes.
        peak_rss = int(ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024)
        if len(stdout_b) > max_output_bytes:
            output_exceeded = True
            stdout_b = stdout_b[:max_output_bytes]
    finally:
        # Guarantee no lingering descendants in worker process group.
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        shutil.rmtree(workdir, ignore_errors=True)

    wall_ms = round((time.monotonic() - t0) * 1000.0, 3)
    return WorkerResult(
        ok=(rc == 0 and not timed_out and not output_exceeded),
        exit_code=rc,
        timed_out=timed_out,
        output_exceeded=output_exceeded,
        wall_ms=wall_ms,
        peak_rss_bytes=peak_rss,
        stdout=stdout_b.decode("utf-8", errors="replace"),
        stderr=stderr_b.decode("utf-8", errors="replace"),
        enforced_limits=tuple(enforced),
        measured_only=tuple(measured_only),
    )
