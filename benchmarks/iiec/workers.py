"""Isolated subprocess worker supervisor with OS sandbox & bounded streaming I/O (IIEC-005, IIEC-015)."""

from __future__ import annotations

import json
import os
import resource
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SANDBOX_EXEC = shutil.which("sandbox-exec")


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


def _build_seatbelt_profile(
    workdir: Path,
    *,
    deny_network: bool,
    deny_read_paths: Sequence[Path],
) -> str:
    """Build a minimal macOS Seatbelt (SBPL) profile denying network, outside writes, & private reads."""
    wd = str(workdir.resolve()).replace('"', '\\"')
    lines = [
        "(version 1)",
        "(allow default)",
    ]
    if deny_network:
        lines.append("(deny network*)")
    # Restrict filesystem writes strictly to the isolated temp workdir and /dev/null.
    lines.append("(deny file-write*)")
    lines.append(f'(allow file-write* (subpath "{wd}"))')
    lines.append('(allow file-write* (literal "/dev/null"))')
    for dp in deny_read_paths:
        escaped = str(dp.resolve()).replace('"', '\\"')
        lines.append(f'(deny file-read* (subpath "{escaped}"))')
    return "\n".join(lines) + "\n"


def _drain_bounded(
    proc: subprocess.Popen[bytes],
    *,
    input_bytes: bytes,
    timeout_s: float,
    max_output_bytes: int,
) -> tuple[bytes, bytes, bool, bool]:
    """Read stdout/stderr incrementally via selectors; kill immediately on timeout or byte overflow."""
    if proc.stdin is not None:
        try:
            if input_bytes:
                proc.stdin.write(input_bytes)
            proc.stdin.close()
        except BrokenPipeError:
            pass

    sel = selectors.DefaultSelector()
    assert proc.stdout is not None and proc.stderr is not None
    os.set_blocking(proc.stdout.fileno(), False)
    os.set_blocking(proc.stderr.fileno(), False)
    sel.register(proc.stdout, selectors.EVENT_READ, data="stdout")
    sel.register(proc.stderr, selectors.EVENT_READ, data="stderr")

    out_buf = bytearray()
    err_buf = bytearray()
    total_read = 0
    timed_out = False
    output_exceeded = False
    deadline = time.monotonic() + max(0.05, timeout_s)

    try:
        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                timed_out = True
                break
            events = sel.select(timeout=min(0.1, remaining))
            if not events:
                if proc.poll() is not None:
                    break
                continue
            for key, _ in events:
                stream_name = str(key.data)
                try:
                    chunk = os.read(key.fd, min(8192, max(1, max_output_bytes - total_read + 1)))
                except BlockingIOError:
                    continue
                if not chunk:
                    sel.unregister(key.fileobj)
                    continue
                total_read += len(chunk)
                if total_read > max_output_bytes:
                    output_exceeded = True
                    allowed = max(0, max_output_bytes - (len(out_buf) + len(err_buf)))
                    if stream_name == "stdout":
                        out_buf.extend(chunk[:allowed])
                    else:
                        err_buf.extend(chunk[:allowed])
                    break
                if stream_name == "stdout":
                    out_buf.extend(chunk)
                else:
                    err_buf.extend(chunk)
            if output_exceeded:
                break
    finally:
        sel.close()

    if timed_out or output_exceeded:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    try:
        proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait(timeout=2.0)

    return bytes(out_buf), bytes(err_buf), timed_out, output_exceeded


def run_isolated_subprocess(
    code: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 10.0,
    cpu_limit_s: int | None = None,
    max_output_bytes: int = 65_536,
    max_file_bytes: int | None = 16_777_216,
    deny_network: bool = True,
    deny_read_paths: Sequence[str | Path] = (),
    use_os_sandbox: bool = True,
    extra_env: dict[str, str] | None = None,
) -> WorkerResult:
    """Execute Python snippet in an OS-sandboxed temp workdir & process group with bounded streaming.

    On macOS/Darwin with ``/usr/bin/sandbox-exec``, applies a Seatbelt profile denying outbound
    network, writes outside the temp workdir, and reads to ``deny_read_paths``.
    Explicitly separates OS-enforced limits from measured-only telemetry (hard RSS caps remain
    ``measured_only`` without Linux cgroups/containers).
    """
    workdir = Path(tempfile.mkdtemp(prefix="iiec_worker_"))
    enforced: list[str] = [
        "wall_timeout",
        "process_group_kill",
        "isolated_temp_workdir",
        "bounded_streaming_output",
    ]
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

    cmd = [sys.executable, str(script_path)]
    if use_os_sandbox and _SANDBOX_EXEC is not None and sys.platform == "darwin":
        profile_str = _build_seatbelt_profile(
            workdir,
            deny_network=deny_network,
            deny_read_paths=[Path(p) for p in deny_read_paths],
        )
        cmd = [_SANDBOX_EXEC, "-p", profile_str, *cmd]
        enforced.append("os_seatbelt_fs_write_restrict")
        if deny_network:
            enforced.append("os_seatbelt_network_deny")
        if deny_read_paths:
            enforced.append("os_seatbelt_private_read_deny")

    input_bytes = (json.dumps(payload) if payload is not None else "").encode("utf-8")
    t0 = time.monotonic()
    timed_out = False
    output_exceeded = False
    stdout_b = b""
    stderr_b = b""
    rc: int | None = None
    peak_rss = 0

    proc = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
        preexec_fn=_apply_rlimits if os.name == "posix" else None,
    )
    try:
        stdout_b, stderr_b, timed_out, output_exceeded = _drain_bounded(
            proc,
            input_bytes=input_bytes,
            timeout_s=timeout_s,
            max_output_bytes=max_output_bytes,
        )
        rc = proc.returncode
        ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        peak_rss = int(ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024)
    finally:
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
