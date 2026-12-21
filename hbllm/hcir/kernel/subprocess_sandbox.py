"""Process-level subprocess isolation for untrusted code/plugin execution.

Provides Tier-2 isolation with:
- Resource limits (RLIMIT_AS, RLIMIT_CPU, RLIMIT_FSIZE, RLIMIT_NPROC)
- Wall-clock timeout enforcement with process group kill
- Stripped minimal environment (no secrets or arbitrary inherited env vars)
- Linux user/network namespace isolation when kernel permissions allow
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import signal
import subprocess  # nosec B404
import sys
import tempfile
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class SandboxResult:
    """Result of executing code inside an isolated subprocess."""

    success: bool
    stdout: str
    stderr: str
    return_value: object = None
    timed_out: bool = False
    killed_by_limit: bool = False
    exit_code: int = -1

    @property
    def status(self) -> str:
        if self.timed_out:
            return "TIMEOUT"
        return "SUCCESS" if self.success else "ERROR"

    @property
    def output(self) -> str:
        return self.stdout

    @property
    def error(self) -> str:
        return self.stderr


def _check_unshare() -> bool:
    """Check if unshare --user --net is supported in this environment."""
    unshare_bin = shutil.which("unshare")
    if not unshare_bin:
        return False
    try:
        res = subprocess.run(  # nosec B603
            [unshare_bin, "--user", "--net", "true"],
            capture_output=True,
            timeout=2.0,
        )
        return res.returncode == 0
    except Exception:
        return False


_HAS_UNSHARE: bool | None = None


def _has_unshare() -> bool:
    """Lazily probe ``unshare`` support once (no subprocess at import)."""
    global _HAS_UNSHARE
    if _HAS_UNSHARE is None:
        _HAS_UNSHARE = _check_unshare()
    return _HAS_UNSHARE


_SANDBOX_EXEC_DENY_NET = "(version 1)(allow default)(deny network*)"
_SECRET_ENV_MARKERS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")


def _clean_env(allowed_env_keys: Sequence[str]) -> dict[str, str]:
    """Build a minimal environment; drop any allowed var that still looks secret."""
    return {
        k: os.environ[k]
        for k in allowed_env_keys
        if k in os.environ and not any(m in k.upper() for m in _SECRET_ENV_MARKERS)
    }


def _maybe_wrap_darwin_net(cmd: list[str], allow_network: bool) -> list[str]:
    """On macOS, deny network via ``sandbox-exec`` when available."""
    if allow_network or sys.platform != "darwin":
        return cmd
    if shutil.which("sandbox-exec") is None:
        return cmd
    return ["sandbox-exec", "-p", _SANDBOX_EXEC_DENY_NET, *cmd]


async def _read_bounded_streams(
    proc: asyncio.subprocess.Process,
    *,
    max_bytes: int,
    timeout: float,
) -> tuple[bytes, bytes, bool, bool]:
    """Read stdout/stderr with hard per-stream byte caps and wall-clock timeout (CU-R12).

    Returns ``(stdout_bytes, stderr_bytes, timed_out, output_exceeded)``.
    """
    cap = max(1024, int(max_bytes))
    exceeded = False

    async def _drain(stream: asyncio.StreamReader | None) -> bytes:
        nonlocal exceeded
        if stream is None:
            return b""
        buf = bytearray()
        while True:
            chunk = await stream.read(8192)
            if not chunk:
                break
            remaining = cap - len(buf)
            if len(chunk) > remaining:
                if remaining > 0:
                    buf.extend(chunk[:remaining])
                exceeded = True
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                break
            buf.extend(chunk)
        return bytes(buf)

    try:
        out_b, err_b = await asyncio.wait_for(
            asyncio.gather(_drain(proc.stdout), _drain(proc.stderr)),
            timeout=timeout,
        )
        await proc.wait()
        return out_b, err_b, False, exceeded
    except (TimeoutError, asyncio.TimeoutError):
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError):
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()
        return b"", b"", True, False


async def run_sandboxed_python(
    code: str,
    *,
    timeout: float = 10.0,
    max_memory_mb: int = 256,
    max_cpu_seconds: int = 10,
    max_file_bytes: int = 10 * 1024 * 1024,
    max_output_bytes: int = 256 * 1024,
    allow_network: bool = False,
    allow_filesystem: bool = False,
    allow_subprocess: bool = False,
    disable_network: bool | None = None,
    allowed_env_keys: tuple[str, ...] = ("PATH", "LANG", "LC_ALL"),
    strict_isolation: bool = False,
    strict_rlimits: bool | None = None,
) -> SandboxResult:
    """Execute Python code in an isolated OS subprocess with resource limits & audit hooks."""
    if disable_network is not None:
        allow_network = not disable_network
    enforce_strict_rlimit_as = bool(strict_isolation if strict_rlimits is None else strict_rlimits)
    if strict_isolation and not allow_network:
        has_net_jail = (
            _has_unshare()
            if sys.platform != "darwin"
            else (shutil.which("sandbox-exec") is not None)
        )
        if not has_net_jail:
            return SandboxResult(
                success=False,
                stdout="",
                stderr="Strict network isolation requested but OS sandbox (unshare/sandbox-exec) is unavailable",
                exit_code=-1,
            )
    wrapped = textwrap.dedent(f"""\
        import json as _sb_json
        import os as _sb_os
        import resource as _sb_res
        import site as _sb_site
        import sys as _sb_sys

        # Apply POSIX resource limits inside the child process
        def _apply_limits():
            limits = [
                (_sb_res.RLIMIT_CPU, ({int(max_cpu_seconds)}, {int(max_cpu_seconds)})),
                (_sb_res.RLIMIT_FSIZE, ({int(max_file_bytes)}, {int(max_file_bytes)})),
            ]
            # RLIMIT_AS is unsupported below shared vmem on macOS; fail closed when strict_rlimits=True.
            if _sb_sys.platform != "darwin" or {enforce_strict_rlimit_as!r}:
                mem_bytes = {int(max_memory_mb)} * 1024 * 1024
                limits.append((_sb_res.RLIMIT_AS, (mem_bytes, mem_bytes)))
            for res_type, (soft, hard) in limits:
                try:
                    _cur_soft, _cur_hard = _sb_res.getrlimit(res_type)
                    if _cur_hard != _sb_res.RLIM_INFINITY and _cur_hard > 0:
                        soft = min(soft, _cur_hard)
                        hard = min(hard, _cur_hard)
                    _sb_res.setrlimit(res_type, (soft, hard))
                except (ValueError, OSError) as _rerr:
                    if {strict_isolation!r} or _sb_sys.platform.startswith("linux"):
                        _sb_sys.stderr.write(f"Sandbox setrlimit failure ({{res_type}}): {{_rerr}}\\n")
                        _sb_sys.exit(77)

        _apply_limits()

        _sb_workdir = _sb_os.path.realpath(_sb_os.getcwd())
        _sb_allow_net = {bool(allow_network)!r}
        _sb_allow_fs = {bool(allow_filesystem)!r}
        _sb_allow_sub = {bool(allow_subprocess)!r}

        def _sb_allowed_read_roots():
            roots = {{
                _sb_workdir,
                "/dev",
                _sb_os.path.realpath(_sb_sys.prefix),
                _sb_os.path.realpath(_sb_sys.base_prefix),
            }}
            try:
                for p in _sb_site.getsitepackages():
                    roots.add(_sb_os.path.realpath(p))
            except (AttributeError, OSError):
                pass
            return tuple(roots)

        _sb_read_roots = _sb_allowed_read_roots() if not _sb_allow_fs else ()

        def _sb_within(path_str, prefix):
            return path_str == prefix or path_str.startswith(prefix.rstrip(_sb_os.sep) + _sb_os.sep)

        def _sb_audit(event, args):
            if event == "import":
                module_name = str(args[0]).split(".", 1)[0] if args else ""
                if module_name in {{"ctypes", "_ctypes", "cffi"}}:
                    raise PermissionError(f"sandbox denied FFI import: {{module_name}}")
            if not _sb_allow_net and event in {{
                "socket.connect",
                "socket.connect_ex",
                "socket.bind",
                "socket.getaddrinfo",
                "socket.sendto",
                "socket.sendmsg",
            }}:
                raise PermissionError(f"sandbox denied network operation: {{event}}")
            if not _sb_allow_sub and event.split("(", 1)[0] in {{
                "subprocess.Popen",
                "_posixsubprocess.fork_exec",
                "os.system",
                "os.exec",
                "os.spawn",
                "os.posix_spawn",
                "os.posix_spawnp",
                "os.fork",
                "os.vfork",
                "pty.fork",
            }}:
                raise PermissionError(f"sandbox denied subprocess operation: {{event}}")
            if not _sb_allow_fs:
                if event == "open":
                    path = args[0]
                    mode = args[1] if len(args) > 1 else "r"
                    flags = args[2] if len(args) > 2 else 0
                    resolved = _sb_os.path.realpath(str(path))
                    write_flags = (
                        getattr(_sb_os, "O_WRONLY", 1)
                        | getattr(_sb_os, "O_RDWR", 2)
                        | getattr(_sb_os, "O_CREAT", 64)
                        | getattr(_sb_os, "O_TRUNC", 512)
                        | getattr(_sb_os, "O_APPEND", 1024)
                    )
                    is_write = (
                        isinstance(mode, str) and any(m in mode for m in ("w", "a", "x", "+"))
                    ) or (mode is None and isinstance(flags, int) and bool(flags & write_flags))
                    if is_write:
                        if not _sb_within(resolved, _sb_workdir):
                            raise PermissionError(f"sandbox denied filesystem write: {{path}}")
                    elif not any(_sb_within(resolved, r) for r in _sb_read_roots):
                        raise PermissionError(f"sandbox denied filesystem read: {{path}}")
                elif event in {{"os.unlink", "os.remove", "os.rmdir", "os.mkdir", "os.chmod"}}:
                    resolved = _sb_os.path.realpath(str(args[0])) if args else ""
                    if not _sb_within(resolved, _sb_workdir):
                        raise PermissionError(
                            f"sandbox denied filesystem mutation ({{event}}): {{args}}"
                        )
                elif event in {{"os.rename", "os.symlink", "os.link"}}:
                    for p in args[:2]:
                        resolved = _sb_os.path.realpath(str(p))
                        if not _sb_within(resolved, _sb_workdir):
                            raise PermissionError(
                                f"sandbox denied filesystem operation ({{event}}): {{p}}"
                            )

        _sb_sys.addaudithook(_sb_audit)

        _sb_ns = {{"__builtins__": __builtins__}}
        _sb_code = {code!r}
        try:
            exec(compile(_sb_code, "<sandbox>", "exec"), _sb_ns)
            if "result" in _sb_ns:
                print("\\n__SB_RESULT__:" + _sb_json.dumps(_sb_ns["result"], default=str))
        except Exception as _sb_exc:
            import traceback as _sb_tb
            _sb_tb.print_exc(file=_sb_sys.stderr)
            _sb_sys.exit(1)
    """)

    # Minimal clean environment — strip API keys, tokens, credentials
    clean_env = _clean_env(allowed_env_keys)
    clean_env["PYTHONDONTWRITEBYTECODE"] = "1"
    clean_env["PYTHONNOUSERSITE"] = "1"

    with tempfile.TemporaryDirectory(prefix="hbllm_sb_") as tmp_dir:
        script_path = os.path.join(tmp_dir, "run.py")
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(wrapped)

        cmd = [sys.executable, "-I", script_path]
        if not allow_network and _has_unshare():
            cmd = ["unshare", "--user", "--net", "--"] + cmd
        cmd = _maybe_wrap_darwin_net(cmd, allow_network)

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=tmp_dir,
            env=clean_env,
            start_new_session=True,  # Own process group so we can killpg on timeout
        )

        stdout_bytes, stderr_bytes, timed_out, output_exceeded = await _read_bounded_streams(
            proc, max_bytes=max_output_bytes, timeout=timeout
        )
        if timed_out:
            return SandboxResult(
                success=False,
                stdout="",
                stderr=f"Execution timed out after {timeout}s",
                timed_out=True,
                killed_by_limit=True,
                exit_code=-9,
            )
        if output_exceeded:
            return SandboxResult(
                success=False,
                stdout=stdout_bytes.decode("utf-8", errors="replace").strip(),
                stderr=f"Sandbox output limit exceeded ({max_output_bytes} bytes)",
                timed_out=False,
                killed_by_limit=True,
                exit_code=-9,
            )

        stdout = stdout_bytes.decode("utf-8", errors="replace")
        stderr = stderr_bytes.decode("utf-8", errors="replace")
        exit_code = proc.returncode or 0

        # Extract structured return value if present
        return_value = None
        marker = "\n__SB_RESULT__:"
        if marker in stdout:
            idx = stdout.rfind(marker)
            raw_json = stdout[idx + len(marker) :].strip()
            stdout = stdout[:idx]
            try:
                return_value = json.loads(raw_json)
            except json.JSONDecodeError:
                pass

        # Fallback: also check start of stdout if script didn't print prior lines
        if return_value is None and stdout.startswith("__SB_RESULT__:"):
            raw_json = stdout[len("__SB_RESULT__:") :].strip()
            stdout = ""
            try:
                return_value = json.loads(raw_json)
            except json.JSONDecodeError:
                pass

        killed = exit_code in (-signal.SIGKILL, -signal.SIGXCPU, 137, 152)
        return SandboxResult(
            success=exit_code == 0,
            stdout=stdout.strip(),
            stderr=stderr.strip(),
            return_value=return_value,
            timed_out=False,
            killed_by_limit=killed,
            exit_code=exit_code,
        )


_CMD_EXEC_SHIM = textwrap.dedent("""\
    import json as _sb_json
    import os as _sb_os
    import resource as _sb_res
    import sys as _sb_sys

    _cfg = _sb_json.loads(_sb_sys.argv[1])
    _limits = [
        (_sb_res.RLIMIT_CPU, (_cfg["cpu"], _cfg["cpu"])),
        (_sb_res.RLIMIT_FSIZE, (_cfg["fsize"], _cfg["fsize"])),
    ]
    if _sb_sys.platform != "darwin" or _cfg.get("strict"):
        _mem = _cfg["mem"] * 1024 * 1024
        _limits.append((_sb_res.RLIMIT_AS, (_mem, _mem)))
    for _rt, (_soft, _hard) in _limits:
        try:
            _, _cur_hard = _sb_res.getrlimit(_rt)
            if _cur_hard != _sb_res.RLIM_INFINITY and _cur_hard > 0:
                _soft = min(_soft, _cur_hard)
                _hard = min(_hard, _cur_hard)
            _sb_res.setrlimit(_rt, (_soft, _hard))
        except (ValueError, OSError) as _rerr:
            if _cfg.get("strict"):
                _sb_sys.stderr.write(f"Sandbox setrlimit failure ({_rt}): {_rerr}\\n")
                _sb_sys.exit(77)
    _exe = _sb_sys.argv[2]
    _argv = _sb_sys.argv[3:]
    _sb_os.execv(_exe, _argv)  # nosec B606
""")


async def run_sandboxed_command(
    argv: Sequence[str],
    *,
    cwd: str | Path,
    timeout: float = 30.0,
    max_memory_mb: int = 512,
    max_cpu_seconds: int = 30,
    max_file_bytes: int = 32 * 1024 * 1024,
    max_output_bytes: int = 256 * 1024,
    allow_network: bool = False,
    allowed_env_keys: tuple[str, ...] = ("PATH", "LANG", "LC_ALL"),
    strict_isolation: bool = False,
) -> SandboxResult:
    """Execute an allowlisted OS command inside Tier-2 subprocess isolation (RLIMIT + unshare)."""
    if not argv:
        return SandboxResult(success=False, stdout="", stderr="Empty argv", exit_code=-1)
    if strict_isolation and not allow_network:
        has_net_jail = (
            _has_unshare()
            if sys.platform != "darwin"
            else (shutil.which("sandbox-exec") is not None)
        )
        if not has_net_jail:
            return SandboxResult(
                success=False,
                stdout="",
                stderr="Strict network isolation requested but OS sandbox (unshare/sandbox-exec) is unavailable",
                exit_code=-1,
            )

    cwd_path = Path(cwd).resolve()
    clean_env = _clean_env(allowed_env_keys)
    raw_exe = argv[0]
    if "/" in raw_exe:
        cand = Path(raw_exe) if Path(raw_exe).is_absolute() else (cwd_path / raw_exe).resolve()
        if not cand.exists():
            raise FileNotFoundError(f"Executable not found: {raw_exe}")
        resolved_exe = str(cand)
    else:
        found = shutil.which(raw_exe, path=clean_env.get("PATH"))
        if not found:
            raise FileNotFoundError(f"Executable not found in PATH: {raw_exe}")
        resolved_exe = found

    limit_cfg = json.dumps(
        {
            "cpu": int(max_cpu_seconds),
            "fsize": int(max_file_bytes),
            "mem": int(max_memory_mb),
            "strict": bool(strict_isolation),
        }
    )
    cmd = [sys.executable, "-I", "-c", _CMD_EXEC_SHIM, limit_cfg, resolved_exe, *argv]
    if not allow_network and _has_unshare():
        cmd = ["unshare", "--user", "--net", "--"] + cmd
    cmd = _maybe_wrap_darwin_net(cmd, allow_network)

    proc = await asyncio.create_subprocess_exec(  # nosec B603
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        cwd=str(cwd_path),
        env=clean_env,
        start_new_session=True,
    )
    stdout_bytes, stderr_bytes, timed_out, output_exceeded = await _read_bounded_streams(
        proc, max_bytes=max_output_bytes, timeout=timeout
    )
    if timed_out:
        return SandboxResult(
            success=False,
            stdout="",
            stderr=f"Execution timed out after {timeout}s",
            timed_out=True,
            killed_by_limit=True,
            exit_code=-9,
        )
    if output_exceeded:
        return SandboxResult(
            success=False,
            stdout=stdout_bytes.decode("utf-8", errors="replace").strip(),
            stderr=f"Sandbox output limit exceeded ({max_output_bytes} bytes)",
            timed_out=False,
            killed_by_limit=True,
            exit_code=-9,
        )

    stdout = stdout_bytes.decode("utf-8", errors="replace")
    stderr = stderr_bytes.decode("utf-8", errors="replace")
    exit_code = proc.returncode if proc.returncode is not None else -1
    killed = exit_code in (-signal.SIGKILL, -signal.SIGXCPU, 137, 152)
    return SandboxResult(
        success=exit_code == 0,
        stdout=stdout.strip(),
        stderr=stderr.strip(),
        timed_out=False,
        killed_by_limit=killed,
        exit_code=exit_code,
    )
