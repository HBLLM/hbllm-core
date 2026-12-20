"""
Capability Sandboxing — Two-tier security & isolation boundaries for capability execution.

HBLLM enforces a verified defense-in-depth sandboxing architecture across two distinct tiers:

    Tier 1: Logical Capability Policy Sandbox (HCIR Kernel Level)
    ├── Permission tokens   (allow_filesystem, allow_network, allow_subprocess, allow_db_write)
    ├── Resource limits     (max_cpu_seconds, max_memory_mb, timeout_seconds)
    ├── Trust levels        (UNTRUSTED, VERIFIED, SYSTEM)
    └── Dynamic inference   (AST & parameter inspection to prevent permission bypass)

    Tier 2: Physical Process Isolation Sandbox (OS / Process Level)
    ├── AST code validation (blocking __subclasses__, exec, eval, builtins)
    ├── POSIX quotas        (RLIMIT_AS memory limit, RLIMIT_CPU core execution time)
    ├── Environment strip   (isolated PATH, minimal environment variables)
    └── Network namespace   (Linux unshare -Urn network isolation)

Capabilities declaring ``IsolationMode.SUBPROCESS`` or executing untrusted Python code
are automatically dispatched through Tier 2 via ``hbllm.hcir.kernel.subprocess_sandbox.run_sandboxed_python``.
"""

from __future__ import annotations

import logging
import os
import pickle
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

logger = logging.getLogger(__name__)


class IsolationMode(StrEnum):
    """Execution isolation strategy for capabilities."""

    IN_PROCESS = "in_process"
    SUBPROCESS = "subprocess"
    CONTAINER = "container"


class TrustLevel(StrEnum):
    """Trust score classification for capability providers."""

    UNTRUSTED = "untrusted"
    VERIFIED = "verified"
    SYSTEM = "system"


@dataclass
class CapabilityPermissions:
    """Explicit permission flags for a capability."""

    allow_filesystem: bool = False
    allow_network: bool = False
    allow_subprocess: bool = False
    allow_db_write: bool = False
    allowed_domains: list[str] = field(default_factory=list)


@dataclass
class CapabilityResourceLimits:
    """Resource constraints for sandboxed capability execution."""

    max_cpu_seconds: float = 5.0
    max_memory_mb: int = 512
    max_api_calls: int = 10
    timeout_seconds: float = 10.0
    strict_resource_limits: bool = False


_FS_TERMS = {
    "file",
    "filepath",
    "filename",
    "fs",
    "disk",
    "write",
    "read",
    "save",
    "load",
    "config",
    "dir",
    "folder",
    "mkdir",
    "rmdir",
    "delete",
    "remove",
    "log",
    "store",
    "export",
    "import",
    "dump",
    "append",
    "storage",
    "cat",
    "touch",
    "cp",
    "mv",
}
_SUBPROCESS_TERMS = {
    "exec",
    "subprocess",
    "shell",
    "python",
    "script",
    "cmd",
    "command",
    "bash",
    "sh",
    "run",
    "process",
    "spawn",
    "terminal",
    "cli",
    "system",
    "popen",
}
_NETWORK_TERMS = {
    "net",
    "http",
    "https",
    "url",
    "fetch",
    "api",
    "download",
    "upload",
    "web",
    "socket",
    "request",
    "remote",
    "curl",
    "dns",
    "ping",
    "scrape",
    "webhook",
    "connect",
    "endpoint",
    "ip",
}
_DB_TERMS = {
    "db",
    "database",
    "sql",
    "table",
    "record",
    "insert",
    "update",
    "upsert",
    "mutate",
    "persist",
    "commit",
    "sqlite",
    "postgres",
    "mysql",
}


def infer_capability_permissions(
    capability_name: str,
    tags: list[str] | None = None,
    params: dict[str, Any] | None = None,
) -> set[str]:
    """Auto-infer required permissions from capability name, tags, and runtime parameters."""
    perms: set[str] = set()
    cap_lower = capability_name.lower().replace("-", "_").replace(".", "_")
    cap_tokens = set(cap_lower.split("_"))

    # Name-based matching (exact token matching to avoid substring false positives e.g. 'io' in 'prediction')
    if any(t in cap_tokens for t in _FS_TERMS):
        perms.add("filesystem")
    if any(t in cap_tokens for t in _SUBPROCESS_TERMS):
        perms.add("subprocess")
    if any(t in cap_tokens for t in _NETWORK_TERMS):
        perms.add("network")
    if any(t in cap_tokens for t in _DB_TERMS):
        perms.add("db_write")

    # Tag-based matching
    if tags:
        for tag in tags:
            tag_lower = tag.lower()
            if tag_lower in ("filesystem", "fs", "io"):
                perms.add("filesystem")
            elif tag_lower in ("subprocess", "shell", "cmd"):
                perms.add("subprocess")
            elif tag_lower in ("network", "net", "web", "api"):
                perms.add("network")
            elif tag_lower in ("db", "database", "sql"):
                perms.add("db_write")

    # Parameter-based matching
    if params:
        for key in params.keys():
            k_lower = key.lower()
            if k_lower in (
                "path",
                "filepath",
                "filename",
                "file",
                "dir",
                "directory",
                "dest",
                "src",
            ):
                perms.add("filesystem")
            elif k_lower in ("url", "endpoint", "host", "domain", "web_url"):
                perms.add("network")
            elif k_lower in ("cmd", "command", "script", "code", "shell_cmd"):
                perms.add("subprocess")
            elif k_lower in ("table", "sql", "db", "database", "query"):
                perms.add("db_write")

    return perms


@dataclass
class SandboxedCapabilityPolicy:
    """Complete security policy bound to a capability provider."""

    capability_name: str
    provider_id: str
    trust_level: TrustLevel = TrustLevel.VERIFIED
    isolation_mode: IsolationMode = IsolationMode.IN_PROCESS
    permissions: CapabilityPermissions = field(default_factory=CapabilityPermissions)
    resource_limits: CapabilityResourceLimits = field(default_factory=CapabilityResourceLimits)
    required_permissions: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        if isinstance(self.required_permissions, (list, tuple)):
            self.required_permissions = set(self.required_permissions)
        if not self.required_permissions and self.trust_level != TrustLevel.SYSTEM:
            self.required_permissions = infer_capability_permissions(self.capability_name)

    def grants(self, permission: str) -> bool:
        """Whether this policy's manifest grants a single permission."""
        allowed = {
            "filesystem": self.permissions.allow_filesystem,
            "network": self.permissions.allow_network,
            "subprocess": self.permissions.allow_subprocess,
            "db_write": self.permissions.allow_db_write,
        }.get(permission, False)
        if not allowed:
            logger.warning("Sandbox violation: %s denied '%s' access", self.provider_id, permission)
        return allowed


class CapabilitySandboxManager:
    """Enforces sandbox policy checks before capability dispatch."""

    def __init__(self) -> None:
        self._policies: dict[str, SandboxedCapabilityPolicy] = {}

    def register_policy(self, policy: SandboxedCapabilityPolicy) -> None:
        """Register a sandbox policy for a provider."""
        key = f"{policy.capability_name}:{policy.provider_id}"
        self._policies[key] = policy

    def get_policy(
        self, capability_name: str, provider_id: str
    ) -> SandboxedCapabilityPolicy | None:
        """Retrieve policy for a capability provider."""
        key = f"{capability_name}:{provider_id}"
        return self._policies.get(key)

    def check_permission(
        self,
        capability_name: str,
        provider_id: str,
        operation: str,
    ) -> bool:
        """Check if an operation is permitted under the provider's sandbox policy."""
        key = f"{capability_name}:{provider_id}"
        policy = self._policies.get(key)
        if policy is None:
            # Default: untrusted, deny dangerous operations
            return operation not in ("filesystem", "network", "subprocess")

        return policy.grants(operation)


class SandboxedExecutor:
    """Executes untrusted capabilities in an isolated child subprocess with POSIX limits (WP6)."""

    def __init__(
        self,
        inner_executor: Any | None = None,
        permissions: CapabilityPermissions | None = None,
        resource_limits: CapabilityResourceLimits | None = None,
    ) -> None:
        self.inner_executor = inner_executor
        self.permissions = permissions or CapabilityPermissions()
        self.resource_limits = resource_limits or CapabilityResourceLimits()

    @property
    def is_available(self) -> bool:
        return self.inner_executor.is_available if self.inner_executor else True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """Execute params in an isolated subprocess with HBLLM_SANDBOX=1 and resource limits."""

        # Only run raw Python code snippets directly when no custom capability executor
        # is bound or the executor explicitly marks `executes_raw_python = True`.
        raw_py_mode = self.inner_executor is None or getattr(
            self.inner_executor, "executes_raw_python", False
        )
        if raw_py_mode and "code" in params and isinstance(params["code"], str):
            val_fn = getattr(self.inner_executor, "validate_params", None)
            if callable(val_fn):
                val_fn(params)
            from hbllm.hcir.kernel.subprocess_sandbox import run_sandboxed_python

            strict_lim = bool(self.resource_limits.strict_resource_limits)
            res = await run_sandboxed_python(
                code=params["code"],
                timeout=self.resource_limits.timeout_seconds,
                max_memory_mb=self.resource_limits.max_memory_mb,
                max_cpu_seconds=max(1, int(self.resource_limits.max_cpu_seconds)),
                allow_filesystem=bool(self.permissions.allow_filesystem),
                allow_subprocess=bool(self.permissions.allow_subprocess),
                disable_network=not self.permissions.allow_network,
                strict_isolation=strict_lim,
                strict_rlimits=strict_lim,
            )
            return {
                "status": res.status,
                "output": res.output,
                "error": res.error,
                "sandboxed": True,
            }

        # Execute inner_executor in an isolated child process; close writer immediately and poll responsively.
        import asyncio
        import multiprocessing
        import pickle

        try:
            payload = pickle.dumps((self.inner_executor, params))
        except Exception as exc:
            raise PermissionError("untrusted capability must be picklable for isolation") from exc

        start_method = "fork" if hasattr(os, "fork") else "spawn"
        ctx: Any = multiprocessing.get_context(start_method)
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(
            target=_sandboxed_child_main,
            args=(child_conn, payload, self.permissions, self.resource_limits),
        )
        orig_mock_torch = os.environ.get("HBLLM_FORCE_MOCK_TORCH")
        os.environ["HBLLM_FORCE_MOCK_TORCH"] = "1"
        try:
            proc.start()
        finally:
            if orig_mock_torch is None:
                os.environ.pop("HBLLM_FORCE_MOCK_TORCH", None)
            else:
                os.environ["HBLLM_FORCE_MOCK_TORCH"] = orig_mock_torch
        try:
            child_conn.close()
        except OSError as exc:
            logger.debug("Sandbox child_conn parent close skipped: %s", exc)
        timeout = self.resource_limits.timeout_seconds or 5.0
        loop = asyncio.get_running_loop()
        try:
            # Enforce the wall-clock timeout at the parent level regardless of
            # RLIMIT availability or executor-thread scheduling delays.
            result = await asyncio.wait_for(
                loop.run_in_executor(None, lambda: _await_child(proc, parent_conn, timeout)),
                timeout=timeout + 5.0,
            )
        except (TimeoutError, asyncio.TimeoutError):
            if proc.is_alive():
                proc.terminate()
                proc.join(1)
                if proc.is_alive():
                    proc.kill()
                    proc.join(1)
            raise TimeoutError(f"sandboxed executor exceeded {timeout}s wall-clock") from None
        finally:
            parent_conn.close()
        kind, *rest = result
        if kind == "ok":
            res = rest[0]
            if isinstance(res, dict):
                res["sandboxed"] = True
            return res
        exc_type, exc_msg = rest
        if exc_type == "TimeoutError":
            raise TimeoutError(f"sandboxed executor exceeded {timeout}s wall-clock")
        if exc_type == "PermissionError":
            raise PermissionError(exc_msg)
        raise RuntimeError(f"sandboxed executor failed ({exc_type}): {exc_msg}")


def _recv_json_ipc(conn: Any, proc: Any) -> tuple:
    """Read a JSON-encoded IPC message from the child without unpickling untrusted objects."""
    import json

    raw = conn.recv_bytes()
    decoded = json.loads(raw.decode("utf-8"))
    if not isinstance(decoded, list) or not decoded:
        return ("err", "RuntimeError", f"invalid sandbox IPC frame from child {proc.exitcode}")
    return tuple(decoded)


def _await_child(proc: Any, conn: Any, timeout: float) -> tuple:
    """Block for the child's reply; terminate on wall-clock timeout."""
    import time

    start_time = time.monotonic()
    while time.monotonic() - start_time < timeout:
        if conn.poll(0.1):
            try:
                res = _recv_json_ipc(conn, proc)
            except (EOFError, OSError, ValueError):
                res = ("err", "RuntimeError", f"child exited {proc.exitcode} without result")
            remaining = max(1.0, timeout - (time.monotonic() - start_time))
            proc.join(remaining)
            if proc.is_alive():
                proc.terminate()
                proc.join(1)
                if proc.is_alive():
                    proc.kill()
                    proc.join(1)
            return res
        if not proc.is_alive():
            # Child exited without data on pipe
            try:
                if conn.poll(0.01):
                    return _recv_json_ipc(conn, proc)
            except (EOFError, OSError, ValueError) as exc:
                logger.debug("Sandbox pipe drain after child exit: %s", exc)
            return ("err", "RuntimeError", f"child exited with code {proc.exitcode} without result")

    if proc.is_alive():
        proc.terminate()
        proc.join(1)
        if proc.is_alive():
            proc.kill()
            proc.join(1)
    return ("err", "TimeoutError", "")


def _current_process_virtual_bytes() -> int:
    """Read current Linux/proc virtual address space (bytes) before applying RLIMIT_AS."""
    try:
        with open("/proc/self/statm", encoding="utf-8") as fh:
            pages = int(fh.read().split()[0])
        return max(0, pages * os.sysconf("SC_PAGE_SIZE"))
    except (OSError, ValueError, IndexError, AttributeError):
        return 0


def _compute_rlimit_as_bytes(
    max_memory_mb: int,
    *,
    virtual_bytes: int,
    cur_hard: int,
    rlim_infinity: int,
) -> int:
    """Grant *max_memory_mb* headroom above inherited forked mappings, bounded by *cur_hard*."""
    headroom = max(1, int(max_memory_mb)) * 1024 * 1024
    target = max(0, int(virtual_bytes)) + headroom
    if cur_hard != rlim_infinity:
        target = min(target, cur_hard)
    return target


def _sandboxed_child_main(
    conn: Any,
    payload: bytes,
    permissions: CapabilityPermissions,
    resource_limits: CapabilityResourceLimits,
) -> None:
    """Spawn-child entry: install isolation, run the executor, reply on the pipe."""
    import asyncio
    import json
    import os
    import resource
    import shutil
    import sys
    import tempfile

    workdir = tempfile.mkdtemp()
    os.chdir(workdir)
    workdir = os.path.realpath(workdir)  # /var -> /private/var on macOS
    os.environ["HBLLM_SANDBOX"] = "1"

    # Scrub inherited secrets/credentials from the child environment.
    _secret_markers = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
    for env_name in list(os.environ):
        if any(marker in env_name.upper() for marker in _secret_markers):
            os.environ.pop(env_name, None)

    try:
        try:
            cpu = max(1, int(resource_limits.max_cpu_seconds))
            _, cur_cpu_hard = resource.getrlimit(resource.RLIMIT_CPU)
            if cur_cpu_hard != resource.RLIM_INFINITY:
                cpu_target = min(cpu, cur_cpu_hard)
                cpu_hard = cur_cpu_hard
            else:
                cpu_target = cpu
                cpu_hard = cpu
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_target, cpu_hard))
        except (ValueError, OSError, AttributeError) as exc:
            if resource_limits.strict_resource_limits or sys.platform != "win32":
                raise PermissionError(f"sandbox failed to enforce RLIMIT_CPU: {exc}") from exc
            logger.warning("Sandbox RLIMIT_CPU unavailable on %s: %s", sys.platform, exc)

        try:
            target = _compute_rlimit_as_bytes(
                resource_limits.max_memory_mb,
                virtual_bytes=_current_process_virtual_bytes(),
                cur_hard=resource.getrlimit(resource.RLIMIT_AS)[1],
                rlim_infinity=resource.RLIM_INFINITY,
            )
            resource.setrlimit(resource.RLIMIT_AS, (target, target))
        except (ValueError, OSError, AttributeError) as exc:
            # macOS kernels reject RLIMIT_AS updates below inherited dyld mappings;
            # fail closed in strict mode or on Linux where RLIMIT_AS is mandatory.
            if resource_limits.strict_resource_limits or sys.platform.startswith("linux"):
                raise PermissionError(f"sandbox failed to enforce RLIMIT_AS: {exc}") from exc
            logger.warning("Sandbox RLIMIT_AS unavailable on %s: %s", sys.platform, exc)

        allow_net = permissions.allow_network
        allow_sub = permissions.allow_subprocess
        allow_fs = permissions.allow_filesystem

        def _allowed_read_prefixes() -> tuple[str, ...]:
            import site

            roots = {
                workdir,
                "/dev",
                os.path.realpath(sys.prefix),
                os.path.realpath(sys.base_prefix),
            }
            try:
                for p in site.getsitepackages():
                    roots.add(os.path.realpath(p))
            except (AttributeError, OSError):
                pass
            try:
                import hbllm

                roots.add(os.path.realpath(os.path.dirname(hbllm.__file__)))
            except (ImportError, AttributeError, OSError):
                pass
            return tuple(roots)

        read_roots = _allowed_read_prefixes() if not allow_fs else ()

        def _within_prefix(path_str: str, prefix: str) -> bool:
            return path_str == prefix or path_str.startswith(prefix.rstrip(os.sep) + os.sep)

        def _audit(event: str, args: tuple) -> None:
            if event == "import":
                module_name = str(args[0]).split(".", 1)[0] if args else ""
                if module_name in {"ctypes", "_ctypes", "cffi"}:
                    raise PermissionError(f"sandbox denied FFI import: {module_name}")
            if not allow_net and event in {
                "socket.connect",
                "socket.connect_ex",
                "socket.bind",
                "socket.getaddrinfo",
                "socket.sendto",
                "socket.sendmsg",
            }:
                raise PermissionError(f"sandbox denied network operation: {event}")
            if not allow_sub and event.split("(", 1)[0] in {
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
            }:
                raise PermissionError(f"sandbox denied subprocess operation: {event}")
            if not allow_fs:
                if event == "open":
                    path = args[0]
                    if isinstance(path, int):
                        raise PermissionError(f"sandbox denied raw file-descriptor open({path})")
                    mode = args[1] if len(args) > 1 else "r"
                    flags = args[2] if len(args) > 2 else 0
                    resolved = os.path.realpath(os.fsdecode(path))
                    write_flags = (
                        getattr(os, "O_WRONLY", 1)
                        | getattr(os, "O_RDWR", 2)
                        | getattr(os, "O_CREAT", 64)
                        | getattr(os, "O_TRUNC", 512)
                        | getattr(os, "O_APPEND", 1024)
                    )
                    is_write = (
                        isinstance(mode, str) and any(m in mode for m in ("w", "a", "x", "+"))
                    ) or (mode is None and isinstance(flags, int) and bool(flags & write_flags))
                    if is_write:
                        if not _within_prefix(resolved, workdir):
                            raise PermissionError(f"sandbox denied filesystem write: {path}")
                    elif not any(_within_prefix(resolved, r) for r in read_roots):
                        raise PermissionError(f"sandbox denied filesystem read: {path}")
                elif event in {"os.unlink", "os.remove", "os.rmdir", "os.mkdir", "os.chmod"}:
                    resolved = os.path.realpath(str(args[0])) if args else ""
                    if not _within_prefix(resolved, workdir):
                        raise PermissionError(
                            f"sandbox denied filesystem mutation ({event}): {args}"
                        )
                elif event in {"os.rename", "os.symlink", "os.link"}:
                    for p in args[:2]:
                        resolved = os.path.realpath(str(p))
                        if not _within_prefix(resolved, workdir):
                            raise PermissionError(
                                f"sandbox denied filesystem operation ({event}): {p}"
                            )

        sys.addaudithook(_audit)

        executor, params = pickle.loads(payload)  # noqa: S301 # nosec B301
        result = asyncio.run(executor.execute(params))
        conn.send_bytes(json.dumps(["ok", result], default=str).encode("utf-8"))
    except BaseException as exc:  # relay the failure to the parent
        try:
            conn.send_bytes(
                json.dumps(["err", type(exc).__name__, str(exc)], default=str).encode("utf-8")
            )
        except OSError as send_exc:
            logger.debug("Sandbox child error relay failed: %s", send_exc)
    finally:
        conn.close()
        shutil.rmtree(workdir, ignore_errors=True)
