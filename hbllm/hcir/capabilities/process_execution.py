"""Kernel-governed sandboxed workspace write & language-agnostic execution tools.

Implements Layer-0 allowed ``tool.sandboxed.*`` capabilities:
- ``tool.sandboxed.write_file``: Atomic file write jailed to a server-configured sandbox root.
- ``tool.sandboxed.exec_process``: Language-independent OS subprocess runner backed by
  ``run_sandboxed_command`` (zero shell interpolation, POSIX rlimits, stripped env, network deny).
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hbllm.hcir.capabilities.tool_capabilities import _resolve_sandboxed_path
from hbllm.hcir.graph import ConceptNode
from hbllm.hcir.kernel.capability_resolver import (
    CapabilityImplementation,
    CapabilityResolver,
)
from hbllm.hcir.kernel.capability_sandboxing import (
    CapabilityPermissions,
    CapabilityResourceLimits,
    CapabilitySandboxManager,
    IsolationMode,
    SandboxedCapabilityPolicy,
    TrustLevel,
)
from hbllm.hcir.kernel.subprocess_sandbox import run_sandboxed_command
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope

logger = logging.getLogger(__name__)

SANDBOXED_WORKSPACE_CAPABILITIES: tuple[str, ...] = (
    "tool.sandboxed.write_file",
    "tool.sandboxed.exec_process",
)

_DISALLOWED_SHELL_BINS: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "csh",
        "tcsh",
        "fish",
        "cmd",
        "cmd.exe",
        "powershell",
        "pwsh",
    }
)


class SandboxedProcessToolExecutor:
    """Governed sandbox executor for ``tool.sandboxed.write_file`` and ``tool.sandboxed.exec_process``."""

    def __init__(
        self,
        default_capability: str,
        *,
        root_dir: Path | str,
        workspace: Any | None = None,
        allow_write: bool = True,
        allow_exec: bool = True,
        allowed_executables: Sequence[str] | None = None,
        max_write_bytes: int = 2 * 1024 * 1024,
        default_timeout: float = 15.0,
        max_memory_mb: int = 512,
    ) -> None:
        self._default_capability = default_capability
        self._root_dir = Path(root_dir).resolve()
        self._workspace = workspace
        self._allow_write = allow_write
        self._allow_exec = allow_exec
        self._allowed_executables: frozenset[str] | None = (
            frozenset(Path(str(e)).name for e in allowed_executables if str(e).strip())
            if allowed_executables is not None
            else None
        )
        self._max_write_bytes = max(1024, int(max_write_bytes))
        self._default_timeout = max(0.5, float(default_timeout))
        self._max_memory_mb = max(64, int(max_memory_mb))

    @property
    def is_available(self) -> bool:
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        requested = params.get("capability")
        if requested is not None and str(requested) != self._default_capability:
            return {
                "ok": False,
                "error": (
                    f"Capability mismatch: executor bound to '{self._default_capability}', "
                    f"got '{requested}'"
                ),
            }
        # Server-configured sandbox root only: ignore any caller-supplied root_dir override.
        if self._default_capability == "tool.sandboxed.write_file":
            return self._exec_write_file(params)
        if self._default_capability == "tool.sandboxed.exec_process":
            return await self._exec_process(params)
        return {"ok": False, "error": f"Unknown sandboxed capability: {self._default_capability}"}

    def _exec_write_file(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self._allow_write:
            return {"ok": False, "error": "Workspace write permission disabled on this executor"}
        raw_path = str(params.get("path", "")).strip()
        if not raw_path:
            return {"ok": False, "error": "tool.sandboxed.write_file requires 'path'"}
        content_obj = params.get("content")
        if content_obj is None:
            return {"ok": False, "error": "tool.sandboxed.write_file requires 'content'"}
        content_bytes = str(content_obj).encode("utf-8", errors="replace")
        if len(content_bytes) > self._max_write_bytes:
            return {
                "ok": False,
                "error": f"Content exceeds max_write_bytes ({len(content_bytes)} > {self._max_write_bytes})",
            }
        try:
            target = _resolve_sandboxed_path(self._root_dir, raw_path)
            rel_parts = target.relative_to(self._root_dir).parts
            if not rel_parts or ".git" in rel_parts:
                return {"ok": False, "error": f"Protected path rejected: {raw_path!r}"}
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".hbllm_w_", dir=str(target.parent))
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(content_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_name, target)
            except BaseException:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise
            digest = hashlib.sha256(content_bytes).hexdigest()
            rel_str = str(target.relative_to(self._root_dir))
            self._record_write_provenance(
                rel_path=rel_str,
                byte_len=len(content_bytes),
                sha256=digest,
                tenant_id=str(params.get("tenant_id") or "default"),
            )
            return {
                "ok": True,
                "path": rel_str,
                "bytes": len(content_bytes),
                "sha256": digest,
                "sandboxed": True,
            }
        except PermissionError as exc:
            return {"ok": False, "error": str(exc)}
        except OSError as exc:
            return {"ok": False, "error": f"I/O write failed: {exc}"}

    def _record_write_provenance(
        self, *, rel_path: str, byte_len: int, sha256: str, tenant_id: str
    ) -> None:
        if self._workspace is None or not hasattr(self._workspace, "commit_operations"):
            return
        node_id = f"artifact_file::{tenant_id}::{sha256[:16]}"
        node = ConceptNode(
            id=node_id,
            label=f"ArtifactFile:{rel_path}",
            definition=f"Sandboxed workspace artifact '{rel_path}' ({byte_len} bytes)",
            domain="workspace_artifact",
            scope=Scope(tenant_id=tenant_id),
            provenance=Provenance(
                created_by="tool.sandboxed.write_file",
                source_type="observed",
                reason="Sandboxed artifact write",
            ),
            properties={
                "path": rel_path,
                "bytes": byte_len,
                "sha256": sha256,
                "written_at": time.time(),
            },
        )
        try:
            self._workspace.commit_operations(
                [
                    TransactionOperation(
                        op=TransactionOp.UPSERT_NODE,
                        node_id=node.id,
                        node_data=node.model_dump(),
                    )
                ],
                author="tool.sandboxed.write_file",
                tenant_id=tenant_id,
            )
        except Exception as exc:
            logger.debug("Skipped optional workspace provenance commit: %s", exc)

    async def _exec_process(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self._allow_exec:
            return {"ok": False, "error": "Process execution permission disabled on this executor"}
        raw_argv = params.get("argv")
        if not isinstance(raw_argv, Sequence) or isinstance(raw_argv, (str, bytes)) or not raw_argv:
            return {
                "ok": False,
                "error": "tool.sandboxed.exec_process requires non-empty sequence 'argv'",
            }
        argv = [str(item) for item in raw_argv]
        exe_name = Path(argv[0]).name.lower()
        if self._allowed_executables is not None:
            if exe_name not in self._allowed_executables:
                return {
                    "ok": False,
                    "error": f"Executable {argv[0]!r} not in allowed_executables",
                }
        elif exe_name in _DISALLOWED_SHELL_BINS:
            return {
                "ok": False,
                "error": f"Interactive shell interpreter {exe_name!r} rejected; pass direct runtime argv",
            }

        raw_cwd = str(params.get("cwd", "."))
        try:
            target_cwd = _resolve_sandboxed_path(self._root_dir, raw_cwd)
            if not target_cwd.is_dir():
                return {"ok": False, "error": f"Working directory not found: {raw_cwd}"}
        except PermissionError as exc:
            return {"ok": False, "error": str(exc)}

        timeout = max(0.5, min(float(params.get("timeout", self._default_timeout)), 60.0))
        max_cpu = max(1, min(int(params.get("max_cpu_seconds", int(timeout))), 60))
        max_mem = max(64, min(int(params.get("max_memory_mb", self._max_memory_mb)), 2048))

        try:
            sb_res = await run_sandboxed_command(
                argv,
                cwd=target_cwd,
                timeout=timeout,
                max_memory_mb=max_mem,
                max_cpu_seconds=max_cpu,
                allow_network=False,
            )
        except FileNotFoundError as exc:
            return {"ok": False, "error": str(exc), "exit_code": -1, "sandboxed": True}
        except OSError as exc:
            return {"ok": False, "error": f"Process launch failed: {exc}", "exit_code": -1}

        return {
            "ok": sb_res.success,
            "exit_code": sb_res.exit_code,
            "stdout": sb_res.stdout,
            "stderr": sb_res.stderr,
            "timed_out": sb_res.timed_out,
            "killed_by_limit": sb_res.killed_by_limit,
            "sandboxed": True,
        }


def register_sandboxed_process_tools(
    resolver: CapabilityResolver,
    sandbox_manager: CapabilitySandboxManager,
    *,
    root_dir: Path | str,
    workspace: Any | None = None,
    allow_write: bool = True,
    allow_exec: bool = True,
    allowed_executables: Sequence[str] | None = None,
) -> None:
    """Register ``tool.sandboxed.write_file`` and ``tool.sandboxed.exec_process`` with sandbox policies."""
    for cap in SANDBOXED_WORKSPACE_CAPABILITIES:
        needs_sub = cap == "tool.sandboxed.exec_process"
        if cap == "tool.sandboxed.write_file" and not allow_write:
            continue
        if cap == "tool.sandboxed.exec_process" and not allow_exec:
            continue
        pid = f"kernel_{cap}"
        req_perms = {"filesystem", "subprocess"} if needs_sub else {"filesystem"}
        executor = SandboxedProcessToolExecutor(
            cap,
            root_dir=root_dir,
            workspace=workspace,
            allow_write=allow_write,
            allow_exec=allow_exec,
            allowed_executables=allowed_executables,
        )
        sandbox_manager.register_policy(
            SandboxedCapabilityPolicy(
                capability_name=cap,
                provider_id=pid,
                trust_level=TrustLevel.VERIFIED,
                isolation_mode=IsolationMode.SUBPROCESS if needs_sub else IsolationMode.IN_PROCESS,
                permissions=CapabilityPermissions(
                    allow_filesystem=True,
                    allow_network=False,
                    allow_subprocess=needs_sub,
                    allow_db_write=False,
                ),
                resource_limits=CapabilityResourceLimits(
                    timeout_seconds=30.0, max_cpu_seconds=30.0
                ),
                required_permissions=req_perms,
            )
        )
        resolver.register(
            CapabilityImplementation(
                capability_name=cap,
                implementation_id=pid,
                executor=executor,
                priority=10,
                description=f"Governed sandboxed workspace capability: {cap}",
                tags=["safe", "sandboxed", "process"],
                required_permissions=req_perms,
            )
        )


__all__ = [
    "SANDBOXED_WORKSPACE_CAPABILITIES",
    "SandboxedProcessToolExecutor",
    "register_sandboxed_process_tools",
]
