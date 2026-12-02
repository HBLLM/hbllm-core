"""
Compiler Verification Plugin — Deterministic Execution Verification

Runs external compilers, linters, or test suites (e.g., pytest, cargo check,
tsc, mypy) on workspace files without using shell=True, enforcing PermissionEngine
authorization, workspace path confinement, and subprocess kill-on-timeout.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shlex
import sys
import tempfile
from collections.abc import Coroutine, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, TypeVar

from hbllm.hcir.kernel.capability_sandboxing import (
    CapabilityPermissions,
    CapabilityResourceLimits,
    CapabilitySandboxManager,
    IsolationMode,
    SandboxedCapabilityPolicy,
    TrustLevel,
)
from hbllm.hcir.kernel.subprocess_sandbox import run_sandboxed_command
from hbllm.hcir.planning.contract_registry import ContractKind, ContractViolation
from hbllm.hcir.planning.output_compiler import ArtifactFormat, ArtifactUnitSpec, SynthesisContext
from hbllm.network.messages import Message, MessageType
from hbllm.plugin.sdk import HBLLMPlugin, subscribe

logger = logging.getLogger(__name__)

# Default file extension to compile/test commands
DEFAULT_COMMANDS: dict[str, str] = {
    ".py": "venv/bin/pytest {filepath} -q --tb=short",
    ".rs": "cargo test",
    ".js": "npm test",
    ".ts": "npm test",
    ".go": "go test ./...",
    ".c": "make",
    ".cpp": "make",
}

_FORBIDDEN_SHELL_CHARS = frozenset(
    {";", "&", "|", "$", "`", "<", ">", "(", ")", "\n", "\r", "\x00"}
)


class CompilerVerification(HBLLMPlugin):
    """Subscribes to ``workspace.compile.verify`` requests and executes local compilers/tests."""

    def __init__(
        self,
        node_id: str = "compiler_verification",
        workspace_dir: str | None = None,
        config_path: str | None = None,
        permission_engine: Any | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(
            node_id=node_id,
            capabilities=["workspace_compile_verify"],
        )
        self.workspace_dir = str(Path(workspace_dir or os.getcwd()).resolve())
        self.commands = DEFAULT_COMMANDS.copy()
        self.permission_engine = permission_engine
        self.timeout_seconds = timeout_seconds
        self._sandbox_manager = CapabilitySandboxManager()
        self._sandbox_manager.register_policy(
            SandboxedCapabilityPolicy(
                capability_name="workspace_compile_verify",
                provider_id=self.node_id,
                trust_level=TrustLevel.VERIFIED,
                isolation_mode=IsolationMode.SUBPROCESS,
                permissions=CapabilityPermissions(
                    allow_filesystem=True,
                    allow_network=False,
                    allow_subprocess=True,
                    allow_db_write=False,
                ),
                resource_limits=CapabilityResourceLimits(
                    max_cpu_seconds=max(1.0, float(timeout_seconds)),
                    timeout_seconds=max(1.0, float(timeout_seconds)),
                ),
                required_permissions={"subprocess", "filesystem"},
            )
        )

        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, encoding="utf-8") as f:
                    custom_cmds = json.load(f)
                    self.commands.update(custom_cmds)
            except Exception as e:
                logger.warning("Failed to load compiler commands config: %s", e)

    async def on_start(self) -> None:
        await super().on_start()
        logger.info("CompilerVerification plugin started (workspace=%s)", self.workspace_dir)

    async def on_stop(self) -> None:
        await super().on_stop()
        logger.info("CompilerVerification plugin stopped")

    def _confine_filepath(self, raw_filepath: str) -> tuple[str | None, str | None]:
        """Validate *raw_filepath* has no shell metacharacters and stays within workspace_dir."""
        if not raw_filepath or not isinstance(raw_filepath, str):
            return None, "Invalid 'filepath' in verification request."
        if any(ch in _FORBIDDEN_SHELL_CHARS for ch in raw_filepath):
            return None, "Forbidden characters in 'filepath'."
        ws_root = Path(self.workspace_dir).resolve()
        candidate = (ws_root / raw_filepath).resolve()
        if not candidate.is_relative_to(ws_root):
            return None, f"Path '{raw_filepath}' escapes workspace directory."
        return str(candidate.relative_to(ws_root)), None

    @subscribe("workspace.compile.verify")
    async def on_verify(self, message: Message) -> Message:
        """Run compilation/test checks for a confined workspace file."""
        # 0. Fail closed unless PermissionEngine authorizes subprocess execution
        if self.permission_engine is None:
            return message.create_error(
                "CompilerVerification denied: no PermissionEngine attached."
            )
        if not await self.permission_engine.check(self.node_id, "subprocess"):
            return message.create_error(
                f"CompilerVerification denied: permission 'subprocess' not granted for '{self.node_id}'."
            )

        if message.payload.get("command"):
            return message.create_error(
                "Arbitrary 'command' overrides are disabled for security; configure extension commands instead."
            )

        filepath = message.payload.get("filepath", "")
        if not filepath:
            return message.create_error("Missing 'filepath' in verification request.")

        safe_relpath, path_err = self._confine_filepath(str(filepath))
        if path_err or safe_relpath is None:
            return message.create_error(path_err or "Invalid filepath.")

        ext = os.path.splitext(safe_relpath)[1].lower()
        cmd_template = self.commands.get(ext)
        if not cmd_template:
            return message.create_error(f"No compiler command registered for extension '{ext}'")
        if any(ch in _FORBIDDEN_SHELL_CHARS for ch in cmd_template):
            return message.create_error(
                "Configured command template contains forbidden characters."
            )

        try:
            tokens = shlex.split(cmd_template)
        except ValueError as exc:
            return message.create_error(f"Invalid command template: {exc}")
        if not tokens:
            return message.create_error("Empty compiler command template.")

        argv = [
            safe_relpath if tok == "{filepath}" else tok.replace("{filepath}", safe_relpath)
            for tok in tokens
        ]

        if not (
            self._sandbox_manager.check_permission(
                "workspace_compile_verify", self.node_id, "subprocess"
            )
            and self._sandbox_manager.check_permission(
                "workspace_compile_verify", self.node_id, "filesystem"
            )
        ):
            return message.create_error(
                f"CompilerVerification denied by CapabilitySandboxManager for '{self.node_id}'."
            )

        logger.info("CompilerVerification running argv via kernel sandbox: %s", argv)
        try:
            sb_result = await run_sandboxed_command(
                argv,
                cwd=self.workspace_dir,
                timeout=self.timeout_seconds,
                allow_network=False,
            )
            if sb_result.timed_out:
                return message.create_error(
                    f"Verification timed out after {self.timeout_seconds:.1f}s"
                )

            exit_code = sb_result.exit_code
            out_str = sb_result.stdout
            err_str = sb_result.stderr

            status = "SUCCESS" if exit_code == 0 else "FAILURE"
            output_msg = out_str or err_str

            if status == "FAILURE":
                logger.warning("Verification failed. Publishing failure thought to blackboard.")
                thought_msg = Message(
                    type=MessageType.EVENT,
                    source_node_id=self.node_id,
                    tenant_id=message.tenant_id,
                    session_id=message.session_id,
                    topic="workspace.thought",
                    payload={
                        "type": "simulation_result",
                        "confidence": 1.0,
                        "prediction": "FAILURE",
                        "content": f"Compiler/Test failed under command: '{' '.join(argv)}'. Output:\n{output_msg}",
                    },
                    correlation_id=message.correlation_id or message.id,
                )
                await self.bus.publish("workspace.thought", thought_msg)

            return message.create_response(
                {
                    "status": status,
                    "exit_code": exit_code,
                    "output": out_str,
                    "error": err_str,
                }
            )

        except Exception as e:
            logger.exception("Verification process error")
            return message.create_error(f"Verification process failed: {e}")


_T = TypeVar("_T")


def _run_coro_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Execute *coro* synchronously even when invoked inside an active event loop thread."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class CompilerUnitVerifier:
    """``UnitVerifier`` adapter bridging ``OutputCompiler`` (P3) to Tier-2 sandboxed compiler/test verification."""

    def __init__(
        self,
        *,
        enable_sandbox_checks: bool = False,
        extra_commands: Mapping[ArtifactFormat, Sequence[str]] | None = None,
        timeout_seconds: float = 15.0,
        provider_id: str = "compiler_unit_verifier",
    ) -> None:
        self.enable_sandbox_checks = bool(enable_sandbox_checks)
        self.extra_commands: dict[ArtifactFormat, tuple[str, ...]] = {
            fmt: tuple(cmd) for fmt, cmd in (extra_commands or {}).items()
        }
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.provider_id = provider_id
        self.sandbox_runs = 0
        self._sandbox_manager = CapabilitySandboxManager()
        self._sandbox_manager.register_policy(
            SandboxedCapabilityPolicy(
                capability_name="unit_compile_verify",
                provider_id=self.provider_id,
                trust_level=TrustLevel.VERIFIED,
                isolation_mode=IsolationMode.SUBPROCESS,
                permissions=CapabilityPermissions(
                    allow_filesystem=True,
                    allow_network=False,
                    allow_subprocess=True,
                    allow_db_write=False,
                ),
                resource_limits=CapabilityResourceLimits(
                    max_cpu_seconds=self.timeout_seconds,
                    timeout_seconds=self.timeout_seconds,
                ),
                required_permissions={"subprocess", "filesystem"},
            )
        )

    def _run_sandboxed_unit_commands(
        self,
        unit: ArtifactUnitSpec,
        content: str,
    ) -> list[ContractViolation]:
        if not (
            self._sandbox_manager.check_permission(
                "unit_compile_verify", self.provider_id, "subprocess"
            )
            and self._sandbox_manager.check_permission(
                "unit_compile_verify", self.provider_id, "filesystem"
            )
        ):
            return [
                ContractViolation(
                    contract_id="compiler_unit_verifier:sandbox_denied",
                    kind=ContractKind.FORMAT,
                    unit_id=unit.unit_id,
                    severity="HARD",
                    reason="CapabilitySandboxManager denied sandboxed verification.",
                    repair_hint="Ensure subprocess & filesystem policy permissions are granted.",
                )
            ]

        ext_map = {
            ArtifactFormat.PYTHON: ".py",
            ArtifactFormat.JSON: ".json",
            ArtifactFormat.MARKDOWN: ".md",
            ArtifactFormat.HTML: ".html",
            ArtifactFormat.TEXT: ".txt",
        }
        raw_name = Path(unit.file_path).name if unit.file_path else ""
        if not raw_name or any(ch in _FORBIDDEN_SHELL_CHARS for ch in raw_name):
            raw_name = f"{unit.unit_id}{ext_map.get(unit.artifact_format, '.txt')}"

        cmds: list[tuple[str, ...]] = []
        if unit.artifact_format == ArtifactFormat.PYTHON and self.enable_sandbox_checks:
            cmds.append((sys.executable, "-m", "py_compile", "{filepath}"))
        if unit.artifact_format in self.extra_commands:
            cmds.append(self.extra_commands[unit.artifact_format])
        if not cmds:
            return []

        violations: list[ContractViolation] = []
        with tempfile.TemporaryDirectory(prefix="hbllm_unit_verify_") as tmp_dir:
            tmp_root = Path(tmp_dir).resolve()
            target_file = (tmp_root / raw_name).resolve()
            if not target_file.is_relative_to(tmp_root):
                return [
                    ContractViolation(
                        contract_id="compiler_unit_verifier:path_escape",
                        kind=ContractKind.FORMAT,
                        unit_id=unit.unit_id,
                        severity="HARD",
                        reason=f"Confined path check failed for {raw_name!r}",
                        repair_hint="Use a safe basename within the verification directory.",
                    )
                ]
            target_file.write_text(content, encoding="utf-8")
            rel = str(target_file.relative_to(tmp_root))
            for idx, tmpl in enumerate(cmds):
                argv = [
                    rel if tok == "{filepath}" else tok.replace("{filepath}", rel) for tok in tmpl
                ]
                self.sandbox_runs += 1
                try:
                    sb = _run_coro_sync(
                        run_sandboxed_command(
                            argv,
                            cwd=tmp_root,
                            timeout=self.timeout_seconds,
                            allow_network=False,
                        )
                    )
                except FileNotFoundError as exc:
                    violations.append(
                        ContractViolation(
                            contract_id=f"compiler_unit_verifier:tool_missing:{idx}",
                            kind=ContractKind.FORMAT,
                            unit_id=unit.unit_id,
                            severity="SOFT",
                            reason=f"Optional external verifier executable missing: {exc}",
                            repair_hint="Install configured linter/test tool or omit extra command.",
                        )
                    )
                    continue
                if sb.timed_out or not sb.success:
                    diag = (sb.stderr or sb.stdout or f"exit_code={sb.exit_code}")[:400]
                    violations.append(
                        ContractViolation(
                            contract_id=f"compiler_unit_verifier:sandbox_exec:{idx}",
                            kind=ContractKind.FORMAT,
                            unit_id=unit.unit_id,
                            severity="HARD",
                            reason=f"Sandboxed verification failed ({' '.join(argv)}): {diag}",
                            repair_hint=f"Fix errors reported by '{argv[0]}': {diag}",
                        )
                    )
        return violations

    def verify(
        self,
        unit: ArtifactUnitSpec,
        content: str,
        context: SynthesisContext,
    ) -> list[ContractViolation]:
        violations: list[ContractViolation] = []
        if unit.artifact_format == ArtifactFormat.PYTHON:
            try:
                compile(content, unit.file_path or f"{unit.unit_id}.py", "exec")
            except SyntaxError as exc:
                violations.append(
                    ContractViolation(
                        contract_id="compiler_unit_verifier:python_compile",
                        kind=ContractKind.FORMAT,
                        unit_id=unit.unit_id,
                        severity="HARD",
                        reason=f"Python compile check failed line {exc.lineno}: {exc.msg}",
                        repair_hint="Fix Python syntax/compilation error so compile() succeeds.",
                    )
                )
        elif unit.artifact_format == ArtifactFormat.JSON:
            try:
                json.loads(content)
            except json.JSONDecodeError as exc:
                violations.append(
                    ContractViolation(
                        contract_id="compiler_unit_verifier:json_parse",
                        kind=ContractKind.FORMAT,
                        unit_id=unit.unit_id,
                        severity="HARD",
                        reason=f"JSON parse failed line {exc.lineno}: {exc.msg}",
                        repair_hint="Emit syntactically valid JSON.",
                    )
                )

        if (self.enable_sandbox_checks or unit.artifact_format in self.extra_commands) and not any(
            v.severity == "HARD" for v in violations
        ):
            violations.extend(self._run_sandboxed_unit_commands(unit, content))
        return violations
