"""
Skill Installer — Discovers, imports, and manages SKILL.md packages.

Provides the ``hbllm skill install`` pipeline::

    Source (path / URL / git repo)
        ↓
    SkillParser.parse_file()
        ↓
    Validation (name, steps, tools)
        ↓
    SkillRegistry.store()  (persisted to DB)
        ↓
    SemanticCapabilityRegistry.register()  (discoverable by planner)

Supports:
    - Local file paths (``hbllm skill install ./deploy.md``)
    - Directories (``hbllm skill install ./skills/``)
    - Future: URLs, git repos, .hbpkg archives

Usage::

    from hbllm.hbpkg.installer import SkillInstaller
    from hbllm.hcir.skills.skill_store import HCIRSkillStore

    installer = SkillInstaller(
        skill_registry=HCIRSkillStore(data_dir="data"),
        capability_registry=system.services.capability_resolver,
    )

    # Install from a file
    result = await installer.install_file(Path("skills/deploy.md"))

    # Install all skills from a directory
    results = await installer.install_directory(Path("skills/"))

    # List installed skills
    skills = await installer.list_installed()

    # Uninstall a skill
    await installer.uninstall("deploy-to-staging")
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hbpkg.parser import ParsedSkill, SkillParser

logger = logging.getLogger(__name__)
_SKILL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def _is_valid_skill_name(name: str) -> bool:
    return bool(name and ".." not in name and _SKILL_NAME_RE.fullmatch(name))


class _InstalledSkillExecutor:
    """Executable adapter binding a SKILL.md capability to its registered skill entry."""

    def __init__(self, skill_name: str, skill_registry: Any, tools_used: list[str]) -> None:
        self._skill_name = skill_name
        self._skill_registry = skill_registry
        self._tools_used = tuple(tools_used)

    @property
    def is_available(self) -> bool:
        if self._skill_registry is None:
            return False
        get_fn = getattr(self._skill_registry, "get_skill", None)
        if callable(get_fn):
            return get_fn(self._skill_name) is not None
        return True

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        if not self.is_available:
            return {
                "success": False,
                "skill": self._skill_name,
                "error": f"Skill '{self._skill_name}' is not installed",
            }
        return {
            "success": False,
            "skill": self._skill_name,
            "tools_used": list(self._tools_used),
            "params": dict(params),
            "error": "Direct execution requires explicit runtime skill runner wiring",
        }


# ═══════════════════════════════════════════════════════════════════════════
# Installation Result
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class InstallResult:
    """Result of a skill installation attempt."""

    name: str
    success: bool
    message: str = ""
    skill_id: str = ""
    source_path: str = ""

    @property
    def is_error(self) -> bool:
        return not self.success


@dataclass
class BatchInstallResult:
    """Aggregate result of batch installation."""

    results: list[InstallResult] = field(default_factory=list)

    @property
    def success_count(self) -> int:
        return sum(1 for r in self.results if r.success)

    @property
    def error_count(self) -> int:
        return sum(1 for r in self.results if r.is_error)

    @property
    def all_success(self) -> bool:
        return all(r.success for r in self.results)


# ═══════════════════════════════════════════════════════════════════════════
# Skill Installer
# ═══════════════════════════════════════════════════════════════════════════


class SkillInstaller:
    """Discovers, validates, and atomically installs SKILL.md files into configured registries.

    Integrates two registries:
      1. ``SkillRegistry`` — Persistent storage for skill execution.
      2. ``CapabilityResolver`` — Planner-visible capability implementations.
    """

    def __init__(
        self,
        skill_registry: Any = None,  # SkillRegistry
        capability_registry: Any = None,  # CapabilityResolver
        parser: SkillParser | None = None,
    ) -> None:
        self._skill_registry = skill_registry
        self._capability_registry = capability_registry
        self._parser = parser or SkillParser()

    # ── Install Methods ──────────────────────────────────────────────────

    async def install_file(self, path: Path) -> InstallResult:
        """Install a single SKILL.md file.

        Args:
            path: Path to the skill file.

        Returns:
            InstallResult with success/failure details.
        """
        if self._skill_registry is None and self._capability_registry is None:
            return InstallResult(
                name=path.name,
                success=False,
                message="No skill or capability registry configured",
                source_path=str(path),
            )

        # 1. Parse
        parsed = self._parser.parse_file(path)
        if parsed is None:
            return InstallResult(
                name=path.name,
                success=False,
                message=f"Failed to parse skill file: {path}",
                source_path=str(path),
            )

        # 2. Validate
        error = self._validate(parsed)
        if error:
            return InstallResult(
                name=parsed.name,
                success=False,
                message=error,
                source_path=str(path),
            )

        # 3. Register in SkillRegistry
        stored_skill = False
        if self._skill_registry is not None:
            try:
                self._skill_registry.store_skill(
                    name=parsed.name,
                    description=parsed.description,
                    category=parsed.category,
                    steps=parsed.steps,
                    tools_used=parsed.tools_used,
                    success_criteria=parsed.success_criteria,
                    examples=parsed.examples,
                )
                stored_skill = True
                logger.info("Installed skill '%s' into SkillRegistry", parsed.name)
            except Exception as e:
                return InstallResult(
                    name=parsed.name,
                    success=False,
                    message=f"SkillRegistry.store_skill() failed: {e}",
                    skill_id=parsed.skill_id,
                    source_path=str(path),
                )

        # 4. Register in CapabilityResolver / CapabilityRegistry (atomic rollback on failure)
        if self._capability_registry is not None:
            try:
                from hbllm.hcir.kernel.capability_resolver import (
                    CapabilityImplementation,
                    PerformanceProfile,
                )

                impl = CapabilityImplementation(
                    capability_name=f"skill.{parsed.name}",
                    implementation_id=f"hbpkg:{parsed.name}",
                    executor=_InstalledSkillExecutor(
                        parsed.name, self._skill_registry, list(parsed.tools_used)
                    ),
                    priority=0,
                    estimated_cost=0,
                    estimated_latency_ms=0,
                    description=parsed.description,
                    tags=[t for t in [parsed.category, *parsed.tags] if t],
                    required_permissions={str(t) for t in parsed.tools_used if t},
                    performance=PerformanceProfile(
                        cost_per_call=0.0,
                        avg_latency_ms=0,
                        max_latency_ms=0,
                        accuracy=0.0,
                        reliability=0.0,
                        throughput_rps=0.0,
                    ),
                )
                self._capability_registry.register(impl)
                logger.info(
                    "Registered capability 'skill.%s' in CapabilityResolver",
                    parsed.name,
                )
            except Exception as e:
                if stored_skill and hasattr(self._skill_registry, "delete_skill"):
                    try:
                        self._skill_registry.delete_skill(parsed.name)
                    except Exception as rollback_err:
                        logger.error(
                            "Failed to roll back skill '%s' after capability error: %s",
                            parsed.name,
                            rollback_err,
                        )
                return InstallResult(
                    name=parsed.name,
                    success=False,
                    message=f"Capability registration failed: {e}",
                    skill_id=parsed.skill_id,
                    source_path=str(path),
                )

        return InstallResult(
            name=parsed.name,
            success=True,
            message=f"Installed skill '{parsed.name}' ({len(parsed.steps)} steps)",
            skill_id=parsed.skill_id,
            source_path=str(path),
        )

    async def install_directory(self, directory: Path) -> BatchInstallResult:
        """Install all SKILL.md files in a directory with root/symlink confinement."""
        batch = BatchInstallResult()

        if not directory.is_dir():
            batch.results.append(
                InstallResult(
                    name=str(directory),
                    success=False,
                    message=f"Not a directory: {directory}",
                )
            )
            return batch

        root = directory.resolve()
        for path in sorted(directory.glob("*.md")):
            try:
                resolved = path.resolve()
            except OSError as exc:
                batch.results.append(
                    InstallResult(
                        name=path.name,
                        success=False,
                        message=f"Failed to resolve skill path {path}: {exc}",
                        source_path=str(path),
                    )
                )
                continue
            if not resolved.is_relative_to(root):
                batch.results.append(
                    InstallResult(
                        name=path.name,
                        success=False,
                        message=f"Path escapes skill directory root: {path}",
                        source_path=str(path),
                    )
                )
                continue
            result = await self.install_file(resolved)
            batch.results.append(result)

        logger.info(
            "Batch install from %s: %d success, %d errors",
            directory,
            batch.success_count,
            batch.error_count,
        )
        return batch

    async def list_installed(self) -> list[dict[str, Any]]:
        """List skills currently registered in the configured SkillRegistry."""
        if self._skill_registry is None or not hasattr(self._skill_registry, "list_skills"):
            return []
        raw_items = self._skill_registry.list_skills() or ()
        installed: list[dict[str, Any]] = []
        for item in raw_items:
            if isinstance(item, dict):
                installed.append(
                    {
                        "skill_id": str(item.get("skill_id") or item.get("name") or ""),
                        "name": str(item.get("name") or ""),
                        "category": str(item.get("category") or ""),
                        "description": str(item.get("description") or ""),
                        "tools_used": list(item.get("tools_used") or ()),
                    }
                )
            else:
                installed.append(
                    {
                        "skill_id": str(getattr(item, "skill_id", getattr(item, "name", ""))),
                        "name": str(getattr(item, "name", "")),
                        "category": str(getattr(item, "category", "")),
                        "description": str(getattr(item, "description", "")),
                        "tools_used": list(getattr(item, "tools_used", ()) or ()),
                    }
                )
        return installed

    async def uninstall(self, skill_name: str) -> bool:
        """Uninstall a skill by name.

        Removes from both SkillRegistry and CapabilityResolver, reporting True only
        when at least one registry actually removed a matching entry.
        """
        if not _is_valid_skill_name(skill_name):
            return False
        removed = False

        if self._skill_registry is not None and hasattr(self._skill_registry, "delete_skill"):
            try:
                if bool(self._skill_registry.delete_skill(skill_name)):
                    removed = True
                    logger.info("Removed skill '%s' from SkillRegistry", skill_name)
            except Exception as e:
                logger.warning("Failed to remove skill '%s': %s", skill_name, e)

        if self._capability_registry is not None:
            cap_name = f"skill.{skill_name}"
            impl_id = f"hbpkg:{skill_name}"
            try:
                if bool(self._capability_registry.unregister(cap_name, impl_id)):
                    removed = True
                    logger.info(
                        "Removed capability '%s' (%s) from CapabilityResolver",
                        cap_name,
                        impl_id,
                    )
            except TypeError:
                if bool(self._capability_registry.unregister(cap_name)):
                    removed = True

        return removed

    # ── Validation ───────────────────────────────────────────────────────

    @staticmethod
    def _validate(skill: ParsedSkill) -> str | None:
        """Validate a parsed skill.

        Returns an error message string if invalid, or None if valid.
        """
        if not skill.name:
            return "Skill has no name"
        if not _is_valid_skill_name(skill.name):
            return f"Invalid skill name '{skill.name}'"
        if not skill.description:
            return f"Skill '{skill.name}' has no description"
        if not skill.steps:
            return f"Skill '{skill.name}' has no steps"
        return None
