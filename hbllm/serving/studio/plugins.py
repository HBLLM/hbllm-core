"""
Studio Plugin Management Endpoints.

Exposes plugin listing, toggling, marketplace discovery, install/uninstall.
Includes the ``PluginMarketplace`` helper class for registry-based
plugin distribution.

Extracted from ``_legacy.py`` — see Work Stream 1.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import shutil
import urllib.parse
import urllib.request
import zipfile
from io import BytesIO
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from hbllm.serving.state import _state
from hbllm.serving.studio.helpers import get_brain

logger = logging.getLogger(__name__)

router = APIRouter()

_PLUGIN_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_MAX_PLUGIN_ARCHIVE_BYTES = 50 * 1024 * 1024


def _validate_plugin_name(plugin_name: str, plugins_dir: pathlib.Path) -> pathlib.Path:
    """Validate plugin_name is a safe single directory component inside plugins_dir."""
    if (
        not plugin_name
        or not isinstance(plugin_name, str)
        or plugin_name in (".", "..")
        or ".." in plugin_name
        or not _PLUGIN_NAME_RE.fullmatch(plugin_name)
    ):
        raise ValueError(f"Invalid plugin name: {plugin_name!r}")
    base = plugins_dir.resolve()
    target = (base / plugin_name).resolve()
    if target.parent != base:
        raise ValueError(f"Plugin path escapes plugins directory: {plugin_name!r}")
    return target


def _require_plugin_admin(request: Request) -> None:
    """Require authenticated admin role for plugin lifecycle mutations in production."""
    if os.environ.get("HBLLM_ENV", "development").lower() == "production":
        role = getattr(getattr(request, "state", None), "role", None)
        if role != "admin":
            raise HTTPException(status_code=403, detail="Admin role required for plugin management")


def _safe_extract_zip(zf: zipfile.ZipFile, target_dir: pathlib.Path) -> None:
    """Extract zip members only after verifying no member escapes target_dir (Zip Slip)."""
    resolved_root = target_dir.resolve()
    total_uncompressed = 0
    for info in zf.infolist():
        if info.file_size < 0:
            raise ValueError("Invalid negative zip member size")
        total_uncompressed += info.file_size
        if total_uncompressed > _MAX_PLUGIN_ARCHIVE_BYTES:
            raise ValueError("Plugin archive uncompressed size exceeds limit")
        member_path = (resolved_root / info.filename).resolve()
        if member_path != resolved_root and not member_path.is_relative_to(resolved_root):
            raise ValueError(
                f"Zip Slip path traversal detected in archive member: {info.filename!r}"
            )
    resolved_root.mkdir(parents=True, exist_ok=True)
    for info in zf.infolist():
        member_path = (resolved_root / info.filename).resolve()
        if info.is_dir():
            member_path.mkdir(parents=True, exist_ok=True)
        else:
            member_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(member_path, "wb") as dst:
                shutil.copyfileobj(src, dst)


class PluginMarketplace:
    def __init__(self, plugins_dir: pathlib.Path):
        self.plugins_dir = plugins_dir
        self.registry_path = (
            pathlib.Path(__file__).resolve().parent.parent.parent.parent
            / "sentra-plugins"
            / "registry.json"
        )

    async def list_available(self) -> list[dict[str, Any]]:
        if not self.registry_path.exists():
            logger.warning("Marketplace registry file not found: %s", self.registry_path)
            return []
        try:
            with open(self.registry_path) as f:
                data = json.load(f)
            plugins = data.get("plugins", [])
            for p in plugins:
                p["installed"] = (self.plugins_dir / p["name"]).exists()
            return plugins
        except Exception as e:
            logger.error("Failed to read registry: %s", e)
            return []

    async def install(self, plugin_name: str) -> dict[str, Any]:
        plugins = await self.list_available()
        plugin_info = next((p for p in plugins if p["name"] == plugin_name), None)
        if not plugin_info:
            return {"status": "error", "error": f"Plugin '{plugin_name}' not found"}

        download_url = plugin_info.get("download_url")

        try:
            target_dir = _validate_plugin_name(plugin_name, self.plugins_dir)
            local_source = (self.registry_path.parent / "plugins" / plugin_name).resolve()
            if target_dir.exists():
                shutil.rmtree(target_dir)

            if local_source.exists() and local_source.is_dir():
                shutil.copytree(local_source, target_dir)
                logger.info("Installed plugin %s locally from sentra-plugins", plugin_name)
            elif download_url:
                parsed = urllib.parse.urlparse(str(download_url))
                if parsed.scheme != "https" or not parsed.netloc:
                    return {
                        "status": "error",
                        "error": "Only https:// plugin download URLs are permitted",
                    }
                req = urllib.request.Request(
                    str(download_url), headers={"User-Agent": "HBLLM-Marketplace/1.0"}
                )
                with urllib.request.urlopen(req, timeout=30) as resp:  # nosec B310
                    data = resp.read(_MAX_PLUGIN_ARCHIVE_BYTES + 1)
                if len(data) > _MAX_PLUGIN_ARCHIVE_BYTES:
                    return {"status": "error", "error": "Plugin archive exceeds 50 MB limit"}

                with zipfile.ZipFile(BytesIO(data)) as zf:
                    _safe_extract_zip(zf, target_dir)
                logger.info("Installed plugin %s from URL", plugin_name)
            else:
                return {"status": "error", "error": "No download source available"}

            return {
                "status": "installed",
                "name": plugin_name,
                "version": plugin_info.get("version"),
            }
        except Exception as e:
            logger.error("Install failed for %s: %s", plugin_name, e)
            return {"status": "error", "error": str(e)}

    def uninstall(self, plugin_name: str) -> dict[str, Any]:
        try:
            target_dir = _validate_plugin_name(plugin_name, self.plugins_dir)
        except ValueError as e:
            return {"status": "error", "error": str(e)}
        if not target_dir.exists():
            return {"status": "error", "error": "Not installed"}
        try:
            shutil.rmtree(target_dir)
            return {"status": "uninstalled", "name": plugin_name}
        except Exception as e:
            return {"status": "error", "error": str(e)}


@router.get("/api/plugins")
async def list_plugins():
    pm = _state.get("plugin_manager")
    if not pm:
        return {"plugins": []}

    # Call discover() to pick up any newly installed/deleted folders
    pm.discover()

    raw_plugins = pm.list_plugins()
    mapped = []
    for p in raw_plugins:
        mapped.append(
            {
                "name": p["name"],
                "enabled": p["loaded"],
                "loaded": p["loaded"],
                "description": p["description"] or "No description available",
                "version": p["version"] or "0.1.0",
                "path": p["path"],
                "error": p["error"],
            }
        )
    return {"plugins": mapped}


@router.post("/api/plugins/{plugin_name}/toggle")
async def toggle_plugin(request: Request, plugin_name: str):
    _require_plugin_admin(request)
    pm = _state.get("plugin_manager")
    if not pm:
        raise HTTPException(status_code=503, detail="PluginManager not initialized")
    try:
        _validate_plugin_name(plugin_name, pathlib.Path(pm._plugin_dirs[0]))
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    enabled = await pm.toggle_plugin(plugin_name)
    return {"plugin": plugin_name, "enabled": enabled}


@router.get("/api/plugins/marketplace")
async def marketplace_list():
    pm = _state.get("plugin_manager")
    if not pm or not pm._plugin_dirs:
        raise HTTPException(status_code=503, detail="PluginManager not initialized")
    plugins_dir = pathlib.Path(pm._plugin_dirs[0])
    mp = PluginMarketplace(plugins_dir)
    available = await mp.list_available()
    return {"plugins": available}


@router.post("/api/plugins/install")
async def marketplace_install(request: Request):
    _require_plugin_admin(request)
    pm = _state.get("plugin_manager")
    if not pm or not pm._plugin_dirs:
        raise HTTPException(status_code=503, detail="PluginManager not initialized")
    body = await request.json()
    plugin_name = body.get("name")
    if not plugin_name:
        return {"status": "error", "error": "Missing 'name'"}
    plugins_dir = pathlib.Path(pm._plugin_dirs[0])
    try:
        target_dir = _validate_plugin_name(str(plugin_name), plugins_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    mp = PluginMarketplace(plugins_dir)
    result = await mp.install(str(plugin_name))

    if result.get("status") == "installed":
        brain = get_brain()
        if brain and hasattr(brain, "plugin_manager") and brain.plugin_manager:
            try:
                await brain.plugin_manager.load_bundle(target_dir)
            except Exception as e:
                logger.error("Failed to hot-load installed plugin %s: %s", plugin_name, e)

    pm.discover()
    return result


@router.delete("/api/plugins/uninstall")
async def marketplace_uninstall(request: Request):
    _require_plugin_admin(request)
    pm = _state.get("plugin_manager")
    if not pm or not pm._plugin_dirs:
        raise HTTPException(status_code=503, detail="PluginManager not initialized")
    body = await request.json()
    plugin_name = body.get("name")
    if not plugin_name:
        return {"status": "error", "error": "Missing 'name'"}
    plugins_dir = pathlib.Path(pm._plugin_dirs[0])
    try:
        _validate_plugin_name(str(plugin_name), plugins_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    info = pm._plugins.get(plugin_name)
    if info and info.loaded:
        await pm.toggle_plugin(plugin_name)
    else:
        brain = get_brain()
        if brain and hasattr(brain, "plugin_manager") and brain.plugin_manager:
            if plugin_name in brain.plugin_manager.bundles:
                try:
                    await brain.plugin_manager.unload_bundle(plugin_name)
                except Exception as e:
                    logger.error("Failed to unload bundle %s during uninstall: %s", plugin_name, e)

    mp = PluginMarketplace(plugins_dir)
    result = mp.uninstall(str(plugin_name))

    pm.discover()
    return result
