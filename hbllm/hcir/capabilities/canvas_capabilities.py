"""Governed Layer-0 real-time canvas capabilities for symbolic graphics output.

Exposes:
- ``canvas.emit_patch``: Validate and publish a declarative ``ScenePatch`` onto ``KernelEventBus``.
- ``canvas.project_graph``: Project the active workspace's ``PhysicalEntityNode`` subgraph
  into a ``ScenePatch`` diff and publish it onto ``KernelEventBus``.
- ``canvas.clear``: Emit a ``CLEAR`` patch and reset projector state for ``(tenant_id, scene_id)``.
"""

from __future__ import annotations

from typing import Any

from hbllm.hcir.grounding.contracts.scene import (
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
    SceneViewport,
)
from hbllm.hcir.grounding.scene.projector import SymbolicSceneProjector
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus, KernelEventType
from hbllm.hcir.workspace import HCIRWorkspaceState

CANVAS_CAPABILITIES: tuple[str, ...] = (
    "canvas.emit_patch",
    "canvas.project_graph",
    "canvas.clear",
)


class CanvasCapabilityExecutor:
    """Kernel-governed Layer-0 executor for ``canvas.*`` syscalls."""

    def __init__(
        self,
        *,
        default_capability: str = "canvas.emit_patch",
        workspace: HCIRWorkspaceState | None = None,
        event_bus: KernelEventBus | None = None,
        projector: SymbolicSceneProjector | None = None,
    ) -> None:
        self._default_capability = default_capability
        self._workspace = workspace
        self._event_bus = event_bus
        self._projector = projector or SymbolicSceneProjector()
        self._seq_by_scene: dict[tuple[str, str], int] = {}

    @property
    def is_available(self) -> bool:
        return True

    def _next_seq(self, tenant_id: str, scene_id: str) -> int:
        key = (tenant_id, scene_id)
        seq = self._seq_by_scene.get(key, 0) + 1
        self._seq_by_scene[key] = seq
        return seq

    def _publish_patch(self, patch: ScenePatch) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(
                KernelEvent(
                    event_type=KernelEventType.CANVAS_PATCH_EMITTED,
                    source="canvas_capability",
                    data=patch.to_dict(),
                )
            )

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability") or self._default_capability)
        tenant_id = str(params.get("tenant_id") or "default").strip() or "default"
        scene_id = str(params.get("scene_id") or "default").strip() or "default"
        sim_branch = str(params.get("sim_branch") or "main")

        vp_raw = params.get("viewport")
        viewport = (
            vp_raw
            if isinstance(vp_raw, SceneViewport)
            else (SceneViewport.from_dict(vp_raw) if isinstance(vp_raw, dict) else SceneViewport())
        )

        if cap == "canvas.emit_patch":
            raw_ops = params.get("ops") or ()
            ops = tuple(
                op if isinstance(op, ScenePatchOp) else ScenePatchOp.from_dict(op) for op in raw_ops
            )
            seq = (
                int(params["seq"])
                if params.get("seq") is not None
                else self._next_seq(tenant_id, scene_id)
            )
            patch = ScenePatch(
                tenant_id=tenant_id,
                scene_id=scene_id,
                seq=seq,
                ops=ops,
                viewport=viewport,
                sim_branch=sim_branch,
            )
            self._publish_patch(patch)
            return {
                "ok": True,
                "capability": cap,
                "seq": patch.seq,
                "op_count": len(patch.ops),
                "patch": patch.to_dict(),
            }

        if cap == "canvas.project_graph":
            if self._workspace is None:
                return {"ok": False, "error": "CanvasCapabilityExecutor has no workspace bound"}
            full = bool(params.get("full", False))
            patch = self._projector.project_diff(
                self._workspace.graph,
                tenant_id=tenant_id,
                scene_id=scene_id,
                viewport=viewport if "viewport" in params else None,
                sim_branch=sim_branch,
                full=full,
            )
            self._publish_patch(patch)
            return {
                "ok": True,
                "capability": cap,
                "seq": patch.seq,
                "op_count": len(patch.ops),
                "patch": patch.to_dict(),
            }

        if cap == "canvas.clear":
            self._projector.reset_scene(tenant_id, scene_id)
            seq = self._next_seq(tenant_id, scene_id)
            patch = ScenePatch(
                tenant_id=tenant_id,
                scene_id=scene_id,
                seq=seq,
                ops=(ScenePatchOp(op=ScenePatchOpType.CLEAR),),
                viewport=viewport,
                sim_branch=sim_branch,
            )
            self._publish_patch(patch)
            return {
                "ok": True,
                "capability": cap,
                "seq": patch.seq,
                "op_count": len(patch.ops),
                "patch": patch.to_dict(),
            }

        return {"ok": False, "error": f"Unknown canvas capability: {cap}"}
