"""Governed Layer-0 motion & trajectory capabilities for real-time kinematic streams.

Exposes:
- ``motion.emit_patch``: Validate and publish a declarative ``MotionPatch`` onto ``KernelEventBus``.
- ``motion.project_graph``: Project active workspace ``motion_*`` ``EventNode``s into a
  ``MotionPatch`` diff and publish it onto ``KernelEventBus``.
- ``motion.clear``: Emit a ``CLEAR`` patch and reset projector state for ``(tenant_id, scene_id)``.
"""

from __future__ import annotations

from typing import Any

from hbllm.hcir.grounding.contracts.motion_scene import (
    MotionPatch,
    MotionPatchOp,
    MotionPatchOpType,
)
from hbllm.hcir.grounding.motion.projector import SymbolicMotionProjector
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus, KernelEventType
from hbllm.hcir.workspace import HCIRWorkspaceState

MOTION_CAPABILITIES: tuple[str, ...] = (
    "motion.emit_patch",
    "motion.project_graph",
    "motion.clear",
)


class MotionCapabilityExecutor:
    """Kernel-governed Layer-0 executor for ``motion.*`` syscalls."""

    def __init__(
        self,
        *,
        default_capability: str = "motion.emit_patch",
        workspace: HCIRWorkspaceState | None = None,
        event_bus: KernelEventBus | None = None,
        projector: SymbolicMotionProjector | None = None,
    ) -> None:
        self._default_capability = default_capability
        self._workspace = workspace
        self._event_bus = event_bus
        self._projector = projector or SymbolicMotionProjector()
        self._seq_by_scene: dict[tuple[str, str], int] = {}

    @property
    def is_available(self) -> bool:
        return True

    def _next_seq(self, tenant_id: str, scene_id: str) -> int:
        key = (tenant_id, scene_id)
        seq = self._seq_by_scene.get(key, 0) + 1
        self._seq_by_scene[key] = seq
        return seq

    def _publish_patch(self, patch: MotionPatch) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(
                KernelEvent(
                    event_type=KernelEventType.MOTION_PATCH_EMITTED,
                    source="motion_capability",
                    data=patch.to_dict(),
                )
            )

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability") or self._default_capability)
        tenant_id = str(params.get("tenant_id") or "default").strip() or "default"
        scene_id = str(params.get("scene_id") or "default").strip() or "default"
        sim_branch = str(params.get("sim_branch") or "main")

        if cap == "motion.emit_patch":
            raw_ops = params.get("ops") or ()
            ops = tuple(
                op if isinstance(op, MotionPatchOp) else MotionPatchOp.from_dict(op)
                for op in raw_ops
            )
            seq = (
                int(params["seq"])
                if params.get("seq") is not None
                else self._next_seq(tenant_id, scene_id)
            )
            patch = MotionPatch(
                tenant_id=tenant_id,
                scene_id=scene_id,
                seq=seq,
                ops=ops,
                sim_branch=sim_branch,
            )
            self._publish_patch(patch)
            return {"ok": True, "capability": cap, "patch": patch.to_dict()}

        if cap == "motion.project_graph":
            ws = params.get("workspace") or self._workspace
            if ws is None:
                raise ValueError("motion.project_graph requires a workspace instance")
            patch = self._projector.project_diff(
                ws.graph,
                tenant_id=tenant_id,
                scene_id=scene_id,
                sim_branch=sim_branch,
                full=bool(params.get("full", False)),
            )
            if patch.ops:
                self._publish_patch(patch)
            return {"ok": True, "capability": cap, "patch": patch.to_dict()}

        if cap == "motion.clear":
            self._projector.reset_scene(tenant_id, scene_id)
            patch = MotionPatch(
                tenant_id=tenant_id,
                scene_id=scene_id,
                seq=self._next_seq(tenant_id, scene_id),
                ops=(MotionPatchOp(op=MotionPatchOpType.CLEAR),),
                sim_branch=sim_branch,
            )
            self._publish_patch(patch)
            return {"ok": True, "capability": cap, "patch": patch.to_dict()}

        raise ValueError(f"Unsupported motion capability: {cap!r}")


__all__ = ["MOTION_CAPABILITIES", "MotionCapabilityExecutor"]
