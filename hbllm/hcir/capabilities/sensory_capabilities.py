"""Governed Layer-0 universal sensory capabilities for real-time telemetry output.

Exposes:
- ``sensory.emit_patch``: Validate and publish a declarative ``SensoryPatch`` onto ``KernelEventBus``.
- ``sensory.project_graph``: Project the active workspace's ``sensory_*`` ``EventNode`` subgraph
  into a ``SensoryPatch`` diff and publish it onto ``KernelEventBus``.
- ``sensory.clear``: Emit a ``CLEAR`` patch and reset sensory projector state for ``(tenant_id, scene_id)``.
"""

from __future__ import annotations

from typing import Any

from hbllm.hcir.grounding.contracts.sensory_scene import (
    SensoryPatch,
    SensoryPatchOp,
    SensoryPatchOpType,
)
from hbllm.hcir.grounding.sensory.projector import SymbolicSensoryProjector
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus, KernelEventType
from hbllm.hcir.workspace import HCIRWorkspaceState

SENSORY_CAPABILITIES: tuple[str, ...] = (
    "sensory.emit_patch",
    "sensory.project_graph",
    "sensory.clear",
)


class SensoryCapabilityExecutor:
    """Kernel-governed Layer-0 executor for ``sensory.*`` syscalls."""

    def __init__(
        self,
        *,
        default_capability: str = "sensory.emit_patch",
        workspace: HCIRWorkspaceState | None = None,
        event_bus: KernelEventBus | None = None,
        projector: SymbolicSensoryProjector | None = None,
    ) -> None:
        self._default_capability = default_capability
        self._workspace = workspace
        self._event_bus = event_bus
        self._projector = projector or SymbolicSensoryProjector()
        self._seq_by_scene: dict[tuple[str, str], int] = {}

    @property
    def is_available(self) -> bool:
        return True

    def _next_seq(self, tenant_id: str, scene_id: str) -> int:
        key = (tenant_id, scene_id)
        seq = self._seq_by_scene.get(key, 0) + 1
        self._seq_by_scene[key] = seq
        return seq

    def _publish_patch(self, patch: SensoryPatch) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(
                KernelEvent(
                    event_type=KernelEventType.SENSORY_PATCH_EMITTED,
                    source="sensory_capability",
                    data=patch.to_dict(),
                )
            )

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability") or self._default_capability)
        tenant_id = str(params.get("tenant_id") or "default").strip() or "default"
        scene_id = str(params.get("scene_id") or "default").strip() or "default"
        sim_branch = str(params.get("sim_branch") or "main")

        if cap == "sensory.emit_patch":
            raw_ops = params.get("ops") or ()
            ops = tuple(
                op if isinstance(op, SensoryPatchOp) else SensoryPatchOp.from_dict(op)
                for op in raw_ops
            )
            seq = (
                int(params["seq"])
                if params.get("seq") is not None
                else self._next_seq(tenant_id, scene_id)
            )
            patch = SensoryPatch(
                tenant_id=tenant_id,
                scene_id=scene_id,
                seq=seq,
                ops=ops,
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

        if cap == "sensory.project_graph":
            if self._workspace is None:
                return {"ok": False, "error": "SensoryCapabilityExecutor has no workspace bound"}
            full = bool(params.get("full", False))
            patch = self._projector.project_diff(
                self._workspace.graph,
                tenant_id=tenant_id,
                scene_id=scene_id,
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

        if cap == "sensory.clear":
            self._projector.reset_scene(tenant_id, scene_id)
            seq = self._next_seq(tenant_id, scene_id)
            patch = SensoryPatch(
                tenant_id=tenant_id,
                scene_id=scene_id,
                seq=seq,
                ops=(SensoryPatchOp(op=SensoryPatchOpType.CLEAR),),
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

        return {"ok": False, "error": f"Unknown sensory capability: {cap}"}
