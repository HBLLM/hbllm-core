"""Governed Layer-0 real-time soundscape capabilities for symbolic audio output.

Exposes:
- ``audio.emit_patch``: Validate and publish a declarative ``AudioPatch`` onto ``KernelEventBus``.
- ``audio.project_graph``: Project the active workspace's acoustic ``EventNode`` subgraph
  into an ``AudioPatch`` diff and publish it onto ``KernelEventBus``.
- ``audio.clear``: Emit a ``CLEAR`` patch and reset audio projector state for ``(tenant_id, scene_id)``.
"""

from __future__ import annotations

from typing import Any

from hbllm.hcir.grounding.audio.projector import SymbolicAudioProjector
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
)
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus, KernelEventType
from hbllm.hcir.workspace import HCIRWorkspaceState

AUDIO_CAPABILITIES: tuple[str, ...] = (
    "audio.emit_patch",
    "audio.project_graph",
    "audio.clear",
)


class AudioCapabilityExecutor:
    """Kernel-governed Layer-0 executor for ``audio.*`` syscalls."""

    def __init__(
        self,
        *,
        default_capability: str = "audio.emit_patch",
        workspace: HCIRWorkspaceState | None = None,
        event_bus: KernelEventBus | None = None,
        projector: SymbolicAudioProjector | None = None,
    ) -> None:
        self._default_capability = default_capability
        self._workspace = workspace
        self._event_bus = event_bus
        self._projector = projector or SymbolicAudioProjector()
        self._seq_by_scene: dict[tuple[str, str], int] = {}

    @property
    def is_available(self) -> bool:
        return True

    def _next_seq(self, tenant_id: str, scene_id: str) -> int:
        key = (tenant_id, scene_id)
        seq = self._seq_by_scene.get(key, 0) + 1
        self._seq_by_scene[key] = seq
        return seq

    def _publish_patch(self, patch: AudioPatch) -> None:
        if self._event_bus is not None:
            self._event_bus.publish(
                KernelEvent(
                    event_type=KernelEventType.AUDIO_PATCH_EMITTED,
                    source="audio_capability",
                    data=patch.to_dict(),
                )
            )

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        cap = str(params.get("capability") or self._default_capability)
        tenant_id = str(params.get("tenant_id") or "default").strip() or "default"
        scene_id = str(params.get("scene_id") or "default").strip() or "default"
        sample_rate = int(params.get("sample_rate") or 16000)
        duration_s = float(params.get("duration_s") or 0.0)
        sim_branch = str(params.get("sim_branch") or "main")

        if cap == "audio.emit_patch":
            raw_ops = params.get("ops") or ()
            ops = tuple(
                op if isinstance(op, AudioPatchOp) else AudioPatchOp.from_dict(op) for op in raw_ops
            )
            seq = (
                int(params["seq"])
                if params.get("seq") is not None
                else self._next_seq(tenant_id, scene_id)
            )
            patch = AudioPatch(
                tenant_id=tenant_id,
                scene_id=scene_id,
                seq=seq,
                ops=ops,
                sample_rate=sample_rate,
                duration_s=duration_s,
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

        if cap == "audio.project_graph":
            if self._workspace is None:
                return {"ok": False, "error": "AudioCapabilityExecutor has no workspace bound"}
            full = bool(params.get("full", False))
            patch = self._projector.project_diff(
                self._workspace.graph,
                tenant_id=tenant_id,
                scene_id=scene_id,
                sample_rate=sample_rate,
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

        if cap == "audio.clear":
            self._projector.reset_scene(tenant_id, scene_id)
            seq = self._next_seq(tenant_id, scene_id)
            patch = AudioPatch(
                tenant_id=tenant_id,
                scene_id=scene_id,
                seq=seq,
                ops=(AudioPatchOp(op=AudioPatchOpType.CLEAR),),
                sample_rate=sample_rate,
                duration_s=0.0,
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

        return {"ok": False, "error": f"Unknown audio capability: {cap}"}
