"""Real-Time Bidirectional Motion & Video Trajectory Hub, WebSocket Stream & Playback UI.

Provides:
- ``MotionSessionHub``: Tenant- and scene-isolated WebSocket hub with op coalescing
  (30 Hz frame batching), revision conflict detection, rate/payload caps, and
  ``KernelEventBus`` bridge.
- ``WS /studio/motion/ws``: Fail-closed JWT-authenticated bi-directional WebSocket
  streaming ``motion.patch`` frames down and ``motion.input`` events up.
- ``POST /studio/motion/patch``: Push declarative ``MotionPatch`` operations.
- ``POST /studio/motion/de-render``: De-render video tracks / frame sequences into HCIR,
  commit transactionally, project to live stream, and run optional verification.
- ``POST /studio/motion/synthesize``: Reconstruct timestamped trajectory samples for an entity.
- ``GET /studio/motion``: Self-contained HTML5 live trajectory playback canvas UI.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import time
from collections import defaultdict, deque
from typing import Any

import jwt as pyjwt
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from hbllm.hcir.grounding.contracts.motion_scene import (
    MotionClipPacket,
    MotionEventOrigin,
    MotionInputEvent,
    MotionPatch,
    MotionPatchOp,
    MotionPatchOpType,
    MotionTrackInput,
)
from hbllm.hcir.grounding.motion.de_renderer import VideoMotionToSymbolicDeRenderer
from hbllm.hcir.grounding.motion.projector import SymbolicMotionProjector
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus, KernelEventType
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.studio.helpers import get_brain, get_bus, get_tenant_id

logger = logging.getLogger(__name__)

router = APIRouter()


class MotionRevisionConflictError(ValueError):
    """Raised when an incoming motion patch or input has a stale ``base_revision``."""


class MotionPatchRequest(BaseModel):
    """Request body for pushing declarative ``motion.patch`` operations."""

    scene_id: str = "default"
    sim_branch: str = "main"
    ops: list[dict[str, Any]] = Field(default_factory=list)
    base_revision: int | None = None
    event_origin: str = MotionEventOrigin.HCIR_PROJECTION.value
    correlation_id: str = ""


class MotionDeRenderRequest(BaseModel):
    """Request body for Trajectory Tracks -> Symbolic Motion Graph -> Live Hub."""

    tracks: list[dict[str, Any]] = Field(default_factory=list)
    fps: float = 10.0
    scene_id: str = "default"
    frame_id: str = "world_2d"
    timestamp_s: float = 0.0
    verify: bool = True
    threshold: float = 0.20


class MotionSynthesizeRequest(BaseModel):
    """Request body for synthesizing entity trajectory samples from symbolic ops."""

    scene_id: str = "default"
    entity_id: str
    timestamps: list[float] = Field(default_factory=list)
    ops: list[dict[str, Any]] | None = None


def _coalesce_motion_ops(
    existing: list[MotionPatchOp], incoming: tuple[MotionPatchOp, ...]
) -> list[MotionPatchOp]:
    ops = list(existing)
    for op in incoming:
        if op.op == MotionPatchOpType.CLEAR:
            ops = [op]
            continue
        if not op.id:
            ops.append(op)
            continue
        if op.op == MotionPatchOpType.UPSERT:
            ops = [o for o in ops if o.id != op.id]
            ops.append(op)
        elif op.op == MotionPatchOpType.REMOVE:
            ops = [o for o in ops if o.id != op.id]
            ops.append(op)
        elif op.op == MotionPatchOpType.TRANSFORM:
            ops = [o for o in ops if not (o.id == op.id and o.op == MotionPatchOpType.TRANSFORM)]
            ops.append(op)
    return ops


class MotionSessionHub:
    """Tenant-scoped WebSocket hub for real-time ``motion.patch`` streaming with revision consistency."""

    def __init__(
        self,
        flush_interval_s: float = 1.0 / 30.0,
        *,
        max_pending_ops: int = 2048,
        max_payload_bytes: int = 262_144,
        max_ops_per_patch: int = 512,
        max_messages_per_second: int = 120,
    ) -> None:
        self._flush_interval_s = max(0.005, float(flush_interval_s))
        self._max_pending_ops = max(16, int(max_pending_ops))
        self._max_payload_bytes = max(1024, int(max_payload_bytes))
        self._max_ops_per_patch = max(1, int(max_ops_per_patch))
        self._max_messages_per_second = max(1, int(max_messages_per_second))
        self._subscribers: dict[tuple[str, str], set[WebSocket]] = defaultdict(set)
        self._pending: dict[tuple[str, str], list[MotionPatchOp]] = defaultdict(list)
        self._pending_meta: dict[tuple[str, str], tuple[MotionEventOrigin, str]] = {}
        self._branches: dict[tuple[str, str], str] = {}
        self._seq: dict[tuple[str, str], int] = defaultdict(int)
        self._revisions: dict[tuple[str, str], int] = defaultdict(int)
        self._flushed_revisions: dict[tuple[str, str], int] = defaultdict(int)
        self._committed_event_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._seen_correlations: dict[tuple[str, str], deque[str]] = defaultdict(
            lambda: deque(maxlen=512)
        )
        self._ws_rate_windows: dict[int, deque[float]] = defaultdict(deque)
        self._materialized: dict[tuple[str, str], dict[str, MotionPatchOp]] = defaultdict(dict)
        self._flush_task: asyncio.Task[None] | None = None
        self._attached_buses: set[int] = set()
        self._kernel_bus: KernelEventBus | None = None

    @property
    def max_payload_bytes(self) -> int:
        return self._max_payload_bytes

    @property
    def max_ops_per_patch(self) -> int:
        return self._max_ops_per_patch

    def current_revision(self, tenant_id: str, scene_id: str) -> int:
        return self._revisions.get((tenant_id, scene_id), 0)

    def is_origin_allowed(self, origin: str | None) -> bool:
        raw_allow = os.environ.get("HBLLM_WS_ALLOWED_ORIGINS", "").strip()
        if not raw_allow:
            return True
        allowed = {item.strip().rstrip("/") for item in raw_allow.split(",") if item.strip()}
        if not origin:
            return False
        return origin.strip().rstrip("/") in allowed

    def check_rate_limit(self, ws: WebSocket, now: float | None = None) -> bool:
        t = time.monotonic() if now is None else float(now)
        win = self._ws_rate_windows[id(ws)]
        cutoff = t - 1.0
        while win and win[0] <= cutoff:
            win.popleft()
        if len(win) >= self._max_messages_per_second:
            return False
        win.append(t)
        return True

    def accept_input_event(
        self, tenant_id: str, scene_id: str, event: MotionInputEvent
    ) -> tuple[bool, str, bool]:
        if event.event_origin != MotionEventOrigin.USER_INPUT:
            return (
                False,
                f"Rejected non-user event_origin={event.event_origin.value} on motion.input",
                False,
            )
        key = (tenant_id, scene_id)
        if event.correlation_id:
            seen = self._seen_correlations[key]
            if event.correlation_id in seen:
                return (False, f"Duplicate correlation_id={event.correlation_id}", False)
            seen.append(event.correlation_id)

        current_rev = self._revisions.get(key, 0)
        if event.base_revision is not None and event.base_revision != current_rev:
            return (
                False,
                f"Revision mismatch: base_revision={event.base_revision}, current_revision={current_rev}",
                True,
            )

        self._committed_event_counts[key] += 1
        return (True, "ok", False)

    @property
    def kernel_event_bus(self) -> KernelEventBus | None:
        return self._kernel_bus

    def attach_kernel_event_bus(self, event_bus: KernelEventBus) -> None:
        """Bridge ``KernelEventType.MOTION_PATCH_EMITTED`` events into connected clients."""
        self._kernel_bus = event_bus
        if id(event_bus) in self._attached_buses:
            return
        self._attached_buses.add(id(event_bus))
        event_bus.subscribe(KernelEventType.MOTION_PATCH_EMITTED, self._on_kernel_patch)

    def _on_kernel_patch(self, event: KernelEvent) -> None:
        patch = MotionPatch.from_dict(event.data or {})
        self.enqueue_patch(patch)

    def _ensure_flush_loop(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = loop.create_task(self._flush_loop())

    async def _flush_loop(self) -> None:
        try:
            while self._subscribers:
                await asyncio.sleep(self._flush_interval_s)
                await self.flush_now()
        except asyncio.CancelledError:
            return

    def register(self, tenant_id: str, scene_id: str, ws: WebSocket) -> None:
        self._subscribers[(tenant_id, scene_id)].add(ws)
        self._ensure_flush_loop()

    def unregister(self, tenant_id: str, scene_id: str, ws: WebSocket) -> None:
        key = (tenant_id, scene_id)
        subs = self._subscribers.get(key)
        if subs is not None:
            subs.discard(ws)
            if not subs:
                self._subscribers.pop(key, None)
        self._ws_rate_windows.pop(id(ws), None)

    def enqueue_patch(self, patch: MotionPatch, *, strict_revision: bool = False) -> None:
        if len(patch.ops) > self._max_ops_per_patch:
            raise ValueError(
                f"Patch op count {len(patch.ops)} exceeds max_ops_per_patch={self._max_ops_per_patch}"
            )
        key = (patch.tenant_id, patch.scene_id)
        current_rev = self._revisions.get(key, 0)
        is_full_reset = bool(
            patch.ops and patch.ops[0].op == MotionPatchOpType.CLEAR and patch.base_revision == 0
        )
        if (
            strict_revision or patch.base_revision > 0 or patch.target_revision > 0
        ) and not is_full_reset:
            if patch.base_revision != current_rev:
                raise MotionRevisionConflictError(
                    f"Revision conflict for {patch.tenant_id}:{patch.scene_id}: "
                    f"expected base_revision={current_rev}, got {patch.base_revision}"
                )

        self._branches[key] = patch.sim_branch
        coalesced = _coalesce_motion_ops(self._pending.get(key, []), patch.ops)
        if len(coalesced) > self._max_pending_ops:
            if coalesced and coalesced[0].op == MotionPatchOpType.CLEAR:
                coalesced = [coalesced[0], *coalesced[-(self._max_pending_ops - 1) :]]
            else:
                coalesced = coalesced[-self._max_pending_ops :]
        self._pending[key] = coalesced
        self._pending_meta[key] = (patch.event_origin, patch.correlation_id)

        if patch.ops:
            if is_full_reset:
                next_rev = max(1, patch.target_revision)
            elif patch.target_revision > current_rev:
                next_rev = patch.target_revision
            else:
                next_rev = current_rev + 1
            self._revisions[key] = next_rev

        mat = self._materialized[key]
        for op in patch.ops:
            if op.op == MotionPatchOpType.CLEAR:
                mat.clear()
            elif op.op == MotionPatchOpType.REMOVE and op.id:
                mat.pop(op.id, None)
            elif op.op == MotionPatchOpType.UPSERT and op.id:
                mat[op.id] = op
            elif op.op == MotionPatchOpType.TRANSFORM and op.id and op.id in mat:
                prev = mat[op.id]
                mat[op.id] = MotionPatchOp(
                    op=MotionPatchOpType.UPSERT,
                    id=prev.id,
                    entity_id=prev.entity_id or op.entity_id,
                    node=op.node if op.node is not None else prev.node,
                )

    def snapshot_patch(self, tenant_id: str, scene_id: str) -> MotionPatch | None:
        key = (tenant_id, scene_id)
        mat = self._materialized.get(key)
        if not mat:
            return None
        rev = self._revisions.get(key, 0)
        return MotionPatch(
            tenant_id=tenant_id,
            scene_id=scene_id,
            seq=self._seq.get(key, 0),
            ops=tuple(sorted(mat.values(), key=lambda o: (o.entity_id, o.id))),
            sim_branch=self._branches.get(key, "main"),
            base_revision=rev,
            target_revision=rev,
            event_origin=MotionEventOrigin.HCIR_PROJECTION,
        )

    async def flush_now(
        self, tenant_id: str | None = None, scene_id: str | None = None
    ) -> list[MotionPatch]:
        if tenant_id is not None and scene_id is not None:
            keys = [(tenant_id, scene_id)]
        else:
            keys = list(self._pending.keys())

        emitted: list[MotionPatch] = []
        for key in keys:
            ops = self._pending.pop(key, [])
            if not ops:
                continue
            origin, corr_id = self._pending_meta.pop(key, (MotionEventOrigin.HCIR_PROJECTION, ""))
            self._seq[key] += 1
            base_rev = self._flushed_revisions.get(key, 0)
            target_rev = max(base_rev + 1, self._revisions.get(key, 0))
            self._flushed_revisions[key] = target_rev
            if self._revisions.get(key, 0) < target_rev:
                self._revisions[key] = target_rev

            patch = MotionPatch(
                tenant_id=key[0],
                scene_id=key[1],
                seq=self._seq[key],
                ops=tuple(ops),
                sim_branch=self._branches.get(key, "main"),
                base_revision=base_rev,
                target_revision=target_rev,
                event_origin=origin,
                correlation_id=corr_id,
            )
            emitted.append(patch)

            subs = list(self._subscribers.get(key, ()))
            if not subs:
                continue
            payload = json.dumps(patch.to_dict())
            dead: list[WebSocket] = []
            for ws in subs:
                try:
                    await ws.send_text(payload)
                except Exception as exc:
                    logger.debug("Motion WS send failed (%s:%s): %s", key[0], key[1], exc)
                    dead.append(ws)
            for ws in dead:
                self.unregister(key[0], key[1], ws)
        return emitted

    def clear_all(self) -> None:
        self._subscribers.clear()
        self._pending.clear()
        self._pending_meta.clear()
        self._branches.clear()
        self._seq.clear()
        self._revisions.clear()
        self._flushed_revisions.clear()
        self._committed_event_counts.clear()
        self._seen_correlations.clear()
        self._ws_rate_windows.clear()
        self._materialized.clear()


_motion_hub = MotionSessionHub()
_motion_projector = SymbolicMotionProjector()


def get_motion_hub() -> MotionSessionHub:
    """Return the shared Studio ``MotionSessionHub`` singleton."""
    return _motion_hub


def _resolve_ws_secret(ws: WebSocket) -> str:
    secret_key = os.environ.get("HBLLM_JWT_SECRET", "")
    if secret_key:
        return secret_key
    app = getattr(ws, "app", None)
    for mw in getattr(app, "user_middleware", ()):
        kwargs = getattr(mw, "kwargs", {})
        if isinstance(kwargs, dict) and kwargs.get("secret_key"):
            return str(kwargs["secret_key"])
    return ""


def _resolve_active_workspace() -> HCIRWorkspaceState:
    brain = get_brain()
    services = getattr(brain, "hcir_services", None) if brain is not None else None
    if services is not None:
        _motion_hub.attach_kernel_event_bus(services.event_bus)
        ws = getattr(services, "workspace", None)
        if isinstance(ws, HCIRWorkspaceState):
            return ws
    return HCIRWorkspaceState()


@router.websocket("/studio/motion/ws")
async def motion_websocket(ws: WebSocket) -> None:
    """Bidirectional WebSocket streaming ``motion.patch`` frames and receiving ``motion.input``."""
    origin = ws.headers.get("origin")
    if not _motion_hub.is_origin_allowed(origin):
        await ws.close(code=1008, reason="Disallowed origin")
        return

    token = ws.query_params.get("token", "")
    scene_id = str(ws.query_params.get("scene_id") or "default").strip() or "default"
    unsafe_dev_auth = os.environ.get("HBLLM_UNSAFE_DEV_AUTH", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    token_exp: float | None = None

    if not token and os.environ.get("HBLLM_ENV", "").lower() != "production" and unsafe_dev_auth:
        from hbllm.security.identity_resolver import resolve_sovereign_identity

        tenant_id, _ = resolve_sovereign_identity()
    else:
        if not token:
            await ws.close(code=1008, reason="Missing authentication token")
            return
        secret_key = _resolve_ws_secret(ws)
        if not secret_key:
            await ws.close(code=1011, reason="Server auth not configured")
            return
        decode_kwargs: dict[str, Any] = {
            "algorithms": ["HS256"],
            "options": {"require": ["exp", "tenant_id"]},
        }
        expected_iss = os.environ.get("HBLLM_JWT_ISSUER", "").strip()
        expected_aud = os.environ.get("HBLLM_JWT_AUDIENCE", "").strip()
        if expected_iss:
            decode_kwargs["issuer"] = expected_iss
        if expected_aud:
            decode_kwargs["audience"] = expected_aud
        try:
            payload = pyjwt.decode(token, secret_key, **decode_kwargs)
            tenant_id_raw = payload.get("tenant_id")
            if not tenant_id_raw or not isinstance(tenant_id_raw, str):
                await ws.close(code=1008, reason="Token missing tenant_id")
                return
            tenant_id = tenant_id_raw
            raw_exp = payload.get("exp")
            if raw_exp is not None:
                token_exp = float(raw_exp)
            authorized_scenes = payload.get("authorized_scene_ids")
            if authorized_scenes is None:
                authorized_scenes = payload.get("scene_ids")
            if authorized_scenes is not None:
                if not isinstance(authorized_scenes, (list, tuple)) or scene_id not in [
                    str(s) for s in authorized_scenes
                ]:
                    await ws.close(code=1008, reason="Unauthorized scene_id")
                    return
        except pyjwt.ExpiredSignatureError:
            await ws.close(code=1008, reason="Token expired")
            return
        except pyjwt.InvalidTokenError:
            await ws.close(code=1008, reason="Invalid token")
            return

    await ws.accept()
    _motion_hub.register(tenant_id, scene_id, ws)

    try:
        snapshot = _motion_hub.snapshot_patch(tenant_id, scene_id)
        if snapshot is not None:
            await ws.send_text(json.dumps(snapshot.to_dict()))

        while True:
            raw_msg = await ws.receive_text()
            if token_exp is not None and time.time() >= token_exp:
                await ws.close(code=1008, reason="Token expired mid-session")
                break

            if len(raw_msg.encode("utf-8")) > _motion_hub.max_payload_bytes:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "motion.error",
                            "code": "payload_too_large",
                            "error": (
                                f"Payload exceeds max_payload_bytes={_motion_hub.max_payload_bytes}"
                            ),
                        }
                    )
                )
                continue

            if not _motion_hub.check_rate_limit(ws):
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "motion.error",
                            "code": "rate_limited",
                            "error": "WebSocket message rate limit exceeded",
                        }
                    )
                )
                continue

            try:
                data = json.loads(raw_msg)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({"type": "motion.error", "error": "Invalid JSON"}))
                continue

            if not isinstance(data, dict):
                continue

            msg_type = data.get("type")
            if msg_type == "ping":
                await ws.send_text(json.dumps({"type": "pong", "timestamp": time.time()}))
                continue

            if msg_type == "motion.resync":
                snap = _motion_hub.snapshot_patch(tenant_id, scene_id)
                if snap is not None:
                    await ws.send_text(json.dumps(snap.to_dict()))
                else:
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "motion.resync_ack",
                                "tenant_id": tenant_id,
                                "scene_id": scene_id,
                                "revision": _motion_hub.current_revision(tenant_id, scene_id),
                                "ops": [],
                            }
                        )
                    )
                continue

            try:
                event = MotionInputEvent.from_dict({**data, "scene_id": scene_id})
            except (KeyError, TypeError, ValueError) as exc:
                await ws.send_text(
                    json.dumps({"type": "motion.error", "code": "invalid_event", "error": str(exc)})
                )
                continue

            accepted, reason, needs_resync = _motion_hub.accept_input_event(
                tenant_id, scene_id, event
            )
            if not accepted:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "motion.error",
                            "code": "revision_conflict" if needs_resync else "event_rejected",
                            "error": reason,
                            "needs_resync": needs_resync,
                            "server_revision": _motion_hub.current_revision(tenant_id, scene_id),
                        }
                    )
                )
                if needs_resync:
                    snap = _motion_hub.snapshot_patch(tenant_id, scene_id)
                    if snap is not None:
                        await ws.send_text(json.dumps(snap.to_dict()))
                continue

            seq_num = _motion_hub._committed_event_counts.get((tenant_id, scene_id), 0)
            envelope = event.to_observation_envelope(tenant_id=tenant_id, sequence_number=seq_num)

            if _motion_hub.kernel_event_bus is not None:
                _motion_hub.kernel_event_bus.publish(
                    KernelEvent(
                        event_type=KernelEventType.MOTION_INPUT_RECEIVED,
                        source="studio_motion_ws",
                        data={
                            "tenant_id": tenant_id,
                            "observation_id": envelope.observation_id,
                            **event.to_dict(),
                        },
                    )
                )

            bus = get_bus()
            if bus is not None and hasattr(bus, "publish"):
                with contextlib.suppress(Exception):
                    from hbllm.network.messages import Message, MessageType

                    await bus.publish(
                        "embodied.observation",
                        Message(
                            type=MessageType.EVENT,
                            source_node_id="studio_motion",
                            tenant_id=tenant_id,
                            topic="embodied.observation",
                            payload={
                                "domain": "motion",
                                "observation": envelope.metadata,
                                "observation_id": envelope.observation_id,
                            },
                        ),
                    )

            await ws.send_text(
                json.dumps(
                    {
                        "type": "motion.ack",
                        "scene_id": scene_id,
                        "entity_id": event.entity_id,
                        "event": event.event,
                        "observation_id": envelope.observation_id,
                        "revision": _motion_hub.current_revision(tenant_id, scene_id),
                    }
                )
            )
    except WebSocketDisconnect:
        logger.debug("Motion WS disconnected (%s:%s)", tenant_id, scene_id)
    finally:
        _motion_hub.unregister(tenant_id, scene_id, ws)


@router.post("/studio/motion/patch")
async def push_motion_patch(request: Request, body: MotionPatchRequest) -> dict[str, Any]:
    """Push declarative ``motion.patch`` ops to connected tenant clients."""
    tenant_id = get_tenant_id(request)
    if len(body.ops) > _motion_hub.max_ops_per_patch:
        raise HTTPException(
            status_code=413,
            detail=f"Too many ops ({len(body.ops)} > {_motion_hub.max_ops_per_patch})",
        )
    ops = tuple(MotionPatchOp.from_dict(op) for op in body.ops)
    try:
        origin = MotionEventOrigin(body.event_origin)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid event_origin: {exc}") from exc

    base_rev = int(body.base_revision) if body.base_revision is not None else 0
    target_rev = (base_rev + 1) if body.base_revision is not None else 0
    patch = MotionPatch(
        tenant_id=tenant_id,
        scene_id=body.scene_id,
        seq=0,
        ops=ops,
        sim_branch=body.sim_branch,
        base_revision=base_rev,
        target_revision=target_rev,
        event_origin=origin,
        correlation_id=body.correlation_id,
    )
    try:
        _motion_hub.enqueue_patch(patch, strict_revision=body.base_revision is not None)
    except MotionRevisionConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "revision_conflict",
                "message": str(exc),
                "current_revision": _motion_hub.current_revision(tenant_id, body.scene_id),
            },
        ) from exc
    flushed = await _motion_hub.flush_now(tenant_id, body.scene_id)
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "revision": _motion_hub.current_revision(tenant_id, body.scene_id),
        "flushed_batches": len(flushed),
        "op_count": sum(len(p.ops) for p in flushed),
        "patch": flushed[-1].to_dict() if flushed else patch.to_dict(),
    }


@router.post("/studio/motion/de-render")
async def de_render_motion_clip(request: Request, body: MotionDeRenderRequest) -> dict[str, Any]:
    """De-render kinematic tracks into HCIR motion graph, project to live hub, and verify."""
    tenant_id = get_tenant_id(request)
    tracks = tuple(MotionTrackInput.from_dict(t) for t in body.tracks)
    clip = MotionClipPacket(
        tracks=tracks,
        fps=body.fps,
        scene_id=body.scene_id,
        timestamp_s=body.timestamp_s,
        frame_id=body.frame_id,
    )
    ws = _resolve_active_workspace()
    de_renderer = VideoMotionToSymbolicDeRenderer()

    try:
        de_res = de_renderer.de_render(clip, tenant_id=tenant_id, scene_id=body.scene_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Motion de-render failed: {exc}") from exc

    commit_res = ws.commit_operations(
        de_res.operations,
        author="studio_motion_de_render",
        tenant_id=tenant_id,
    )
    if not commit_res.is_committed:
        raise HTTPException(status_code=422, detail="Symbolic motion commit rejected by verifier")

    patch = _motion_projector.project_diff(
        ws.graph,
        tenant_id=tenant_id,
        scene_id=body.scene_id,
        full=True,
    )
    _motion_hub.enqueue_patch(patch)
    await _motion_hub.flush_now(tenant_id, body.scene_id)

    ver_info: dict[str, Any] | None = None
    if body.verify and tracks:
        ver = _motion_projector.verify_analysis_by_synthesis(
            tracks,
            ws.graph,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            threshold=body.threshold,
        )
        ver_info = {
            "residual": ver.residual,
            "passed": ver.passed,
            "threshold": ver.threshold,
            "metrics": ver.metrics.to_dict() if ver.metrics is not None else None,
        }

    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "observation_node_id": de_res.observation_node_id,
        "entity_ids": de_res.entity_ids,
        "event_ids": de_res.event_ids,
        "tracks_count": de_res.tracks_count,
        "unary_events_count": de_res.unary_events_count,
        "dyadic_events_count": de_res.dyadic_events_count,
        "patch": patch.to_dict(),
        "verification": ver_info,
    }


@router.post("/studio/motion/synthesize")
async def synthesize_motion_track_endpoint(
    request: Request, body: MotionSynthesizeRequest
) -> dict[str, Any]:
    """Reconstruct timestamped trajectory samples for ``entity_id`` from symbolic motion ops."""
    tenant_id = get_tenant_id(request)
    if body.ops is not None:
        patch = MotionPatch(
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            seq=0,
            ops=tuple(MotionPatchOp.from_dict(op) for op in body.ops),
        )
    else:
        snap = _motion_hub.snapshot_patch(tenant_id, body.scene_id)
        if snap is None:
            return {"ok": True, "entity_id": body.entity_id, "keyframes": []}
        patch = snap

    ts_list = body.timestamps or [i * 0.1 for i in range(11)]
    kfs = _motion_projector.synthesize_track(patch, body.entity_id, ts_list)
    return {
        "ok": True,
        "entity_id": body.entity_id,
        "keyframes": [k.to_dict() for k in kfs],
    }


_MOTION_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HBLLM Symbolic Motion &amp; Trajectory Visualizer</title>
<style>
  :root { color-scheme: dark; font-family: ui-sans-serif, system-ui, sans-serif; }
  body { margin: 0; background: #020617; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; gap: 8px; align-items: center; padding: 10px 14px; background: #0f172a; border-bottom: 1px solid #1e293b; }
  canvas { flex: 1; display: block; width: 100%; height: 100%; }
</style>
</head>
<body>
<header>
  <strong>HBLLM Real-Time Symbolic Motion Stream</strong>
  <span id="status">disconnected</span>
</header>
<canvas id="stage" width="800" height="480"></canvas>
<script>
(() => {
  const qs = new URLSearchParams(location.search);
  const sceneId = qs.get("scene_id") || "default";
  const token = qs.get("token") || "";
  const statusEl = document.getElementById("status");
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/studio/motion/ws?scene_id=${encodeURIComponent(sceneId)}&token=${encodeURIComponent(token)}`);
  ws.onopen = () => { statusEl.textContent = "connected (" + sceneId + ")"; };
  ws.onclose = () => { statusEl.textContent = "disconnected"; };
})();
</script>
</body>
</html>
"""


@router.get("/studio/motion", response_class=HTMLResponse)
async def motion_viewer_page() -> HTMLResponse:
    """Serve the self-contained real-time symbolic motion viewer UI."""
    return HTMLResponse(content=_MOTION_HTML)
