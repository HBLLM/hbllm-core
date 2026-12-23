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
import base64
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
from hbllm.hcir.grounding.motion.av_ingestor import (
    SynchronizedAVDeRenderer,
    SynchronizedAVPacket,
)
from hbllm.hcir.grounding.motion.de_renderer import (
    VideoMotionToSymbolicDeRenderer,
    _extract_tracks_from_frames,
)
from hbllm.hcir.grounding.motion.projector import SymbolicMotionProjector
from hbllm.hcir.kernel.event_bus import KernelEvent, KernelEventBus, KernelEventType
from hbllm.hcir.workspace import HCIRWorkspaceState
from hbllm.serving.studio.helpers import (
    ensure_studio_hubs_attached,
    get_bus,
    get_tenant_id,
    resolve_studio_workspace,
)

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
    """Request body for Trajectory Tracks or PNG frames -> Symbolic Motion Graph -> Live Hub."""

    tracks: list[dict[str, Any]] = Field(default_factory=list)
    frames_png_b64: list[dict[str, Any] | str] = Field(default_factory=list)
    fps: float = 10.0
    scene_id: str = "default"
    frame_id: str = "world_2d"
    timestamp_s: float = 0.0
    verify: bool = True
    threshold: float = 0.20


class MotionAVDeRenderRequest(BaseModel):
    """Request body for synchronized PNG frames + PCM16 WAV (+ speech) -> A/V HCIR + live hubs."""

    frames_png_b64: list[dict[str, Any] | str] = Field(default_factory=list)
    wav_b64: str = ""
    speech_spans: list[dict[str, Any]] = Field(default_factory=list)
    fps: float = 10.0
    scene_id: str = "default"
    frame_id: str = "world_2d"
    timestamp_s: float = 0.0
    max_temporal_gap_s: float = 2.0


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


def _resolve_active_workspace(tenant_id: str) -> HCIRWorkspaceState:
    return resolve_studio_workspace(tenant_id)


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
    ensure_studio_hubs_attached()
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


def _decode_b64_payload(raw: str, *, label: str) -> bytes:
    cleaned = raw.strip()
    if "," in cleaned and cleaned.startswith("data:"):
        cleaned = cleaned.split(",", 1)[1]
    try:
        return base64.b64decode(cleaned, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 {label}: {exc}") from exc


def _decode_frames_png_b64(
    items: list[dict[str, Any] | str], *, fps: float
) -> tuple[tuple[float, bytes], ...]:
    dt = 1.0 / max(1.0, float(fps))
    decoded: list[tuple[float, bytes]] = []
    for idx, item in enumerate(items):
        if isinstance(item, dict):
            t_s = float(item.get("t_s", idx * dt))
            b64_val = str(item.get("png_b64") or item.get("data") or "")
        else:
            t_s = idx * dt
            b64_val = str(item)
        decoded.append((t_s, _decode_b64_payload(b64_val, label=f"frame[{idx}]")))
    return tuple(decoded)


@router.post("/studio/motion/de-render")
async def de_render_motion_clip(request: Request, body: MotionDeRenderRequest) -> dict[str, Any]:
    """De-render kinematic tracks or PNG frames into HCIR motion graph, project to live hub, and verify."""
    tenant_id = get_tenant_id(request)
    tracks = tuple(MotionTrackInput.from_dict(t) for t in body.tracks)
    frames_png = (
        _decode_frames_png_b64(body.frames_png_b64, fps=body.fps) if body.frames_png_b64 else ()
    )
    clip = MotionClipPacket(
        tracks=tracks,
        frames_png=frames_png,
        fps=body.fps,
        scene_id=body.scene_id,
        timestamp_s=body.timestamp_s,
        frame_id=body.frame_id,
    )
    de_renderer = VideoMotionToSymbolicDeRenderer()

    try:
        de_res = de_renderer.de_render(clip, tenant_id=tenant_id, scene_id=body.scene_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Motion de-render failed: {exc}") from exc

    from hbllm.serving.auth import extract_principal_context
    from hbllm.serving.studio.helpers import (
        commit_studio_request_operations_async,
        read_studio_snapshot_on_tenant,
    )

    commit_res = await commit_studio_request_operations_async(
        de_res.operations,
        tenant_id=tenant_id,
        request=request,
        author="studio_motion_de_render",
        capability_name="studio.motion.de_render",
    )
    if not commit_res.is_committed:
        raise HTTPException(status_code=422, detail="Symbolic motion commit rejected by verifier")

    eval_tracks: tuple[MotionTrackInput, ...] = tracks
    if body.verify and not eval_tracks and frames_png:
        eval_tracks = tuple(
            _extract_tracks_from_frames(frames_png, scene_id=body.scene_id, use_native=True)
        )

    def _project_and_verify(_sys: Any, frozen: Any, _p: Any) -> tuple[Any, dict[str, Any] | None]:
        p_out = _motion_projector.project_diff(
            frozen,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            full=True,
        )
        v_info: dict[str, Any] | None = None
        if body.verify and eval_tracks:
            ver = _motion_projector.verify_analysis_by_synthesis(
                eval_tracks,
                frozen,
                tenant_id=tenant_id,
                scene_id=body.scene_id,
                threshold=body.threshold,
            )
            v_info = {
                "residual": ver.residual,
                "passed": ver.passed,
                "threshold": ver.threshold,
                "metrics": ver.metrics.to_dict() if ver.metrics is not None else None,
            }
        return p_out, v_info

    caller_principal = extract_principal_context(request)
    patch, ver_info = await read_studio_snapshot_on_tenant(
        tenant_id, caller_principal, _project_and_verify
    )
    _motion_hub.enqueue_patch(patch)
    await _motion_hub.flush_now(tenant_id, body.scene_id)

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


@router.post("/studio/motion/de-render-av")
async def de_render_synchronized_av(
    request: Request, body: MotionAVDeRenderRequest
) -> dict[str, Any]:
    """De-render synchronized video PNG frames + WAV (+ speech spans), bind A/V edges, and stream hubs."""
    tenant_id = get_tenant_id(request)
    frames_png = (
        _decode_frames_png_b64(body.frames_png_b64, fps=body.fps) if body.frames_png_b64 else ()
    )
    wav_bytes = _decode_b64_payload(body.wav_b64, label="wav_b64") if body.wav_b64.strip() else b""
    pkt = SynchronizedAVPacket(
        frames_png=frames_png,
        wav_bytes=wav_bytes,
        fps=body.fps,
        scene_id=body.scene_id,
        timestamp_s=body.timestamp_s,
        frame_id=body.frame_id,
    )
    ws = _resolve_active_workspace(tenant_id)
    try:
        res = SynchronizedAVDeRenderer().de_render_and_commit(
            ws,
            pkt,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            speech_spans=body.speech_spans,
            max_temporal_gap_s=body.max_temporal_gap_s,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"Synchronized A/V de-render failed: {exc}"
        ) from exc

    mot_patch = _motion_projector.project_diff(
        ws.graph,
        tenant_id=tenant_id,
        scene_id=body.scene_id,
        full=True,
    )
    _motion_hub.enqueue_patch(mot_patch)
    await _motion_hub.flush_now(tenant_id, body.scene_id)

    aud_patch_dict: dict[str, Any] | None = None
    if res.audio_result is not None:
        from hbllm.hcir.grounding.audio.projector import SymbolicAudioProjector
        from hbllm.serving.studio.soundscape import get_soundscape_hub

        aud_patch = SymbolicAudioProjector().project_diff(
            ws.graph,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            full=True,
        )
        aud_hub = get_soundscape_hub()
        aud_hub.enqueue_patch(aud_patch)
        await aud_hub.flush_now(tenant_id, body.scene_id)
        aud_patch_dict = aud_patch.to_dict()

    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "motion_observation_id": res.motion_result.observation_node_id,
        "entity_ids": res.motion_result.entity_ids,
        "motion_event_ids": res.motion_result.event_ids,
        "audio_observation_id": (
            res.audio_result.observation_node_id if res.audio_result is not None else None
        ),
        "audio_event_ids": res.audio_result.event_ids if res.audio_result is not None else [],
        "speech_event_ids": (
            res.audio_result.speech_event_ids if res.audio_result is not None else []
        ),
        "correlations_count": res.correlations_count,
        "motion_patch": mot_patch.to_dict(),
        "audio_patch": aud_patch_dict,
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
  const canvas = document.getElementById("stage");
  const ctx = canvas.getContext("2d");
  const entities = new Map();
  let serverRevision = 0;
  let clockStartMs = performance.now();
  let reqSeq = 0;

  function evalMotionNode(mnode, relT) {
    if (!mnode) return { x: 0, y: 0, rot: 0 };
    const start = Number(mnode.start_s || 0);
    const dt = Math.max(0, relT - start);
    const op = String(mnode.op || "rest");
    const x0 = Number(mnode.x0 || 0);
    const y0 = Number(mnode.y0 || 0);
    const rot0 = Number(mnode.rot0 || 0);
    if (op === "orbit") {
      const ang = Number(mnode.phase_rad || 0) + Number(mnode.omega || 1) * dt;
      const r = Number(mnode.radius || 30);
      return { x: x0 + r * Math.cos(ang), y: y0 + r * Math.sin(ang), rot: ang + Math.PI * 0.5 };
    }
    if (op === "oscillate") {
      const s = Math.sin(2 * Math.PI * Number(mnode.freq_hz || 1) * dt + Number(mnode.phase_rad || 0));
      const amp = Number(mnode.amplitude || 20);
      return {
        x: x0 + amp * s * Number(mnode.axis_x || 1),
        y: y0 + amp * s * Number(mnode.axis_y || 0),
        rot: rot0,
      };
    }
    if (op === "rotate") {
      return { x: x0, y: y0, rot: rot0 + Number(mnode.omega || 0) * dt };
    }
    if (op === "translate" || op === "impulse") {
      return {
        x: x0 + Number(mnode.vx || 0) * dt + 0.5 * Number(mnode.ax || 0) * dt * dt,
        y: y0 + Number(mnode.vy || 0) * dt + 0.5 * Number(mnode.ay || 0) * dt * dt,
        rot: rot0 + Number(mnode.omega || 0) * dt,
      };
    }
    return { x: x0, y: y0, rot: rot0 };
  }

  function applyPatch(patch) {
    if (typeof patch.target_revision === "number") {
      serverRevision = patch.target_revision;
    }
    const ops = Array.isArray(patch.ops) ? patch.ops : [];
    for (const op of ops) {
      if (op.op === "clear") {
        entities.clear();
        clockStartMs = performance.now();
      } else if (op.op === "remove" && op.id) {
        entities.delete(op.id);
      } else if ((op.op === "upsert" || op.op === "transform") && op.id) {
        const prev = entities.get(op.id);
        entities.set(op.id, {
          id: op.id,
          entity_id: op.entity_id || (prev ? prev.entity_id : op.id),
          node: op.node || (prev ? prev.node : null),
          trail: prev ? prev.trail : [],
        });
      }
    }
  }

  function drawFrame() {
    ctx.fillStyle = "#020617";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    const relT = (performance.now() - clockStartMs) / 1000.0;
    for (const item of entities.values()) {
      const pose = evalMotionNode(item.node, relT % 4.0);
      item.trail.push({ x: pose.x, y: pose.y });
      if (item.trail.length > 48) item.trail.shift();

      if (item.trail.length >= 2) {
        ctx.strokeStyle = "rgba(56, 189, 248, 0.45)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(item.trail[0].x, item.trail[0].y);
        for (let i = 1; i < item.trail.length; i++) {
          ctx.lineTo(item.trail[i].x, item.trail[i].y);
        }
        ctx.stroke();
      }

      ctx.fillStyle = "#38bdf8";
      ctx.beginPath();
      ctx.arc(pose.x, pose.y, 7, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(pose.x, pose.y);
      ctx.lineTo(pose.x + 14 * Math.cos(pose.rot), pose.y + 14 * Math.sin(pose.rot));
      ctx.stroke();

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "12px ui-monospace, monospace";
      ctx.fillText(String(item.entity_id || item.id), pose.x + 10, pose.y - 8);
    }
    requestAnimationFrame(drawFrame);
  }
  requestAnimationFrame(drawFrame);

  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/studio/motion/ws?scene_id=${encodeURIComponent(sceneId)}&token=${encodeURIComponent(token)}`);
  ws.onopen = () => { statusEl.textContent = "connected (" + sceneId + ")"; };
  ws.onclose = () => { statusEl.textContent = "disconnected"; };
  ws.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === "motion.patch") applyPatch(msg);
    } catch (_) {}
  };

  canvas.addEventListener("pointerdown", (ev) => {
    if (ws.readyState !== WebSocket.OPEN) return;
    const rect = canvas.getBoundingClientRect();
    const x = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * canvas.width;
    const y = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * canvas.height;
    reqSeq += 1;
    ws.send(JSON.stringify({
      type: "motion.input",
      scene_id: sceneId,
      entity_id: Array.from(entities.keys())[0] || "pointer",
      event: "nudge",
      x,
      y,
      event_origin: "user_input",
      base_revision: serverRevision,
      correlation_id: "ui_" + reqSeq,
    }));
  });
})();
</script>
</body>
</html>
"""


@router.get("/studio/motion", response_class=HTMLResponse)
async def motion_viewer_page() -> HTMLResponse:
    """Serve the self-contained real-time symbolic motion viewer UI."""
    return HTMLResponse(content=_MOTION_HTML)
