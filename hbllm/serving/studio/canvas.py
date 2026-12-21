"""Real-Time Bidirectional Graphics Canvas Hub, WebSocket Stream & Studio Viewer.

Provides:
- ``CanvasSessionHub``: Tenant- and scene-isolated WebSocket hub with op coalescing
  (30 Hz frame batching) and ``KernelEventBus`` bridge.
- ``WS /studio/canvas/ws``: Fail-closed JWT-authenticated bi-directional WebSocket
  streaming ``canvas.patch`` frames down and ``canvas.input`` events up.
- ``POST /studio/canvas/patch``: Push declarative ``ScenePatch`` operations.
- ``POST /studio/canvas/de-render``: De-render an image (+ optional OCR regions)
  into HCIR symbolic entities, commit transactionally, project to live canvas,
  and run optional analysis-by-synthesis residual verification.
- ``GET /studio/canvas``: Self-contained HTML5 ``<canvas>`` Studio viewer.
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

from hbllm.hcir.grounding.contracts.scene import (
    CanvasEventOrigin,
    CanvasInputEvent,
    ScenePatch,
    ScenePatchOp,
    ScenePatchOpType,
    SceneViewport,
)
from hbllm.hcir.grounding.scene.de_renderer import ImageToSymbolicDeRenderer
from hbllm.hcir.grounding.scene.projector import SymbolicSceneProjector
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


class CanvasRevisionConflictError(ValueError):
    """Raised when an incoming canvas patch or input has a stale ``base_revision``."""


class CanvasPatchRequest(BaseModel):
    """Request body for pushing declarative ``canvas.patch`` operations."""

    scene_id: str = "default"
    sim_branch: str = "main"
    viewport: dict[str, Any] | None = None
    ops: list[dict[str, Any]] = Field(default_factory=list)
    base_revision: int | None = None
    event_origin: str = CanvasEventOrigin.HCIR_PROJECTION.value
    correlation_id: str = ""


class CanvasDeRenderRequest(BaseModel):
    """Request body for Image + OCR -> Symbolic Graph -> Live Canvas."""

    image_b64: str
    scene_id: str = "default"
    ocr_regions: list[dict[str, Any]] = Field(default_factory=list)
    color_tolerance: int = 24
    min_area: int = 16
    max_regions: int = 128
    verify: bool = True
    threshold: float = 0.22


def _coalesce_ops(
    existing: list[ScenePatchOp], incoming: tuple[ScenePatchOp, ...]
) -> list[ScenePatchOp]:
    """Merge rapid ops by entity ID so fast simulation loops do not flood clients."""
    ops = list(existing)
    for op in incoming:
        if op.op == ScenePatchOpType.CLEAR:
            ops = [op]
            continue
        if op.op == ScenePatchOpType.CAMERA:
            ops = [o for o in ops if o.op != ScenePatchOpType.CAMERA]
            ops.append(op)
            continue
        if not op.id:
            ops.append(op)
            continue

        if op.op == ScenePatchOpType.UPSERT:
            ops = [o for o in ops if o.id != op.id]
            ops.append(op)
        elif op.op == ScenePatchOpType.TRANSFORM:
            merged_in_place = False
            new_ops: list[ScenePatchOp] = []
            for prev in ops:
                if prev.id == op.id and prev.op == ScenePatchOpType.UPSERT:
                    new_ops.append(
                        ScenePatchOp(
                            op=ScenePatchOpType.UPSERT,
                            id=prev.id,
                            z=prev.z,
                            pose=op.pose,
                            node=prev.node,
                        )
                    )
                    merged_in_place = True
                elif prev.id == op.id and prev.op == ScenePatchOpType.TRANSFORM:
                    continue
                else:
                    new_ops.append(prev)
            if not merged_in_place:
                new_ops.append(op)
            ops = new_ops
        elif op.op == ScenePatchOpType.REMOVE:
            ops = [o for o in ops if o.id != op.id]
            ops.append(op)
    return ops


class CanvasSessionHub:
    """Tenant-scoped WebSocket hub with 30 Hz delta coalescing and revision consistency."""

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
        self._pending: dict[tuple[str, str], list[ScenePatchOp]] = defaultdict(list)
        self._pending_meta: dict[tuple[str, str], tuple[CanvasEventOrigin, str]] = {}
        self._viewports: dict[tuple[str, str], SceneViewport] = {}
        self._branches: dict[tuple[str, str], str] = {}
        self._seq: dict[tuple[str, str], int] = defaultdict(int)
        self._revisions: dict[tuple[str, str], int] = defaultdict(int)
        self._flushed_revisions: dict[tuple[str, str], int] = defaultdict(int)
        self._committed_event_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._seen_correlations: dict[tuple[str, str], deque[str]] = defaultdict(
            lambda: deque(maxlen=512)
        )
        self._ws_rate_windows: dict[int, deque[float]] = defaultdict(deque)
        self._materialized: dict[tuple[str, str], dict[str, ScenePatchOp]] = defaultdict(dict)
        self._resnapshot_required: set[tuple[str, str]] = set()
        self._flush_task: asyncio.Task[None] | None = None
        self._attached_buses: set[int] = set()
        self._kernel_bus: KernelEventBus | None = None

    @property
    def max_payload_bytes(self) -> int:
        return self._max_payload_bytes

    @property
    def max_ops_per_patch(self) -> int:
        return self._max_ops_per_patch

    @property
    def max_pending_ops(self) -> int:
        return self._max_pending_ops

    def current_revision(self, tenant_id: str, scene_id: str) -> int:
        """Return the latest committed/accepted revision for ``(tenant_id, scene_id)``."""
        return self._revisions.get((tenant_id, scene_id), 0)

    def is_origin_allowed(self, origin: str | None) -> bool:
        """Validate WebSocket ``Origin`` header against ``HBLLM_WS_ALLOWED_ORIGINS``."""
        raw_allow = os.environ.get("HBLLM_WS_ALLOWED_ORIGINS", "").strip()
        if not raw_allow:
            return True
        allowed = {item.strip().rstrip("/") for item in raw_allow.split(",") if item.strip()}
        if not origin:
            return False
        return origin.strip().rstrip("/") in allowed

    def check_rate_limit(self, ws: WebSocket, now: float | None = None) -> bool:
        """Return False if ``ws`` exceeded ``max_messages_per_second`` within a 1 s sliding window."""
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
        self, tenant_id: str, scene_id: str, event: CanvasInputEvent
    ) -> tuple[bool, str, bool]:
        """Validate feedback-loop origin, correlation deduplication, and revision currency.

        Returns ``(accepted, reason, needs_resync)``.
        """
        if event.event_origin != CanvasEventOrigin.USER_INPUT:
            return (
                False,
                f"Rejected non-user event_origin={event.event_origin.value} on canvas.input",
                False,
            )

        key = (tenant_id, scene_id)
        if event.correlation_id:
            seen = self._seen_correlations[key]
            if event.correlation_id in seen:
                return (
                    False,
                    f"Duplicate correlation_id={event.correlation_id}",
                    False,
                )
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
        """Bridge ``KernelEventType.CANVAS_PATCH_EMITTED`` events into connected clients."""
        self._kernel_bus = event_bus
        if id(event_bus) in self._attached_buses:
            return
        self._attached_buses.add(id(event_bus))
        event_bus.subscribe(KernelEventType.CANVAS_PATCH_EMITTED, self._on_kernel_patch)

    def _on_kernel_patch(self, event: KernelEvent) -> None:
        data = event.data or {}
        patch = ScenePatch.from_dict(data)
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

    def subscriber_count(self, tenant_id: str | None = None, scene_id: str | None = None) -> int:
        if tenant_id is not None and scene_id is not None:
            return len(self._subscribers.get((tenant_id, scene_id), ()))
        return sum(len(s) for s in self._subscribers.values())

    def enqueue_patch(self, patch: ScenePatch, *, strict_revision: bool = False) -> None:
        if len(patch.ops) > self._max_ops_per_patch:
            raise ValueError(
                f"Patch op count {len(patch.ops)} exceeds max_ops_per_patch={self._max_ops_per_patch}"
            )

        key = (patch.tenant_id, patch.scene_id)
        current_rev = self._revisions.get(key, 0)
        is_full_reset = bool(
            patch.ops and patch.ops[0].op == ScenePatchOpType.CLEAR and patch.base_revision == 0
        )
        if (
            strict_revision or patch.base_revision > 0 or patch.target_revision > 0
        ) and not is_full_reset:
            if patch.base_revision != current_rev:
                raise CanvasRevisionConflictError(
                    f"Revision conflict for {patch.tenant_id}:{patch.scene_id}: "
                    f"expected base_revision={current_rev}, got {patch.base_revision}"
                )

        self._viewports[key] = patch.viewport
        self._branches[key] = patch.sim_branch
        if is_full_reset:
            self._resnapshot_required.discard(key)
        coalesced = _coalesce_ops(self._pending.get(key, []), patch.ops)
        if len(coalesced) > self._max_pending_ops:
            self._resnapshot_required.add(key)
            if coalesced and coalesced[0].op == ScenePatchOpType.CLEAR:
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
            if op.op == ScenePatchOpType.CLEAR:
                mat.clear()
            elif op.op == ScenePatchOpType.REMOVE and op.id:
                mat.pop(op.id, None)
            elif op.op == ScenePatchOpType.UPSERT and op.id:
                mat[op.id] = op
            elif op.op == ScenePatchOpType.TRANSFORM and op.id and op.id in mat:
                prev = mat[op.id]
                mat[op.id] = ScenePatchOp(
                    op=ScenePatchOpType.UPSERT,
                    id=prev.id,
                    z=prev.z,
                    pose=op.pose,
                    node=prev.node,
                )

    def snapshot_patch(self, tenant_id: str, scene_id: str) -> ScenePatch | None:
        key = (tenant_id, scene_id)
        mat = self._materialized.get(key)
        if not mat:
            return None
        rev = self._revisions.get(key, 0)
        return ScenePatch(
            tenant_id=tenant_id,
            scene_id=scene_id,
            seq=self._seq.get(key, 0),
            ops=(
                ScenePatchOp(op=ScenePatchOpType.CLEAR),
                *sorted(mat.values(), key=lambda o: (o.z, o.id)),
            ),
            viewport=self._viewports.get(key, SceneViewport()),
            sim_branch=self._branches.get(key, "main"),
            base_revision=0,
            target_revision=rev,
            event_origin=CanvasEventOrigin.HCIR_PROJECTION,
        )

    async def flush_now(
        self, tenant_id: str | None = None, scene_id: str | None = None
    ) -> list[ScenePatch]:
        """Broadcast pending coalesced patches immediately and return emitted patches."""
        if tenant_id is not None and scene_id is not None:
            keys = [(tenant_id, scene_id)]
        else:
            keys = list(self._pending.keys())

        emitted: list[ScenePatch] = []
        for key in keys:
            ops = self._pending.pop(key, [])
            resnapshot = key in self._resnapshot_required
            self._resnapshot_required.discard(key)
            if not ops and not resnapshot:
                continue
            if resnapshot:
                mat = self._materialized.get(key, {})
                ops = [
                    ScenePatchOp(op=ScenePatchOpType.CLEAR),
                    *sorted(mat.values(), key=lambda o: (o.z, o.id)),
                ]
            origin, corr_id = self._pending_meta.pop(key, (CanvasEventOrigin.HCIR_PROJECTION, ""))
            self._seq[key] += 1
            base_rev = self._flushed_revisions.get(key, 0)
            target_rev = max(base_rev + 1, self._revisions.get(key, 0))
            self._flushed_revisions[key] = target_rev
            if self._revisions.get(key, 0) < target_rev:
                self._revisions[key] = target_rev

            patch = ScenePatch(
                tenant_id=key[0],
                scene_id=key[1],
                seq=self._seq[key],
                ops=tuple(ops),
                viewport=self._viewports.get(key, SceneViewport()),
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
                    logger.debug("Canvas WS send failed (%s:%s): %s", key[0], key[1], exc)
                    dead.append(ws)
            for ws in dead:
                self.unregister(key[0], key[1], ws)
        return emitted

    def clear_all(self) -> None:
        self._subscribers.clear()
        self._pending.clear()
        self._pending_meta.clear()
        self._viewports.clear()
        self._branches.clear()
        self._seq.clear()
        self._revisions.clear()
        self._flushed_revisions.clear()
        self._committed_event_counts.clear()
        self._seen_correlations.clear()
        self._ws_rate_windows.clear()
        self._materialized.clear()
        self._resnapshot_required.clear()


_canvas_hub = CanvasSessionHub()
_canvas_projector = SymbolicSceneProjector()


def get_canvas_hub() -> CanvasSessionHub:
    """Return the shared Studio ``CanvasSessionHub`` singleton."""
    return _canvas_hub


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
    """Return the tenant-scoped HCIR workspace."""
    _canvas_hub  # keep hub referenced alongside helpers
    return resolve_studio_workspace(tenant_id)


@router.websocket("/studio/canvas/ws")
async def canvas_websocket(ws: WebSocket) -> None:
    """Bidirectional WebSocket streaming ``canvas.patch`` frames and receiving ``canvas.input``."""
    origin = ws.headers.get("origin")
    if not _canvas_hub.is_origin_allowed(origin):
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
    _canvas_hub.register(tenant_id, scene_id, ws)

    try:
        snapshot = _canvas_hub.snapshot_patch(tenant_id, scene_id)
        if snapshot is not None:
            await ws.send_text(json.dumps(snapshot.to_dict()))

        while True:
            raw_msg = await ws.receive_text()
            if token_exp is not None and time.time() >= token_exp:
                await ws.close(code=1008, reason="Token expired mid-session")
                break

            if len(raw_msg.encode("utf-8")) > _canvas_hub.max_payload_bytes:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "canvas.error",
                            "code": "payload_too_large",
                            "error": (
                                f"Payload exceeds max_payload_bytes={_canvas_hub.max_payload_bytes}"
                            ),
                        }
                    )
                )
                continue

            if not _canvas_hub.check_rate_limit(ws):
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "canvas.error",
                            "code": "rate_limited",
                            "error": "WebSocket message rate limit exceeded",
                        }
                    )
                )
                continue

            try:
                data = json.loads(raw_msg)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({"type": "canvas.error", "error": "Invalid JSON"}))
                continue

            if not isinstance(data, dict):
                continue

            msg_type = data.get("type")
            if msg_type == "ping":
                await ws.send_text(json.dumps({"type": "pong", "timestamp": time.time()}))
                continue

            if msg_type == "canvas.resync":
                snap = _canvas_hub.snapshot_patch(tenant_id, scene_id)
                if snap is not None:
                    await ws.send_text(json.dumps(snap.to_dict()))
                else:
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "canvas.resync_ack",
                                "tenant_id": tenant_id,
                                "scene_id": scene_id,
                                "revision": _canvas_hub.current_revision(tenant_id, scene_id),
                                "ops": [],
                            }
                        )
                    )
                continue

            try:
                event = CanvasInputEvent.from_dict({**data, "scene_id": scene_id})
            except (KeyError, TypeError, ValueError) as exc:
                await ws.send_text(
                    json.dumps({"type": "canvas.error", "code": "invalid_event", "error": str(exc)})
                )
                continue

            accepted, reason, needs_resync = _canvas_hub.accept_input_event(
                tenant_id, scene_id, event
            )
            if not accepted:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "canvas.error",
                            "code": "revision_conflict" if needs_resync else "event_rejected",
                            "error": reason,
                            "needs_resync": needs_resync,
                            "server_revision": _canvas_hub.current_revision(tenant_id, scene_id),
                        }
                    )
                )
                if needs_resync:
                    snap = _canvas_hub.snapshot_patch(tenant_id, scene_id)
                    if snap is not None:
                        await ws.send_text(json.dumps(snap.to_dict()))
                continue

            seq_num = _canvas_hub._committed_event_counts.get((tenant_id, scene_id), 0)
            envelope = event.to_observation_envelope(tenant_id=tenant_id, sequence_number=seq_num)

            if _canvas_hub.kernel_event_bus is not None:
                _canvas_hub.kernel_event_bus.publish(
                    KernelEvent(
                        event_type=KernelEventType.CANVAS_INPUT_RECEIVED,
                        source="studio_canvas_ws",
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
                            source_node_id="studio_canvas",
                            tenant_id=tenant_id,
                            topic="embodied.observation",
                            payload={
                                "domain": "canvas",
                                "observation": envelope.metadata,
                                "observation_id": envelope.observation_id,
                            },
                        ),
                    )

            await ws.send_text(
                json.dumps(
                    {
                        "type": "canvas.ack",
                        "scene_id": scene_id,
                        "event": event.event,
                        "observation_id": envelope.observation_id,
                        "revision": _canvas_hub.current_revision(tenant_id, scene_id),
                    }
                )
            )
    except WebSocketDisconnect:
        logger.debug("Canvas WS disconnected (%s:%s)", tenant_id, scene_id)
    finally:
        _canvas_hub.unregister(tenant_id, scene_id, ws)


@router.post("/studio/canvas/patch")
async def push_canvas_patch(request: Request, body: CanvasPatchRequest) -> dict[str, Any]:
    """Push declarative ``canvas.patch`` ops to connected tenant clients."""
    tenant_id = get_tenant_id(request)
    if len(body.ops) > _canvas_hub.max_ops_per_patch:
        raise HTTPException(
            status_code=413,
            detail=f"Too many ops ({len(body.ops)} > {_canvas_hub.max_ops_per_patch})",
        )
    vp = SceneViewport.from_dict(body.viewport) if body.viewport else SceneViewport()
    ops = tuple(ScenePatchOp.from_dict(op) for op in body.ops)
    try:
        origin = CanvasEventOrigin(body.event_origin)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid event_origin: {exc}") from exc

    base_rev = int(body.base_revision) if body.base_revision is not None else 0
    target_rev = (base_rev + 1) if body.base_revision is not None else 0
    patch = ScenePatch(
        tenant_id=tenant_id,
        scene_id=body.scene_id,
        seq=0,
        ops=ops,
        viewport=vp,
        sim_branch=body.sim_branch,
        base_revision=base_rev,
        target_revision=target_rev,
        event_origin=origin,
        correlation_id=body.correlation_id,
    )
    try:
        _canvas_hub.enqueue_patch(patch, strict_revision=body.base_revision is not None)
    except CanvasRevisionConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "revision_conflict",
                "message": str(exc),
                "current_revision": _canvas_hub.current_revision(tenant_id, body.scene_id),
            },
        ) from exc
    flushed = await _canvas_hub.flush_now(tenant_id, body.scene_id)
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "revision": _canvas_hub.current_revision(tenant_id, body.scene_id),
        "flushed_batches": len(flushed),
        "op_count": sum(len(p.ops) for p in flushed),
        "patch": flushed[-1].to_dict() if flushed else patch.to_dict(),
    }


@router.post("/studio/canvas/de-render")
async def de_render_to_canvas(request: Request, body: CanvasDeRenderRequest) -> dict[str, Any]:
    """De-render an image (+ OCR regions) into HCIR, project to canvas, and optionally verify."""
    tenant_id = get_tenant_id(request)
    raw_b64 = body.image_b64.strip()
    if "," in raw_b64 and raw_b64.startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        image_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    de_renderer = ImageToSymbolicDeRenderer()
    try:
        de_res = de_renderer.de_render(
            image_bytes,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            ocr_regions=body.ocr_regions,
            color_tolerance=body.color_tolerance,
            min_area=body.min_area,
            max_regions=body.max_regions,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"De-render failed: {exc}") from exc

    from hbllm.serving.studio.helpers import (
        commit_studio_request_operations_async,
        read_studio_snapshot_on_tenant,
    )

    commit_res = await commit_studio_request_operations_async(
        de_res.operations,
        tenant_id=tenant_id,
        request=request,
        author="studio_canvas_de_render",
        capability_name="studio.canvas.de_render",
    )
    if not commit_res.is_committed:
        raise HTTPException(status_code=422, detail="Symbolic graph commit rejected by verifier")

    def _project_and_verify(_sys: Any, frozen: Any, _p: Any) -> tuple[Any, dict[str, Any] | None]:
        p_out = _canvas_projector.project_diff(
            frozen,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            viewport=SceneViewport(
                w=float(de_res.image_size[0]),
                h=float(de_res.image_size[1]),
                bg=de_res.background_hex,
            ),
            full=True,
        )
        v_info: dict[str, Any] | None = None
        if body.verify:
            ver = _canvas_projector.verify_analysis_by_synthesis(
                image_bytes,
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

    from hbllm.serving.auth import resolve_authenticated_principal

    caller_pid = resolve_authenticated_principal(request, tenant_id)
    patch, verification_info = await read_studio_snapshot_on_tenant(
        tenant_id, caller_pid, _project_and_verify
    )
    _canvas_hub.enqueue_patch(patch)
    await _canvas_hub.flush_now(tenant_id, body.scene_id)

    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "observation_node_id": de_res.observation_node_id,
        "entity_ids": de_res.entity_ids,
        "text_entity_ids": de_res.text_entity_ids,
        "primitives_count": de_res.primitives_count,
        "ocr_count": de_res.ocr_count,
        "image_size": list(de_res.image_size),
        "patch": patch.to_dict(),
        "verification": verification_info,
    }


_CANVAS_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HBLLM Symbolic Canvas</title>
<style>
  :root { color-scheme: dark; font-family: ui-sans-serif, system-ui, sans-serif; }
  body { margin: 0; background: #020617; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; gap: 8px; align-items: center; padding: 10px 14px; background: #0f172a; border-bottom: 1px solid #1e293b; flex-wrap: wrap; }
  input, button { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  button { cursor: pointer; background: #2563eb; border-color: #3b82f6; font-weight: 600; }
  button.secondary { background: #1e293b; border-color: #475569; }
  main { position: relative; flex: 1; display: flex; overflow: hidden; }
  canvas { flex: 1; display: block; width: 100%; height: 100%; cursor: crosshair; }
  aside { width: 300px; background: #0f172a; border-left: 1px solid #1e293b; padding: 12px; overflow-y: auto; font-size: 12px; }
  pre { white-space: pre-wrap; word-break: break-word; background: #020617; padding: 8px; border-radius: 6px; border: 1px solid #1e293b; }
  .pill { padding: 3px 8px; border-radius: 999px; background: #1e293b; font-size: 11px; }
</style>
</head>
<body>
<header>
  <strong>HBLLM Real-Time Symbolic Canvas</strong>
  <input id="sceneInput" value="default" placeholder="scene_id" style="width:110px" />
  <input id="tokenInput" type="password" placeholder="JWT token (optional in dev)" style="width:220px" />
  <button id="connectBtn">Connect WS</button>
  <input id="fileInput" type="file" accept="image/*" style="display:none" />
  <button id="uploadBtn" class="secondary">De-render Image</button>
  <span id="statusPill" class="pill">disconnected</span>
</header>
<main>
  <canvas id="sceneCanvas"></canvas>
  <aside>
    <div><strong>Entities:</strong> <span id="entityCount">0</span></div>
    <div><strong>Last seq:</strong> <span id="seqNum">0</span></div>
    <div><strong>Last Event / Residual:</strong></div>
    <pre id="logBox">Ready.</pre>
  </aside>
</main>
<script>
const canvas = document.getElementById('sceneCanvas');
const ctx = canvas.getContext('2d');
const statusPill = document.getElementById('statusPill');
const entityCountEl = document.getElementById('entityCount');
const seqNumEl = document.getElementById('seqNum');
const logBox = document.getElementById('logBox');
const sceneInput = document.getElementById('sceneInput');
const tokenInput = document.getElementById('tokenInput');

const urlParams = new URLSearchParams(window.location.search);
if (urlParams.get('token')) tokenInput.value = urlParams.get('token');
if (urlParams.get('scene_id')) sceneInput.value = urlParams.get('scene_id');

let ws = null;
let viewport = { w: 1280, h: 720, bg: '#0f172a' };
let camera = { x: 0, y: 0, zoom: 1 };
const entities = new Map();

function resizeCanvas() {
  canvas.width = canvas.clientWidth * (window.devicePixelRatio || 1);
  canvas.height = canvas.clientHeight * (window.devicePixelRatio || 1);
  render();
}
window.addEventListener('resize', resizeCanvas);

function applyStyle(style) {
  if (!style) return;
  ctx.globalAlpha = style.opacity ?? 1;
  ctx.fillStyle = style.fill || (style.rgba ? `rgba(${style.rgba.join(',')})` : 'transparent');
  ctx.strokeStyle = style.stroke || 'transparent';
  ctx.lineWidth = style.stroke_width || 1;
}

function drawShape(node) {
  if (!node) return;
  ctx.save();
  const tf = node.transform;
  if (tf) {
    ctx.translate(tf.tx || 0, tf.ty || 0);
    if (tf.rot) ctx.rotate(tf.rot);
    ctx.scale(tf.sx ?? 1, tf.sy ?? 1);
  }
  applyStyle(node.style);
  if (node.op === 'group' && node.children) {
    for (const c of node.children) drawShape(c);
  } else if (node.op === 'repeat' && node.children) {
    const n = node.count || 0;
    for (let i = 0; i < n; i++) {
      ctx.save();
      ctx.translate((node.dx || 0) * i, (node.dy || 0) * i);
      if (node.d_rot) ctx.rotate(node.d_rot * i);
      for (const c of node.children) drawShape(c);
      ctx.restore();
    }
  } else if (node.op === 'rect') {
    const x = node.x || 0, y = node.y || 0, w = node.w || 0, h = node.h || 0;
    ctx.beginPath();
    if (node.rx && ctx.roundRect) ctx.roundRect(x, y, w, h, node.rx);
    else ctx.rect(x, y, w, h);
    if (node.style?.fill || node.style?.rgba) ctx.fill();
    if (node.style?.stroke) ctx.stroke();
  } else if (node.op === 'ellipse') {
    ctx.beginPath();
    ctx.ellipse(node.cx || 0, node.cy || 0, Math.abs(node.rx || 0), Math.abs(node.ry || 0), 0, 0, Math.PI * 2);
    if (node.style?.fill || node.style?.rgba) ctx.fill();
    if (node.style?.stroke) ctx.stroke();
  } else if (node.op === 'polygon' && node.points?.length) {
    ctx.beginPath();
    ctx.moveTo(node.points[0][0], node.points[0][1]);
    for (let i = 1; i < node.points.length; i++) ctx.lineTo(node.points[i][0], node.points[i][1]);
    ctx.closePath();
    if (node.style?.fill || node.style?.rgba) ctx.fill();
    if (node.style?.stroke) ctx.stroke();
  } else if (node.op === 'path' && node.path_d) {
    const p = new Path2D(node.path_d);
    if (node.style?.fill) ctx.fill(p);
    if (node.style?.stroke) ctx.stroke(p);
  } else if (node.op === 'line') {
    ctx.beginPath();
    ctx.moveTo(node.x1 || 0, node.y1 || 0);
    ctx.lineTo(node.x2 || 0, node.y2 || 0);
    ctx.strokeStyle = node.style?.stroke || node.style?.fill || '#ffffff';
    ctx.stroke();
  } else if (node.op === 'grid' && node.rows && node.cols) {
    const cw = node.cell_w || 16, ch = node.cell_h || 16, pal = node.palette || ['#000', '#fff'];
    const flat = [];
    for (const [val, run] of (node.cells_rle || [])) for (let k = 0; k < run; k++) flat.push(val);
    let idx = 0;
    for (let r = 0; r < node.rows; r++) {
      for (let c = 0; c < node.cols; c++) {
        ctx.fillStyle = pal[(flat[idx++] || 0) % pal.length];
        ctx.fillRect((node.x || 0) + c * cw, (node.y || 0) + r * ch, cw, ch);
      }
    }
  } else if (node.op === 'text' && node.content) {
    const sz = node.font_size || 14;
    ctx.font = `${sz}px ui-sans-serif, system-ui, sans-serif`;
    ctx.textAlign = node.align || 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = node.style?.fill || '#ffffff';
    ctx.fillText(node.content, node.x || 0, node.y || 0, node.max_w || undefined);
  }
  ctx.restore();
}

function render() {
  const dpr = window.devicePixelRatio || 1;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.fillStyle = viewport.bg || '#0f172a';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const scale = Math.min(canvas.width / (viewport.w || 1280), canvas.height / (viewport.h || 720)) * camera.zoom;
  ctx.translate(camera.x * dpr, camera.y * dpr);
  ctx.scale(scale, scale);

  const sorted = [...entities.values()].sort((a, b) => (a.z - b.z) || a.id.localeCompare(b.id));
  for (const ent of sorted) {
    ctx.save();
    const [tx = 0, ty = 0, rot = 0, sx = 1, sy = 1] = ent.pose || [];
    ctx.translate(tx, ty);
    if (rot) ctx.rotate(rot);
    ctx.scale(sx, sy);
    drawShape(ent.node);
    ctx.restore();
  }
  ctx.restore();
  entityCountEl.textContent = String(entities.size);
}

function applyPatch(patch) {
  if (patch.viewport) viewport = patch.viewport;
  if (patch.seq) seqNumEl.textContent = String(patch.seq);
  for (const op of (patch.ops || [])) {
    if (op.op === 'clear') entities.clear();
    else if (op.op === 'remove') entities.delete(op.id);
    else if (op.op === 'upsert') entities.set(op.id, { id: op.id, z: op.z || 0, pose: op.pose || [0,0,0,1,1], node: op.node });
    else if (op.op === 'transform' && entities.has(op.id)) entities.get(op.id).pose = op.pose;
    else if (op.op === 'camera' && op.camera) Object.assign(camera, op.camera);
  }
  render();
}

function connect() {
  if (ws) ws.close();
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const sceneId = encodeURIComponent(sceneInput.value || 'default');
  const tok = encodeURIComponent(tokenInput.value || '');
  ws = new WebSocket(`${proto}://${location.host}/studio/canvas/ws?scene_id=${sceneId}&token=${tok}`);
  ws.onopen = () => { statusPill.textContent = 'connected'; };
  ws.onclose = () => { statusPill.textContent = 'disconnected'; };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'canvas.patch') applyPatch(msg);
    else logBox.textContent = JSON.stringify(msg, null, 2);
  };
}

canvas.addEventListener('click', (e) => {
  if (!ws || ws.readyState !== 1) return;
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const scale = Math.min(canvas.width / (viewport.w || 1280), canvas.height / (viewport.h || 720)) * camera.zoom / dpr;
  const wx = (e.clientX - rect.left - camera.x) / scale;
  const wy = (e.clientY - rect.top - camera.y) / scale;
  let hit = null;
  for (const ent of entities.values()) {
    const [ex = 0, ey = 0] = ent.pose || [];
    if (Math.hypot(wx - ex, wy - ey) <= 40) hit = ent.id;
  }
  ws.send(JSON.stringify({ event: 'pointer_down', world_pos: [wx, wy], hit_entity_id: hit }));
});

document.getElementById('connectBtn').onclick = connect;
const fileInput = document.getElementById('fileInput');
document.getElementById('uploadBtn').onclick = () => fileInput.click();
fileInput.onchange = async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  const b64 = btoa(bin);
  const headers = { 'Content-Type': 'application/json' };
  if (tokenInput.value) headers['Authorization'] = `Bearer ${tokenInput.value}`;
  const resp = await fetch('/studio/canvas/de-render', {
    method: 'POST',
    headers,
    body: JSON.stringify({ image_b64: b64, scene_id: sceneInput.value || 'default', verify: true })
  });
  const data = await resp.json();
  logBox.textContent = JSON.stringify(data.verification || data, null, 2);
  if (data.patch) applyPatch(data.patch);
};

resizeCanvas();
</script>
</body>
</html>
"""


@router.get("/studio/canvas", response_class=HTMLResponse)
async def get_studio_canvas_page() -> HTMLResponse:
    """Serve the self-contained HTML5 ``<canvas>`` real-time symbolic viewer."""
    return HTMLResponse(content=_CANVAS_HTML)
