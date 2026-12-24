"""Real-Time Bidirectional Universal Sensory Hub, WebSocket Stream & Telemetry UI.

Provides:
- ``SensorySessionHub``: Tenant- and scene-isolated WebSocket hub with op coalescing
  (30 Hz frame batching) and ``KernelEventBus`` bridge.
- ``WS /studio/sensory/ws``: Fail-closed JWT-authenticated bi-directional WebSocket
  streaming ``sensory.patch`` frames down and ``sensory.input`` events up.
- ``POST /studio/sensory/patch``: Push declarative ``SensoryPatch`` operations.
- ``POST /studio/sensory/de-render``: De-render a ``SensoryPacket`` (1D signals,
  2D fields, 3D point clouds, discrete events) into HCIR, commit transactionally,
  project to live telemetry, and optionally run analysis-by-synthesis verification.
- ``POST /studio/sensory/synthesize``: Reconstruct 1D signal or 2D field channel
  from symbolic ops or materialized scene snapshot.
- ``GET /studio/sensory``: Self-contained HTML5 oscilloscope, 2D field heatmap &
  discrete state dashboard.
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

from hbllm.hcir.grounding.contracts.sensory_scene import (
    SensoryEventOrigin,
    SensoryInputEvent,
    SensoryPacket,
    SensoryPatch,
    SensoryPatchOp,
    SensoryPatchOpType,
)
from hbllm.hcir.grounding.sensory.de_renderer import SensoryToSymbolicDeRenderer
from hbllm.hcir.grounding.sensory.projector import SymbolicSensoryProjector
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


class SensoryRevisionConflictError(ValueError):
    """Raised when an incoming sensory patch or input has a stale ``base_revision``."""


class SensoryPatchRequest(BaseModel):
    """Request body for pushing declarative ``sensory.patch`` operations."""

    scene_id: str = "default"
    sim_branch: str = "main"
    ops: list[dict[str, Any]] = Field(default_factory=list)
    base_revision: int | None = None
    event_origin: str = SensoryEventOrigin.HCIR_PROJECTION.value
    correlation_id: str = ""


class SensoryDeRenderRequest(BaseModel):
    """Request body for Universal SensoryPacket -> Symbolic Graph -> Telemetry."""

    packet: dict[str, Any]
    scene_id: str = "default"
    verify: bool = True
    threshold: float = 0.25


class SensorySynthesizeRequest(BaseModel):
    """Request body for reconstructing a 1D signal or 2D field channel."""

    scene_id: str = "default"
    channel_id: str
    mode: str = "signal"  # "signal" or "field"
    sample_rate_hz: float = 100.0
    total_duration_s: float = 1.0
    width: int = 16
    height: int = 16
    baseline: float = 0.0
    ops: list[dict[str, Any]] | None = None


def _coalesce_sensory_ops(
    existing: list[SensoryPatchOp], incoming: tuple[SensoryPatchOp, ...]
) -> list[SensoryPatchOp]:
    ops = list(existing)
    for op in incoming:
        if op.op == SensoryPatchOpType.CLEAR:
            ops = [op]
            continue
        if not op.id:
            ops.append(op)
            continue
        if op.op == SensoryPatchOpType.UPSERT:
            ops = [o for o in ops if o.id != op.id]
            ops.append(op)
        elif op.op == SensoryPatchOpType.UPDATE:
            merged = False
            new_ops: list[SensoryPatchOp] = []
            for prev in ops:
                if prev.id == op.id and prev.op == SensoryPatchOpType.UPSERT:
                    new_ops.append(
                        SensoryPatchOp(
                            op=SensoryPatchOpType.UPSERT,
                            id=prev.id,
                            channel_id=prev.channel_id or op.channel_id,
                            modality=prev.modality or op.modality,
                            node=prev.node,
                            value=op.value if op.value is not None else prev.value,
                        )
                    )
                    merged = True
                elif prev.id == op.id and prev.op == SensoryPatchOpType.UPDATE:
                    continue
                else:
                    new_ops.append(prev)
            if not merged:
                new_ops.append(op)
            ops = new_ops
        elif op.op == SensoryPatchOpType.REMOVE:
            ops = [o for o in ops if o.id != op.id]
            ops.append(op)
    return ops


class SensorySessionHub:
    """Tenant-scoped WebSocket hub for real-time ``sensory.patch`` streaming with revision consistency."""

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
        self._pending: dict[tuple[str, str], list[SensoryPatchOp]] = defaultdict(list)
        self._pending_meta: dict[tuple[str, str], tuple[SensoryEventOrigin, str]] = {}
        self._branches: dict[tuple[str, str], str] = {}
        self._seq: dict[tuple[str, str], int] = defaultdict(int)
        self._revisions: dict[tuple[str, str], int] = defaultdict(int)
        self._flushed_revisions: dict[tuple[str, str], int] = defaultdict(int)
        self._committed_event_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._seen_correlations: dict[tuple[str, str], deque[str]] = defaultdict(
            lambda: deque(maxlen=512)
        )
        self._ws_rate_windows: dict[int, deque[float]] = defaultdict(deque)
        self._materialized: dict[tuple[str, str], dict[str, SensoryPatchOp]] = defaultdict(dict)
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
        self, tenant_id: str, scene_id: str, event: SensoryInputEvent
    ) -> tuple[bool, str, bool]:
        if event.event_origin != SensoryEventOrigin.USER_INPUT:
            return (
                False,
                f"Rejected non-user event_origin={event.event_origin.value} on sensory.input",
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
        """Bridge ``KernelEventType.SENSORY_PATCH_EMITTED`` events into connected clients."""
        self._kernel_bus = event_bus
        if id(event_bus) in self._attached_buses:
            return
        self._attached_buses.add(id(event_bus))
        event_bus.subscribe(KernelEventType.SENSORY_PATCH_EMITTED, self._on_kernel_patch)

    def _on_kernel_patch(self, event: KernelEvent) -> None:
        patch = SensoryPatch.from_dict(event.data or {})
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

    def enqueue_patch(self, patch: SensoryPatch, *, strict_revision: bool = False) -> None:
        if len(patch.ops) > self._max_ops_per_patch:
            raise ValueError(
                f"Patch op count {len(patch.ops)} exceeds max_ops_per_patch={self._max_ops_per_patch}"
            )
        key = (patch.tenant_id, patch.scene_id)
        current_rev = self._revisions.get(key, 0)
        is_full_reset = bool(
            patch.ops and patch.ops[0].op == SensoryPatchOpType.CLEAR and patch.base_revision == 0
        )
        if (
            strict_revision or patch.base_revision > 0 or patch.target_revision > 0
        ) and not is_full_reset:
            if patch.base_revision != current_rev:
                raise SensoryRevisionConflictError(
                    f"Revision conflict for {patch.tenant_id}:{patch.scene_id}: "
                    f"expected base_revision={current_rev}, got {patch.base_revision}"
                )

        self._branches[key] = patch.sim_branch
        coalesced = _coalesce_sensory_ops(self._pending.get(key, []), patch.ops)
        if len(coalesced) > self._max_pending_ops:
            if coalesced and coalesced[0].op == SensoryPatchOpType.CLEAR:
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
            if op.op == SensoryPatchOpType.CLEAR:
                mat.clear()
            elif op.op == SensoryPatchOpType.REMOVE and op.id:
                mat.pop(op.id, None)
            elif op.op == SensoryPatchOpType.UPSERT and op.id:
                mat[op.id] = op
            elif op.op == SensoryPatchOpType.UPDATE and op.id and op.id in mat:
                prev = mat[op.id]
                mat[op.id] = SensoryPatchOp(
                    op=SensoryPatchOpType.UPSERT,
                    id=prev.id,
                    channel_id=prev.channel_id or op.channel_id,
                    modality=prev.modality or op.modality,
                    node=prev.node,
                    value=op.value if op.value is not None else prev.value,
                )

    def snapshot_patch(self, tenant_id: str, scene_id: str) -> SensoryPatch | None:
        key = (tenant_id, scene_id)
        mat = self._materialized.get(key)
        if not mat:
            return None
        rev = self._revisions.get(key, 0)
        return SensoryPatch(
            tenant_id=tenant_id,
            scene_id=scene_id,
            seq=self._seq.get(key, 0),
            ops=tuple(sorted(mat.values(), key=lambda o: (o.channel_id, o.id))),
            sim_branch=self._branches.get(key, "main"),
            base_revision=rev,
            target_revision=rev,
            event_origin=SensoryEventOrigin.HCIR_PROJECTION,
        )

    async def flush_now(
        self, tenant_id: str | None = None, scene_id: str | None = None
    ) -> list[SensoryPatch]:
        if tenant_id is not None and scene_id is not None:
            keys = [(tenant_id, scene_id)]
        else:
            keys = list(self._pending.keys())

        emitted: list[SensoryPatch] = []
        for key in keys:
            ops = self._pending.pop(key, [])
            if not ops:
                continue
            origin, corr_id = self._pending_meta.pop(key, (SensoryEventOrigin.HCIR_PROJECTION, ""))
            self._seq[key] += 1
            base_rev = self._flushed_revisions.get(key, 0)
            target_rev = max(base_rev + 1, self._revisions.get(key, 0))
            self._flushed_revisions[key] = target_rev
            if self._revisions.get(key, 0) < target_rev:
                self._revisions[key] = target_rev

            patch = SensoryPatch(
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
                    logger.debug("Sensory WS send failed (%s:%s): %s", key[0], key[1], exc)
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


_sensory_hub = SensorySessionHub()
_sensory_projector = SymbolicSensoryProjector()


def get_sensory_hub() -> SensorySessionHub:
    """Return the shared Studio ``SensorySessionHub`` singleton."""
    return _sensory_hub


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


@router.websocket("/studio/sensory/ws")
async def sensory_websocket(ws: WebSocket) -> None:
    """Bidirectional WebSocket streaming ``sensory.patch`` frames and receiving ``sensory.input``."""
    origin = ws.headers.get("origin")
    if not _sensory_hub.is_origin_allowed(origin):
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
    _sensory_hub.register(tenant_id, scene_id, ws)

    try:
        snapshot = _sensory_hub.snapshot_patch(tenant_id, scene_id)
        if snapshot is not None:
            await ws.send_text(json.dumps(snapshot.to_dict()))

        while True:
            raw_msg = await ws.receive_text()
            if token_exp is not None and time.time() >= token_exp:
                await ws.close(code=1008, reason="Token expired mid-session")
                break

            if len(raw_msg.encode("utf-8")) > _sensory_hub.max_payload_bytes:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "sensory.error",
                            "code": "payload_too_large",
                            "error": (
                                f"Payload exceeds max_payload_bytes={_sensory_hub.max_payload_bytes}"
                            ),
                        }
                    )
                )
                continue

            if not _sensory_hub.check_rate_limit(ws):
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "sensory.error",
                            "code": "rate_limited",
                            "error": "WebSocket message rate limit exceeded",
                        }
                    )
                )
                continue

            try:
                data = json.loads(raw_msg)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({"type": "sensory.error", "error": "Invalid JSON"}))
                continue

            if not isinstance(data, dict):
                continue

            msg_type = data.get("type")
            if msg_type == "ping":
                await ws.send_text(json.dumps({"type": "pong", "timestamp": time.time()}))
                continue

            if msg_type == "sensory.resync":
                snap = _sensory_hub.snapshot_patch(tenant_id, scene_id)
                if snap is not None:
                    await ws.send_text(json.dumps(snap.to_dict()))
                else:
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "sensory.resync_ack",
                                "tenant_id": tenant_id,
                                "scene_id": scene_id,
                                "revision": _sensory_hub.current_revision(tenant_id, scene_id),
                                "ops": [],
                            }
                        )
                    )
                continue

            try:
                event = SensoryInputEvent.from_dict({**data, "scene_id": scene_id})
            except (KeyError, TypeError, ValueError) as exc:
                await ws.send_text(
                    json.dumps(
                        {"type": "sensory.error", "code": "invalid_event", "error": str(exc)}
                    )
                )
                continue

            accepted, reason, needs_resync = _sensory_hub.accept_input_event(
                tenant_id, scene_id, event
            )
            if not accepted:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "sensory.error",
                            "code": "revision_conflict" if needs_resync else "event_rejected",
                            "error": reason,
                            "needs_resync": needs_resync,
                            "server_revision": _sensory_hub.current_revision(tenant_id, scene_id),
                        }
                    )
                )
                if needs_resync:
                    snap = _sensory_hub.snapshot_patch(tenant_id, scene_id)
                    if snap is not None:
                        await ws.send_text(json.dumps(snap.to_dict()))
                continue

            seq_num = _sensory_hub._committed_event_counts.get((tenant_id, scene_id), 0)
            envelope = event.to_observation_envelope(tenant_id=tenant_id, sequence_number=seq_num)

            if _sensory_hub.kernel_event_bus is not None:
                _sensory_hub.kernel_event_bus.publish(
                    KernelEvent(
                        event_type=KernelEventType.SENSORY_INPUT_RECEIVED,
                        source="studio_sensory_ws",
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
                            source_node_id="studio_sensory",
                            tenant_id=tenant_id,
                            topic="embodied.observation",
                            payload={
                                "domain": "sensory",
                                "observation": envelope.metadata,
                                "observation_id": envelope.observation_id,
                            },
                        ),
                    )

            await ws.send_text(
                json.dumps(
                    {
                        "type": "sensory.ack",
                        "scene_id": scene_id,
                        "channel_id": event.channel_id,
                        "event": event.event,
                        "observation_id": envelope.observation_id,
                        "revision": _sensory_hub.current_revision(tenant_id, scene_id),
                    }
                )
            )
    except WebSocketDisconnect:
        logger.debug("Sensory WS disconnected (%s:%s)", tenant_id, scene_id)
    finally:
        _sensory_hub.unregister(tenant_id, scene_id, ws)


@router.post("/studio/sensory/patch")
async def push_sensory_patch(request: Request, body: SensoryPatchRequest) -> dict[str, Any]:
    """Push declarative ``sensory.patch`` ops to connected tenant clients."""
    tenant_id = get_tenant_id(request)
    if len(body.ops) > _sensory_hub.max_ops_per_patch:
        raise HTTPException(
            status_code=413,
            detail=f"Too many ops ({len(body.ops)} > {_sensory_hub.max_ops_per_patch})",
        )
    ops = tuple(SensoryPatchOp.from_dict(op) for op in body.ops)
    try:
        origin = SensoryEventOrigin(body.event_origin)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid event_origin: {exc}") from exc

    base_rev = int(body.base_revision) if body.base_revision is not None else 0
    target_rev = (base_rev + 1) if body.base_revision is not None else 0
    patch = SensoryPatch(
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
        _sensory_hub.enqueue_patch(patch, strict_revision=body.base_revision is not None)
    except SensoryRevisionConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": "revision_conflict",
                "message": str(exc),
                "current_revision": _sensory_hub.current_revision(tenant_id, body.scene_id),
            },
        ) from exc
    flushed = await _sensory_hub.flush_now(tenant_id, body.scene_id)
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "revision": _sensory_hub.current_revision(tenant_id, body.scene_id),
        "flushed_batches": len(flushed),
        "op_count": sum(len(p.ops) for p in flushed),
        "patch": flushed[-1].to_dict() if flushed else patch.to_dict(),
    }


@router.post("/studio/sensory/de-render")
async def de_render_sensory_packet(
    request: Request, body: SensoryDeRenderRequest
) -> dict[str, Any]:
    """De-render a universal ``SensoryPacket`` into HCIR, project telemetry, and verify."""
    tenant_id = get_tenant_id(request)
    pkt = SensoryPacket.from_dict(body.packet)
    de_renderer = SensoryToSymbolicDeRenderer()

    try:
        de_res = de_renderer.de_render(pkt, tenant_id=tenant_id, scene_id=body.scene_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Sensory de-render failed: {exc}") from exc

    from hbllm.serving.auth import extract_principal_context
    from hbllm.serving.studio.helpers import (
        commit_studio_request_operations_async,
        read_studio_snapshot_on_tenant,
    )

    commit_res = await commit_studio_request_operations_async(
        de_res.operations,
        tenant_id=tenant_id,
        request=request,
        author="studio_sensory_de_render",
        capability_name="studio.sensory.de_render",
    )
    if not commit_res.is_committed:
        raise HTTPException(status_code=422, detail="Symbolic sensory commit rejected by verifier")

    def _project_and_verify(_sys: Any, frozen: Any, _p: Any) -> tuple[Any, dict[str, Any]]:
        p_out = _sensory_projector.project_diff(
            frozen,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            full=True,
        )
        v_results: dict[str, Any] = {}
        if body.verify:
            for ch_id, samples in pkt.signals_1d.items():
                if not samples:
                    continue
                spec = pkt.channels.get(ch_id)
                sr = float(spec.sample_rate_hz) if spec else 100.0
                v = _sensory_projector.verify_signal_analysis_by_synthesis(
                    samples,
                    frozen,
                    tenant_id=tenant_id,
                    channel_id=ch_id,
                    scene_id=body.scene_id,
                    sample_rate_hz=sr,
                    threshold=body.threshold,
                )
                v_results[ch_id] = {
                    "residual": v.residual,
                    "passed": v.passed,
                    "metrics": v.metrics.to_dict() if v.metrics is not None else None,
                }
            for ch_id, mat in pkt.fields_2d.items():
                if not mat:
                    continue
                v = _sensory_projector.verify_field_analysis_by_synthesis(
                    mat,
                    frozen,
                    tenant_id=tenant_id,
                    channel_id=ch_id,
                    scene_id=body.scene_id,
                    threshold=body.threshold,
                )
                v_results[ch_id] = {
                    "residual": v.residual,
                    "passed": v.passed,
                    "metrics": v.metrics.to_dict() if v.metrics is not None else None,
                }
        return p_out, v_results

    caller_principal = extract_principal_context(request)
    patch, ver_results = await read_studio_snapshot_on_tenant(
        tenant_id, caller_principal, _project_and_verify
    )
    _sensory_hub.enqueue_patch(patch)
    await _sensory_hub.flush_now(tenant_id, body.scene_id)

    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "observation_node_id": de_res.observation_node_id,
        "variable_ids": de_res.variable_ids,
        "event_ids": de_res.event_ids,
        "signal_primitives_count": de_res.signal_primitives_count,
        "field_primitives_count": de_res.field_primitives_count,
        "cluster_count": de_res.cluster_count,
        "discrete_count": de_res.discrete_count,
        "patch": patch.to_dict(),
        "verification": ver_results if body.verify else None,
    }


@router.post("/studio/sensory/synthesize")
async def synthesize_sensory_channel_endpoint(
    request: Request, body: SensorySynthesizeRequest
) -> dict[str, Any]:
    """Reconstruct a 1D signal or 2D field channel from symbolic ops or active snapshot."""
    tenant_id = get_tenant_id(request)
    if body.ops is not None:
        patch = SensoryPatch(
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            seq=0,
            ops=tuple(SensoryPatchOp.from_dict(op) for op in body.ops),
        )
    else:
        snap = _sensory_hub.snapshot_patch(tenant_id, body.scene_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="No active sensory scene")
        patch = snap

    if body.mode == "field":
        values = _sensory_projector.synthesize_field_channel(
            patch,
            body.channel_id,
            width=body.width,
            height=body.height,
            baseline=body.baseline,
        )
        return {
            "ok": True,
            "mode": "field",
            "channel_id": body.channel_id,
            "width": body.width,
            "height": body.height,
            "values": values,
        }

    samples = _sensory_projector.synthesize_signal_channel(
        patch,
        body.channel_id,
        sample_rate_hz=body.sample_rate_hz,
        total_duration_s=body.total_duration_s,
    )
    return {
        "ok": True,
        "mode": "signal",
        "channel_id": body.channel_id,
        "sample_rate_hz": body.sample_rate_hz,
        "samples": samples,
    }


_SENSORY_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HBLLM Universal Sensory Telemetry</title>
<style>
  :root { color-scheme: dark; font-family: ui-sans-serif, system-ui, sans-serif; }
  body { margin: 0; background: #020617; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; gap: 8px; align-items: center; padding: 10px 14px; background: #0f172a; border-bottom: 1px solid #1e293b; flex-wrap: wrap; }
  input, button { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  button { cursor: pointer; background: #2563eb; border-color: #3b82f6; font-weight: 600; }
  main { flex: 1; display: grid; grid-template-columns: 1fr 320px; overflow: hidden; }
  canvas { width: 100%; height: 100%; display: block; background: #0f172a; }
  aside { background: #0f172a; border-left: 1px solid #1e293b; padding: 12px; overflow-y: auto; font-size: 12px; }
  pre { white-space: pre-wrap; word-break: break-word; background: #020617; padding: 8px; border-radius: 6px; border: 1px solid #1e293b; }
  .pill { padding: 3px 8px; border-radius: 999px; background: #1e293b; font-size: 11px; }
</style>
</head>
<body>
<header>
  <strong>HBLLM Universal Sensory Telemetry</strong>
  <input id="sceneInput" value="default" placeholder="scene_id" style="width:110px" />
  <input id="tokenInput" type="password" placeholder="JWT token (optional in dev)" style="width:220px" />
  <button id="connectBtn">Connect WS</button>
  <span id="statusPill" class="pill">disconnected</span>
</header>
<main>
  <canvas id="scopeCanvas"></canvas>
  <aside>
    <div><strong>Active Primitives:</strong> <span id="opCount">0</span></div>
    <div><strong>Last seq:</strong> <span id="seqNum">0</span></div>
    <div><strong>Channels &amp; Discrete States:</strong></div>
    <pre id="stateBox">Waiting for sensory.patch...</pre>
  </aside>
</main>
<script>
const canvas = document.getElementById('scopeCanvas');
const ctx = canvas.getContext('2d');
const statusPill = document.getElementById('statusPill');
const opCountEl = document.getElementById('opCount');
const seqNumEl = document.getElementById('seqNum');
const stateBox = document.getElementById('stateBox');
const sceneInput = document.getElementById('sceneInput');
const tokenInput = document.getElementById('tokenInput');

const urlParams = new URLSearchParams(window.location.search);
if (urlParams.get('token')) tokenInput.value = urlParams.get('token');
if (urlParams.get('scene_id')) sceneInput.value = urlParams.get('scene_id');

let ws = null;
const items = new Map();

function render() {
  canvas.width = canvas.clientWidth * (window.devicePixelRatio || 1);
  canvas.height = canvas.clientHeight * (window.devicePixelRatio || 1);
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const entries = [...items.values()];
  opCountEl.textContent = String(entries.length);
  stateBox.textContent = JSON.stringify(entries.map(e => ({ id: e.id, ch: e.channel_id, mod: e.modality, op: e.node?.op, val: e.value })), null, 2);

  let row = 0;
  for (const ent of entries) {
    const n = ent.node;
    if (!n) continue;
    const y0 = 30 + row * 72;
    row += 1;
    ctx.fillStyle = '#38bdf8';
    ctx.font = '13px ui-sans-serif, system-ui, sans-serif';
    ctx.fillText(`${ent.channel_id || 'ch'} [${ent.modality || 'sensor'}]: ${n.op}`, 24, y0);

    if (n.op === 'contact_patch' || n.op === 'gradient') {
      ctx.fillStyle = '#f97316';
      ctx.fillRect(24 + (n.cx || 0) * 14, y0 + 10, Math.max(12, (n.w || 2) * 14), 24);
    } else if (n.op === 'oscillation' || n.op === 'ramp' || n.op === 'constant' || n.op === 'spike') {
      ctx.strokeStyle = '#22c55e';
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let x = 0; x < 300; x++) {
        const t = x / 300;
        let dy = 0;
        if (n.op === 'oscillation') dy = Math.sin(t * Math.PI * 6) * 14;
        else if (n.op === 'ramp') dy = (0.5 - t) * 20;
        else if (n.op === 'spike' && Math.abs(t - 0.5) < 0.05) dy = -22;
        if (x === 0) ctx.moveTo(24 + x, y0 + 26 + dy);
        else ctx.lineTo(24 + x, y0 + 26 + dy);
      }
      ctx.stroke();
    }
  }
}

function applyPatch(patch) {
  if (patch.seq) seqNumEl.textContent = String(patch.seq);
  for (const op of (patch.ops || [])) {
    if (op.op === 'clear') items.clear();
    else if (op.op === 'remove') items.delete(op.id);
    else if (op.op === 'upsert') items.set(op.id, op);
    else if (op.op === 'update' && items.has(op.id)) items.get(op.id).value = op.value;
  }
  render();
}

function connect() {
  if (ws) ws.close();
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const sc = encodeURIComponent(sceneInput.value || 'default');
  const tok = encodeURIComponent(tokenInput.value || '');
  ws = new WebSocket(`${proto}://${location.host}/studio/sensory/ws?scene_id=${sc}&token=${tok}`);
  ws.onopen = () => { statusPill.textContent = 'connected'; };
  ws.onclose = () => { statusPill.textContent = 'disconnected'; };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'sensory.patch') applyPatch(msg);
  };
}

document.getElementById('connectBtn').onclick = connect;
window.addEventListener('resize', render);
render();
</script>
</body>
</html>
"""


@router.get("/studio/sensory", response_class=HTMLResponse)
async def get_studio_sensory_page() -> HTMLResponse:
    """Serve the self-contained universal sensory telemetry studio page."""
    return HTMLResponse(content=_SENSORY_HTML)
