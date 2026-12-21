"""Real-Time Bidirectional Soundscape Hub, WebSocket Stream & WebAudio Studio UI.

Provides:
- ``SoundscapeSessionHub``: Tenant- and scene-isolated WebSocket hub with op
  coalescing (30 Hz frame batching) and ``KernelEventBus`` bridge.
- ``WS /studio/audio/ws``: Fail-closed JWT-authenticated bi-directional WebSocket
  streaming ``audio.patch`` frames down and ``audio.input`` events up.
- ``POST /studio/audio/patch``: Push declarative ``AudioPatch`` operations.
- ``POST /studio/audio/de-render``: De-render WAV audio (+ optional speech spans)
  into HCIR symbolic ``EventNode``s, commit transactionally, project to live
  soundscape, and run optional analysis-by-synthesis spectral residual verification.
- ``POST /studio/audio/synthesize``: Synthesize ``AudioPatch`` ops (or scene
  snapshot) into base64 PCM16 WAV bytes.
- ``GET /studio/audio``: Self-contained HTML5 WebAudio synthesizer + visualizer.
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

from hbllm.hcir.grounding.audio.de_renderer import AudioToSymbolicDeRenderer
from hbllm.hcir.grounding.audio.projector import SymbolicAudioProjector
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioEventOrigin,
    AudioInputEvent,
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
)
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


class AudioRevisionConflictError(ValueError):
    """Raised when an incoming audio patch or input carries a stale ``base_revision``."""


class AudioPatchRequest(BaseModel):
    """Request body for pushing declarative ``audio.patch`` operations."""

    scene_id: str = "default"
    sample_rate: int = 16000
    duration_s: float = 0.0
    sim_branch: str = "main"
    ops: list[dict[str, Any]] = Field(default_factory=list)
    base_revision: int | None = None
    event_origin: str = AudioEventOrigin.HCIR_PROJECTION.value
    correlation_id: str = ""


class AudioDeRenderRequest(BaseModel):
    """Request body for WAV + Speech Spans -> Symbolic Sound Graph -> Soundscape."""

    wav_b64: str
    scene_id: str = "default"
    speech_spans: list[dict[str, Any]] = Field(default_factory=list)
    energy_threshold: float = 0.03
    min_duration_s: float = 0.025
    max_events: int = 64
    verify: bool = True
    threshold: float = 0.35


class AudioSynthesizeRequest(BaseModel):
    """Request body for synthesizing declarative ``AudioPatch`` ops to WAV."""

    scene_id: str = "default"
    sample_rate: int = 16000
    duration_s: float = 0.0
    base_revision: int = 0
    ops: list[dict[str, Any]] | None = None


def _coalesce_audio_ops(
    existing: list[AudioPatchOp], incoming: tuple[AudioPatchOp, ...]
) -> list[AudioPatchOp]:
    ops = list(existing)
    for op in incoming:
        if op.op == AudioPatchOpType.CLEAR:
            ops = [op]
            continue
        if op.op == AudioPatchOpType.TRANSPORT:
            ops = [o for o in ops if o.op != AudioPatchOpType.TRANSPORT]
            ops.append(op)
            continue
        if not op.id:
            ops.append(op)
            continue

        if op.op == AudioPatchOpType.UPSERT:
            ops = [o for o in ops if o.id != op.id]
            ops.append(op)
        elif op.op == AudioPatchOpType.MODULATE:
            merged = False
            new_ops: list[AudioPatchOp] = []
            for prev in ops:
                if prev.id == op.id and prev.op == AudioPatchOpType.UPSERT:
                    new_ops.append(
                        AudioPatchOp(
                            op=AudioPatchOpType.UPSERT,
                            id=prev.id,
                            track=prev.track,
                            placement=op.placement,
                            node=prev.node,
                        )
                    )
                    merged = True
                elif prev.id == op.id and prev.op == AudioPatchOpType.MODULATE:
                    continue
                else:
                    new_ops.append(prev)
            if not merged:
                new_ops.append(op)
            ops = new_ops
        elif op.op == AudioPatchOpType.REMOVE:
            ops = [o for o in ops if o.id != op.id]
            ops.append(op)
    return ops


class SoundscapeSessionHub:
    """Tenant-scoped WebSocket hub for real-time ``audio.patch`` streaming with revision consistency."""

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
        self._pending: dict[tuple[str, str], list[AudioPatchOp]] = defaultdict(list)
        self._pending_meta: dict[tuple[str, str], tuple[AudioEventOrigin, str]] = {}
        self._sample_rates: dict[tuple[str, str], int] = {}
        self._durations: dict[tuple[str, str], float] = {}
        self._branches: dict[tuple[str, str], str] = {}
        self._seq: dict[tuple[str, str], int] = defaultdict(int)
        self._revisions: dict[tuple[str, str], int] = defaultdict(int)
        self._flushed_revisions: dict[tuple[str, str], int] = defaultdict(int)
        self._committed_event_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._seen_correlations: dict[tuple[str, str], deque[str]] = defaultdict(
            lambda: deque(maxlen=512)
        )
        self._ws_rate_windows: dict[int, deque[float]] = defaultdict(deque)
        self._materialized: dict[tuple[str, str], dict[str, AudioPatchOp]] = defaultdict(dict)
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
        self, tenant_id: str, scene_id: str, event: AudioInputEvent
    ) -> tuple[bool, str, bool]:
        if event.event_origin != AudioEventOrigin.USER_INPUT:
            return (
                False,
                f"Rejected non-user event_origin={event.event_origin.value} on audio.input",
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
        """Bridge ``KernelEventType.AUDIO_PATCH_EMITTED`` events into connected clients."""
        self._kernel_bus = event_bus
        if id(event_bus) in self._attached_buses:
            return
        self._attached_buses.add(id(event_bus))
        event_bus.subscribe(KernelEventType.AUDIO_PATCH_EMITTED, self._on_kernel_patch)

    def _on_kernel_patch(self, event: KernelEvent) -> None:
        patch = AudioPatch.from_dict(event.data or {})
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

    def enqueue_patch(self, patch: AudioPatch, *, strict_revision: bool = False) -> None:
        if len(patch.ops) > self._max_ops_per_patch:
            raise ValueError(
                f"Patch op count {len(patch.ops)} exceeds max_ops_per_patch={self._max_ops_per_patch}"
            )
        key = (patch.tenant_id, patch.scene_id)
        current_rev = self._revisions.get(key, 0)
        is_full_reset = bool(
            patch.ops and patch.ops[0].op == AudioPatchOpType.CLEAR and patch.base_revision == 0
        )
        if (
            strict_revision or patch.base_revision > 0 or patch.target_revision > 0
        ) and not is_full_reset:
            if patch.base_revision != current_rev:
                raise AudioRevisionConflictError(
                    f"Revision conflict for {patch.tenant_id}:{patch.scene_id}: "
                    f"expected base_revision={current_rev}, got {patch.base_revision}"
                )

        self._sample_rates[key] = patch.sample_rate
        self._durations[key] = max(self._durations.get(key, 0.0), patch.duration_s)
        self._branches[key] = patch.sim_branch
        coalesced = _coalesce_audio_ops(self._pending.get(key, []), patch.ops)
        if len(coalesced) > self._max_pending_ops:
            if coalesced and coalesced[0].op == AudioPatchOpType.CLEAR:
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
            if op.op == AudioPatchOpType.CLEAR:
                mat.clear()
                self._durations[key] = 0.0
            elif op.op == AudioPatchOpType.REMOVE and op.id:
                mat.pop(op.id, None)
            elif op.op == AudioPatchOpType.UPSERT and op.id:
                mat[op.id] = op
            elif op.op == AudioPatchOpType.MODULATE and op.id and op.id in mat:
                prev = mat[op.id]
                mat[op.id] = AudioPatchOp(
                    op=AudioPatchOpType.UPSERT,
                    id=prev.id,
                    track=prev.track,
                    placement=op.placement,
                    node=prev.node,
                )

    def snapshot_patch(self, tenant_id: str, scene_id: str) -> AudioPatch | None:
        key = (tenant_id, scene_id)
        mat = self._materialized.get(key)
        if not mat:
            return None
        rev = self._revisions.get(key, 0)
        return AudioPatch(
            tenant_id=tenant_id,
            scene_id=scene_id,
            seq=self._seq.get(key, 0),
            ops=(
                AudioPatchOp(op=AudioPatchOpType.CLEAR),
                *sorted(mat.values(), key=lambda o: (o.track, o.id)),
            ),
            sample_rate=self._sample_rates.get(key, 16000),
            duration_s=self._durations.get(key, 0.0),
            sim_branch=self._branches.get(key, "main"),
            base_revision=0,
            target_revision=rev,
            event_origin=AudioEventOrigin.HCIR_PROJECTION,
        )

    async def flush_now(
        self, tenant_id: str | None = None, scene_id: str | None = None
    ) -> list[AudioPatch]:
        """Broadcast pending coalesced patches immediately and return emitted patches."""
        if tenant_id is not None and scene_id is not None:
            keys = [(tenant_id, scene_id)]
        else:
            keys = list(self._pending.keys())

        emitted: list[AudioPatch] = []
        for key in keys:
            ops = self._pending.pop(key, [])
            if not ops:
                continue
            origin, corr_id = self._pending_meta.pop(key, (AudioEventOrigin.HCIR_PROJECTION, ""))
            self._seq[key] += 1
            base_rev = self._flushed_revisions.get(key, 0)
            target_rev = max(base_rev + 1, self._revisions.get(key, 0))
            self._flushed_revisions[key] = target_rev
            if self._revisions.get(key, 0) < target_rev:
                self._revisions[key] = target_rev

            patch = AudioPatch(
                tenant_id=key[0],
                scene_id=key[1],
                seq=self._seq[key],
                ops=tuple(ops),
                sample_rate=self._sample_rates.get(key, 16000),
                duration_s=self._durations.get(key, 0.0),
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
                    logger.debug("Audio WS send failed (%s:%s): %s", key[0], key[1], exc)
                    dead.append(ws)
            for ws in dead:
                self.unregister(key[0], key[1], ws)
        return emitted

    def clear_all(self) -> None:
        self._subscribers.clear()
        self._pending.clear()
        self._pending_meta.clear()
        self._sample_rates.clear()
        self._durations.clear()
        self._branches.clear()
        self._seq.clear()
        self._revisions.clear()
        self._flushed_revisions.clear()
        self._committed_event_counts.clear()
        self._seen_correlations.clear()
        self._ws_rate_windows.clear()
        self._materialized.clear()


_audio_hub = SoundscapeSessionHub()
_audio_projector = SymbolicAudioProjector()


def get_soundscape_hub() -> SoundscapeSessionHub:
    """Return the shared Studio ``SoundscapeSessionHub`` singleton."""
    return _audio_hub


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


@router.websocket("/studio/audio/ws")
async def soundscape_websocket(ws: WebSocket) -> None:
    """Bidirectional WebSocket streaming ``audio.patch`` frames and receiving ``audio.input``."""
    origin = ws.headers.get("origin")
    if not _audio_hub.is_origin_allowed(origin):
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
    _audio_hub.register(tenant_id, scene_id, ws)

    try:
        snapshot = _audio_hub.snapshot_patch(tenant_id, scene_id)
        if snapshot is not None:
            await ws.send_text(json.dumps(snapshot.to_dict()))

        while True:
            raw_msg = await ws.receive_text()
            if token_exp is not None and time.time() >= token_exp:
                await ws.close(code=1008, reason="Token expired mid-session")
                break

            if len(raw_msg.encode("utf-8")) > _audio_hub.max_payload_bytes:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "audio.error",
                            "code": "payload_too_large",
                            "error": (
                                f"Payload exceeds max_payload_bytes={_audio_hub.max_payload_bytes}"
                            ),
                        }
                    )
                )
                continue

            if not _audio_hub.check_rate_limit(ws):
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "audio.error",
                            "code": "rate_limited",
                            "error": "WebSocket message rate limit exceeded",
                        }
                    )
                )
                continue

            try:
                data = json.loads(raw_msg)
            except json.JSONDecodeError:
                await ws.send_text(json.dumps({"type": "audio.error", "error": "Invalid JSON"}))
                continue

            if not isinstance(data, dict):
                continue

            msg_type = data.get("type")
            if msg_type == "ping":
                await ws.send_text(json.dumps({"type": "pong", "timestamp": time.time()}))
                continue

            if msg_type == "audio.resync":
                snap = _audio_hub.snapshot_patch(tenant_id, scene_id)
                if snap is not None:
                    await ws.send_text(json.dumps(snap.to_dict()))
                else:
                    await ws.send_text(
                        json.dumps(
                            {
                                "type": "audio.resync_ack",
                                "tenant_id": tenant_id,
                                "scene_id": scene_id,
                                "revision": _audio_hub.current_revision(tenant_id, scene_id),
                                "ops": [],
                            }
                        )
                    )
                continue

            try:
                event = AudioInputEvent.from_dict({**data, "scene_id": scene_id})
            except (KeyError, TypeError, ValueError) as exc:
                await ws.send_text(
                    json.dumps({"type": "audio.error", "code": "invalid_event", "error": str(exc)})
                )
                continue

            accepted, reason, needs_resync = _audio_hub.accept_input_event(
                tenant_id, scene_id, event
            )
            if not accepted:
                await ws.send_text(
                    json.dumps(
                        {
                            "type": "audio.error",
                            "code": "revision_conflict" if needs_resync else "event_rejected",
                            "error": reason,
                            "needs_resync": needs_resync,
                            "server_revision": _audio_hub.current_revision(tenant_id, scene_id),
                        }
                    )
                )
                if needs_resync:
                    snap = _audio_hub.snapshot_patch(tenant_id, scene_id)
                    if snap is not None:
                        await ws.send_text(json.dumps(snap.to_dict()))
                continue

            seq_num = _audio_hub._committed_event_counts.get((tenant_id, scene_id), 0)
            envelope = event.to_observation_envelope(tenant_id=tenant_id, sequence_number=seq_num)

            if _audio_hub.kernel_event_bus is not None:
                _audio_hub.kernel_event_bus.publish(
                    KernelEvent(
                        event_type=KernelEventType.AUDIO_INPUT_RECEIVED,
                        source="studio_audio_ws",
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
                            source_node_id="studio_audio",
                            tenant_id=tenant_id,
                            topic="embodied.observation",
                            payload={
                                "domain": "audio",
                                "observation": envelope.metadata,
                                "observation_id": envelope.observation_id,
                            },
                        ),
                    )

            await ws.send_text(
                json.dumps(
                    {
                        "type": "audio.ack",
                        "scene_id": scene_id,
                        "event": event.event,
                        "observation_id": envelope.observation_id,
                        "revision": _audio_hub.current_revision(tenant_id, scene_id),
                    }
                )
            )
    except WebSocketDisconnect:
        logger.debug("Audio WS disconnected (%s:%s)", tenant_id, scene_id)
    finally:
        _audio_hub.unregister(tenant_id, scene_id, ws)


@router.post("/studio/audio/patch")
async def push_audio_patch(request: Request, body: AudioPatchRequest) -> dict[str, Any]:
    """Push declarative ``audio.patch`` ops to connected tenant clients."""
    tenant_id = get_tenant_id(request)
    if len(body.ops) > _audio_hub.max_ops_per_patch:
        raise HTTPException(
            status_code=422,
            detail=f"ops count {len(body.ops)} exceeds max_ops_per_patch={_audio_hub.max_ops_per_patch}",
        )
    ops = tuple(AudioPatchOp.from_dict(op) for op in body.ops)
    base_rev = (
        body.base_revision
        if body.base_revision is not None
        else _audio_hub.current_revision(tenant_id, body.scene_id)
    )
    target_rev = base_rev + 1 if ops else base_rev
    try:
        origin = AudioEventOrigin(body.event_origin)
    except ValueError:
        origin = AudioEventOrigin.HCIR_PROJECTION

    patch = AudioPatch(
        tenant_id=tenant_id,
        scene_id=body.scene_id,
        seq=0,
        ops=ops,
        sample_rate=body.sample_rate,
        duration_s=body.duration_s,
        sim_branch=body.sim_branch,
        base_revision=base_rev,
        target_revision=target_rev,
        event_origin=origin,
        correlation_id=body.correlation_id,
    )
    try:
        _audio_hub.enqueue_patch(patch, strict_revision=(body.base_revision is not None))
    except AudioRevisionConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "error": str(exc),
                "current_revision": _audio_hub.current_revision(tenant_id, body.scene_id),
            },
        ) from exc
    flushed = await _audio_hub.flush_now(tenant_id, body.scene_id)
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "revision": _audio_hub.current_revision(tenant_id, body.scene_id),
        "flushed_batches": len(flushed),
        "op_count": sum(len(p.ops) for p in flushed),
        "patch": flushed[-1].to_dict() if flushed else patch.to_dict(),
    }


@router.post("/studio/audio/de-render")
async def de_render_audio(request: Request, body: AudioDeRenderRequest) -> dict[str, Any]:
    """De-render WAV (+ optional speech spans) into HCIR, project to soundscape, and verify."""
    tenant_id = get_tenant_id(request)
    raw_b64 = body.wav_b64.strip()
    if "," in raw_b64 and raw_b64.startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        wav_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 WAV: {exc}") from exc

    de_renderer = AudioToSymbolicDeRenderer()
    try:
        de_res = de_renderer.de_render(
            wav_bytes,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            speech_spans=body.speech_spans,
            energy_threshold=body.energy_threshold,
            min_duration_s=body.min_duration_s,
            max_events=body.max_events,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Audio de-render failed: {exc}") from exc

    from hbllm.serving.auth import resolve_authenticated_principal
    from hbllm.serving.studio.helpers import (
        commit_studio_request_operations_async,
        read_studio_snapshot_on_tenant,
    )

    commit_res = await commit_studio_request_operations_async(
        de_res.operations,
        tenant_id=tenant_id,
        request=request,
        author="studio_audio_de_render",
        capability_name="studio.audio.de_render",
    )
    if not commit_res.is_committed:
        raise HTTPException(status_code=422, detail="Symbolic audio commit rejected by verifier")

    def _project_and_verify(_sys: Any, frozen: Any, _p: Any) -> tuple[Any, dict[str, Any] | None]:
        p_out = _audio_projector.project_diff(
            frozen,
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            sample_rate=de_res.sample_rate,
            full=True,
        )
        v_info: dict[str, Any] | None = None
        if body.verify:
            ver = _audio_projector.verify_analysis_by_synthesis(
                wav_bytes,
                frozen,
                tenant_id=tenant_id,
                scene_id=body.scene_id,
                threshold=body.threshold,
            )
            v_info = {
                "residual": ver.residual,
                "passed": ver.passed,
                "threshold": ver.threshold,
            }
        return p_out, v_info

    caller_pid = resolve_authenticated_principal(request, tenant_id)
    patch, verification_info = await read_studio_snapshot_on_tenant(
        tenant_id, caller_pid, _project_and_verify
    )
    _audio_hub.enqueue_patch(patch)
    await _audio_hub.flush_now(tenant_id, body.scene_id)

    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "observation_node_id": de_res.observation_node_id,
        "event_ids": de_res.event_ids,
        "speech_event_ids": de_res.speech_event_ids,
        "primitives_count": de_res.primitives_count,
        "speech_count": de_res.speech_count,
        "sample_rate": de_res.sample_rate,
        "duration_s": de_res.duration_s,
        "patch": patch.to_dict(),
        "verification": verification_info,
    }


@router.post("/studio/audio/synthesize")
async def synthesize_audio_endpoint(
    request: Request, body: AudioSynthesizeRequest
) -> dict[str, Any]:
    """Synthesize declarative ``AudioPatch`` ops (or materialized snapshot) to base64 WAV."""
    tenant_id = get_tenant_id(request)
    if body.ops is not None:
        base_rev = max(0, int(body.base_revision or 0))
        patch = AudioPatch(
            tenant_id=tenant_id,
            scene_id=body.scene_id,
            seq=0,
            ops=tuple(AudioPatchOp.from_dict(op) for op in body.ops),
            sample_rate=body.sample_rate,
            duration_s=body.duration_s,
            base_revision=base_rev,
            target_revision=base_rev,
        )
    else:
        snap = _audio_hub.snapshot_patch(tenant_id, body.scene_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="No active soundscape for scene")
        patch = snap

    try:
        wav_bytes = _audio_projector.synthesize_patch(patch)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {
        "ok": True,
        "tenant_id": tenant_id,
        "scene_id": body.scene_id,
        "sample_rate": patch.sample_rate,
        "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
        "byte_length": len(wav_bytes),
    }


_AUDIO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>HBLLM Symbolic Soundscape</title>
<style>
  :root { color-scheme: dark; font-family: ui-sans-serif, system-ui, sans-serif; }
  body { margin: 0; background: #020617; color: #e2e8f0; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; gap: 8px; align-items: center; padding: 10px 14px; background: #0f172a; border-bottom: 1px solid #1e293b; flex-wrap: wrap; }
  input, button { background: #1e293b; color: #e2e8f0; border: 1px solid #334155; border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  button { cursor: pointer; background: #2563eb; border-color: #3b82f6; font-weight: 600; }
  button.secondary { background: #1e293b; border-color: #475569; }
  main { flex: 1; display: flex; overflow: hidden; }
  canvas { flex: 1; display: block; width: 100%; height: 100%; cursor: pointer; }
  aside { width: 320px; background: #0f172a; border-left: 1px solid #1e293b; padding: 12px; overflow-y: auto; font-size: 12px; }
  pre { white-space: pre-wrap; word-break: break-word; background: #020617; padding: 8px; border-radius: 6px; border: 1px solid #1e293b; }
  .pill { padding: 3px 8px; border-radius: 999px; background: #1e293b; font-size: 11px; }
</style>
</head>
<body>
<header>
  <strong>HBLLM Real-Time Symbolic Soundscape</strong>
  <input id="sceneInput" value="default" placeholder="scene_id" style="width:110px" />
  <input id="tokenInput" type="password" placeholder="JWT token (optional in dev)" style="width:220px" />
  <button id="connectBtn">Connect WS</button>
  <button id="playBtn" class="secondary">Play / Synthesize</button>
  <input id="wavInput" type="file" accept=".wav,audio/wav" style="display:none" />
  <button id="uploadBtn" class="secondary">De-render WAV</button>
  <span id="statusPill" class="pill">disconnected</span>
</header>
<main>
  <canvas id="timelineCanvas"></canvas>
  <aside>
    <div><strong>Acoustic Events:</strong> <span id="eventCount">0</span></div>
    <div><strong>Last seq:</strong> <span id="seqNum">0</span></div>
    <div><strong>Details / Residual:</strong></div>
    <pre id="logBox">Ready.</pre>
  </aside>
</main>
<script>
const canvas = document.getElementById('timelineCanvas');
const ctx = canvas.getContext('2d');
const statusPill = document.getElementById('statusPill');
const eventCountEl = document.getElementById('eventCount');
const seqNumEl = document.getElementById('seqNum');
const logBox = document.getElementById('logBox');
const sceneInput = document.getElementById('sceneInput');
const tokenInput = document.getElementById('tokenInput');

const urlParams = new URLSearchParams(window.location.search);
if (urlParams.get('token')) tokenInput.value = urlParams.get('token');
if (urlParams.get('scene_id')) sceneInput.value = urlParams.get('scene_id');

let ws = null;
let audioCtx = null;
let totalDuration = 1.0;
const events = new Map();

function ensureAudioCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === 'suspended') audioCtx.resume();
  return audioCtx;
}

function scheduleSoundNode(ac, node, startTime, baseStart, baseDur, baseGain) {
  if (!node) return;
  const pl = node.placement || {};
  const st = baseStart + (pl.start_s || 0);
  const dur = Math.max(0.015, pl.duration_s || baseDur || 0.25);
  const gainVal = Math.max(0.01, Math.min(1.0, baseGain * (pl.gain ?? 1.0)));

  if (node.op === 'mix' && node.children) {
    for (const c of node.children) scheduleSoundNode(ac, c, startTime, st, dur, gainVal);
    return;
  }
  if (node.op === 'sequence' && node.children) {
    let cur = st;
    for (const c of node.children) {
      const cd = c.placement?.duration_s || (dur / Math.max(1, node.children.length));
      scheduleSoundNode(ac, c, startTime, cur, cd, gainVal);
      cur += cd + (node.step_s || 0);
    }
    return;
  }
  if (node.op === 'repeat' && node.children) {
    const cnt = node.count || 0;
    const step = node.step_s || dur;
    for (let i = 0; i < cnt; i++) {
      for (const c of node.children) scheduleSoundNode(ac, c, startTime, st + i * step, dur, gainVal);
    }
    return;
  }
  if (node.op === 'speech') return;

  const t0 = startTime + st;
  const master = ac.createGain();
  const env = node.envelope || { attack_s: 0.01, decay_s: 0.05, sustain: 0.7, release_s: 0.05 };
  master.gain.setValueAtTime(0.0001, t0);
  master.gain.linearRampToValueAtTime(gainVal, t0 + Math.min(dur * 0.4, env.attack_s || 0.01));
  master.gain.linearRampToValueAtTime(gainVal * (env.sustain || 0.7), t0 + Math.min(dur * 0.7, (env.attack_s || 0.01) + (env.decay_s || 0.05)));
  master.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  master.connect(ac.destination);

  if (node.op === 'noise') {
    const len = Math.max(1, Math.floor(ac.sampleRate * dur));
    const buf = ac.createBuffer(1, len, ac.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    const src = ac.createBufferSource();
    src.buffer = buf;
    const filt = ac.createBiquadFilter();
    filt.type = 'bandpass';
    filt.frequency.setValueAtTime(node.spectral_centroid_hz || 1200, t0);
    filt.Q.setValueAtTime(Math.max(0.5, (node.spectral_centroid_hz || 1200) / Math.max(80, node.bandwidth_hz || 400)), t0);
    src.connect(filt);
    filt.connect(master);
    src.start(t0);
    src.stop(t0 + dur);
    return;
  }

  const f0 = Math.max(40, node.f0_hz || 440);
  const f1 = Math.max(40, node.f1_hz || f0);
  const harms = node.op === 'harmonic' && node.harmonics?.length ? node.harmonics : [1.0];
  for (let i = 0; i < harms.length; i++) {
    const osc = ac.createOscillator();
    const hg = ac.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(f0 * (i + 1), t0);
    if (node.op === 'chirp') osc.frequency.linearRampToValueAtTime(f1 * (i + 1), t0 + dur);
    hg.gain.setValueAtTime((harms[i] || 1) / harms.length, t0);
    osc.connect(hg);
    hg.connect(master);
    osc.start(t0);
    osc.stop(t0 + dur);
  }
}

function playAll() {
  const ac = ensureAudioCtx();
  const base = ac.currentTime + 0.05;
  for (const ev of events.values()) {
    const [start_s = 0, dur_s = 0.25, gain = 0.6] = ev.placement || [];
    scheduleSoundNode(ac, ev.node, base, start_s, dur_s, gain);
  }
}

function colorForOp(op) {
  const map = { tone: '#3b82f6', harmonic: '#22c55e', chirp: '#f59e0b', pulse: '#ef4444', noise: '#a855f7', speech: '#ec4899', mix: '#14b8a6' };
  return map[op] || '#64748b';
}

function renderTimeline() {
  canvas.width = canvas.clientWidth * (window.devicePixelRatio || 1);
  canvas.height = canvas.clientHeight * (window.devicePixelRatio || 1);
  ctx.fillStyle = '#0f172a';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  const durMax = Math.max(1.0, totalDuration);
  const pad = 32;
  const w = Math.max(100, canvas.width - pad * 2);
  const h = Math.max(100, canvas.height - pad * 2);

  for (const ev of events.values()) {
    const [st = 0, dur = 0.25, gain = 0.6] = ev.placement || [];
    const op = ev.node?.op || 'tone';
    const freq = ev.node?.f0_hz || ev.node?.spectral_centroid_hz || 440;
    const x = pad + (st / durMax) * w;
    const bw = Math.max(6, (dur / durMax) * w);
    const yNorm = Math.min(1, Math.max(0, Math.log2(Math.max(40, freq) / 40) / 7));
    const y = pad + (1 - yNorm) * (h - 28);
    ctx.fillStyle = colorForOp(op);
    ctx.globalAlpha = Math.max(0.35, Math.min(1.0, gain));
    ctx.fillRect(x, y, bw, 22);
    ctx.globalAlpha = 1;
    ctx.fillStyle = '#f8fafc';
    ctx.font = '12px ui-sans-serif, system-ui, sans-serif';
    const label = ev.node?.text ? `${op}: "${ev.node.text}"` : `${op} (${Math.round(freq)}Hz)`;
    ctx.fillText(label, x + 4, y + 15);
  }
  eventCountEl.textContent = String(events.size);
}

function applyPatch(patch) {
  if (patch.duration_s) totalDuration = Math.max(totalDuration, patch.duration_s);
  if (patch.seq) seqNumEl.textContent = String(patch.seq);
  for (const op of (patch.ops || [])) {
    if (op.op === 'clear') { events.clear(); totalDuration = 1.0; }
    else if (op.op === 'remove') events.delete(op.id);
    else if (op.op === 'upsert') events.set(op.id, { id: op.id, track: op.track || 0, placement: op.placement || [0,0.25,0.6,0,0], node: op.node });
    else if (op.op === 'modulate' && events.has(op.id)) events.get(op.id).placement = op.placement;
  }
  renderTimeline();
}

function connect() {
  if (ws) ws.close();
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const sceneId = encodeURIComponent(sceneInput.value || 'default');
  const tok = encodeURIComponent(tokenInput.value || '');
  ws = new WebSocket(`${proto}://${location.host}/studio/audio/ws?scene_id=${sceneId}&token=${tok}`);
  ws.onopen = () => { statusPill.textContent = 'connected'; };
  ws.onclose = () => { statusPill.textContent = 'disconnected'; };
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'audio.patch') applyPatch(msg);
    else logBox.textContent = JSON.stringify(msg, null, 2);
  };
}

document.getElementById('connectBtn').onclick = connect;
document.getElementById('playBtn').onclick = playAll;
const wavInput = document.getElementById('wavInput');
document.getElementById('uploadBtn').onclick = () => wavInput.click();
wavInput.onchange = async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const buf = await file.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  const b64 = btoa(bin);
  const headers = { 'Content-Type': 'application/json' };
  if (tokenInput.value) headers['Authorization'] = `Bearer ${tokenInput.value}`;
  const resp = await fetch('/studio/audio/de-render', {
    method: 'POST',
    headers,
    body: JSON.stringify({ wav_b64: b64, scene_id: sceneInput.value || 'default', verify: true })
  });
  const data = await resp.json();
  logBox.textContent = JSON.stringify(data.verification || data, null, 2);
  if (data.patch) applyPatch(data.patch);
};

window.addEventListener('resize', renderTimeline);
renderTimeline();
</script>
</body>
</html>
"""


@router.get("/studio/audio", response_class=HTMLResponse)
async def get_studio_audio_page() -> HTMLResponse:
    """Serve the self-contained WebAudio real-time soundscape studio page."""
    return HTMLResponse(content=_AUDIO_HTML)
