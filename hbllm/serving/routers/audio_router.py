"""Audio transcription, synthesis, voice preferences, speaker enrollment, and audio WebSocket routes."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any

from fastapi import (
    APIRouter,
    File,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)

from hbllm.network.messages import Message, MessageType
from hbllm.serving.auth import require_authenticated_tenant
from hbllm.serving.state import _state

logger = logging.getLogger(__name__)
router = APIRouter()


_MAX_AUDIO_UPLOAD_BYTES = 25 * 1024 * 1024


@router.post("/v1/audio/transcribe")
async def audio_transcribe(api_req: Request, file: UploadFile = File(...)) -> Any:
    """Upload an audio file and transcribe it locally (authenticated, bounded, no side-effect)."""
    import os
    import tempfile

    from hbllm.serving.auth import resolve_authenticated_principal

    tenant_id = require_authenticated_tenant(api_req)
    principal_id = resolve_authenticated_principal(api_req, tenant_id)

    raw_bytes = await file.read(_MAX_AUDIO_UPLOAD_BYTES + 1)
    if len(raw_bytes) > _MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio upload exceeds maximum size limit")

    # Write file to temp location
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_file_path = tmp.name
        tmp.write(raw_bytes)

    try:
        bus = _state.get("bus")
        if bus and hasattr(bus, "request"):
            try:
                msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="api_server",
                    tenant_id=tenant_id,
                    topic="sensory.audio.in",
                    payload={
                        "file_path": temp_file_path,
                        "principal_id": principal_id,
                        "dispatch_dialogue": False,
                        "read_only": True,
                    },
                )
                resp = await asyncio.wait_for(
                    bus.request("sensory.audio.in", msg, timeout=30.0), timeout=30.0
                )
                if resp and resp.type != MessageType.ERROR:
                    text = resp.payload.get("text", "")
                    return {"text": text, "tenant_id": tenant_id, "principal_id": principal_id}
            except Exception as e:
                logger.debug(
                    "Transcription via message bus failed: %s. Falling back to direct call.", e
                )

        # Direct call fallback
        from hbllm.perception.audio_in_node import AudioInputNode

        node = AudioInputNode(node_id="api_temp_audio_in")
        text = await node._transcribe_file(temp_file_path)
        return {"text": text, "tenant_id": tenant_id, "principal_id": principal_id}

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Audio transcription endpoint failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        try:
            if os.path.exists(temp_file_path):
                os.unlink(temp_file_path)
        except Exception as e:
            logger.debug("[Api] non-critical error: %s", e)


@router.post("/v1/audio/synthesize")
async def audio_synthesize(api_req: Request, request: dict) -> Any:
    """Synthesize text to audio locally-first (authenticated, tenant/principal scoped)."""
    import os

    from fastapi.responses import FileResponse

    from hbllm.serving.auth import resolve_authenticated_principal

    tenant_id = require_authenticated_tenant(api_req)
    principal_id = resolve_authenticated_principal(api_req, tenant_id)
    text = request.get("text", "")
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text' parameter in JSON request body")

    try:
        bus = _state.get("bus")
        if bus and hasattr(bus, "request"):
            try:
                msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="api_server",
                    tenant_id=tenant_id,
                    topic="sensory.audio.out",
                    payload={"text": text, "principal_id": principal_id},
                )
                resp = await asyncio.wait_for(
                    bus.request("sensory.audio.out", msg, timeout=30.0), timeout=30.0
                )
                if resp and resp.type != MessageType.ERROR:
                    audio_path = resp.payload.get("audio_path")
                    if audio_path and os.path.exists(audio_path):
                        return FileResponse(audio_path, media_type="audio/wav")
            except Exception as e:
                logger.debug(
                    "Synthesis via message bus failed: %s. Falling back to direct call.", e
                )

        # Direct call fallback
        from hbllm.perception.audio_out_node import AudioOutputNode

        node = AudioOutputNode(node_id="api_temp_audio_out")
        msg = Message(
            type=MessageType.QUERY,
            source_node_id="api_server",
            tenant_id=tenant_id,
            topic="sensory.audio.out",
            payload={"text": text, "principal_id": principal_id},
        )
        resp = await node.handle_synthesize(msg)
        if resp and resp.type != MessageType.ERROR:
            audio_path = resp.payload.get("audio_path")
            if audio_path and os.path.exists(audio_path):
                return FileResponse(audio_path, media_type="audio/wav")
        raise HTTPException(status_code=500, detail="Audio synthesis failed")

    except HTTPException:
        raise
    except Exception as e:
        logger.error("Audio synthesis endpoint failed: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/v1/audio/voices")
async def list_voices(backend: str = "kokoro") -> Any:
    """List available TTS voices for a backend."""
    from hbllm.perception.voice_config import TTSBackend, VoiceRegistry

    try:
        data_dir = _state.get("config")
        db_path = "workspace/audio/voice_preferences.db"
        if data_dir and hasattr(data_dir, "data_dir"):
            db_path = f"{data_dir.data_dir}/voice_preferences.db"

        registry = VoiceRegistry(db_path)
        voices = registry.list_voices(TTSBackend(backend))
        return {"voices": voices, "backend": backend}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# ── Speaker Identification ────────────────────────────────────────────────


@router.post("/studio/voice/speakers/enroll")
async def enroll_speaker(request: Request) -> Any:
    """
    Enroll a speaker's voice for identification.

    JSON body:
        speaker_id: str — unique identifier
        speaker_name: str — display name
        audio_hex: str — hex-encoded 16-bit PCM audio (at least 3s)
        sample_rate: int — sample rate (default 16000)
    """
    bus = _state.get("bus")
    if not bus:
        raise HTTPException(status_code=503, detail="Bus not initialized")

    data = await request.json()
    speaker_id = data.get("speaker_id", "").strip()
    if not speaker_id:
        raise HTTPException(status_code=400, detail="speaker_id is required")

    tenant_id = require_authenticated_tenant(request)

    msg = Message(
        type=MessageType.QUERY,
        source_node_id="api",
        tenant_id=tenant_id,
        topic="speaker.enroll",
        payload={
            "speaker_id": speaker_id,
            "speaker_name": data.get("speaker_name", speaker_id),
            "pcm_bytes": data.get("audio_hex", ""),
            "sample_rate": data.get("sample_rate", 16000),
        },
    )
    try:
        resp = await asyncio.wait_for(
            bus.request("speaker.enroll", msg, timeout=15.0), timeout=15.0
        )
        return resp.payload
    except (TimeoutError, asyncio.TimeoutError):
        raise HTTPException(status_code=504, detail="Speaker enrollment timed out")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/studio/voice/speakers")
async def list_speakers(request: Request) -> Any:
    """List all enrolled speakers for a tenant."""
    bus = _state.get("bus")
    if not bus:
        raise HTTPException(status_code=503, detail="Bus not initialized")

    tenant_id = require_authenticated_tenant(request)
    msg = Message(
        type=MessageType.QUERY,
        source_node_id="api",
        tenant_id=tenant_id,
        topic="speaker.list",
        payload={},
    )
    try:
        resp = await asyncio.wait_for(bus.request("speaker.list", msg, timeout=5.0), timeout=5.0)
        return resp.payload
    except (TimeoutError, asyncio.TimeoutError):
        raise HTTPException(status_code=504, detail="Speaker list timed out")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/studio/voice/speakers/{speaker_id}")
async def delete_speaker(speaker_id: str, request: Request) -> Any:
    """Delete an enrolled speaker profile."""
    bus = _state.get("bus")
    if not bus:
        raise HTTPException(status_code=503, detail="Bus not initialized")

    tenant_id = require_authenticated_tenant(request)
    msg = Message(
        type=MessageType.QUERY,
        source_node_id="api",
        tenant_id=tenant_id,
        topic="speaker.delete",
        payload={"speaker_id": speaker_id},
    )
    try:
        resp = await asyncio.wait_for(bus.request("speaker.delete", msg, timeout=5.0), timeout=5.0)
        return resp.payload
    except (TimeoutError, asyncio.TimeoutError):
        raise HTTPException(status_code=504, detail="Speaker delete timed out")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.websocket("/v1/audio/ws")
async def audio_websocket(ws: WebSocket) -> None:
    """
    Bidirectional WebSocket for real-time voice streaming.

    **Inbound** (client → server): JSON messages with audio chunks
        {"type": "audio", "chunk": "<hex-encoded-pcm>", "sample_rate": 16000}
        {"type": "audio", "chunk": "...", "is_final": true}
        {"type": "config", "voice_id": "af_heart", "speed": 1.0}

    **Outbound** (server → client): JSON messages with transcription + audio
        {"type": "transcription", "text": "Hello there"}
        {"type": "audio_chunk", "audio": "<hex-pcm>", "sample_rate": 24000, "is_final": false}
        {"type": "audio_chunk", "audio": "...", "is_final": true, "text": "..."}
        {"type": "response_text", "text": "Full response text"}

    Authentication: Pass JWT as query param: ws://host/v1/audio/ws?token=<jwt>
    """
    import os

    import jwt as pyjwt

    # ── Auth (fail closed unless JWT verifies tenant_id) ──
    token = ws.query_params.get("token", "")
    device_id = (ws.query_params.get("device_id") or "audio_ws").strip() or "audio_ws"
    session_id = str(uuid.uuid4())
    unsafe_dev_auth = os.environ.get("HBLLM_UNSAFE_DEV_AUTH", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    if not token and os.environ.get("HBLLM_ENV", "").lower() != "production" and unsafe_dev_auth:
        from hbllm.security.identity_resolver import resolve_sovereign_identity

        tenant_id, _ = resolve_sovereign_identity()
        user_id = tenant_id
    else:
        if not token:
            await ws.close(code=1008, reason="Missing authentication token")
            return
        secret_key = os.environ.get("HBLLM_JWT_SECRET", "")
        if not secret_key:
            auth_mw = next(
                (
                    m
                    for m in getattr(ws.app, "user_middleware", [])
                    if hasattr(m, "kwargs") and "secret_key" in m.kwargs
                ),
                None,
            )
            if auth_mw:
                secret_key = auth_mw.kwargs.get("secret_key", "")
        if not secret_key:
            await ws.close(code=1011, reason="Server auth not configured")
            return
        decode_kwargs: dict[str, Any] = {
            "algorithms": ["HS256"],
            "options": {"require": ["tenant_id", "exp"]},
        }
        expected_iss = os.environ.get("HBLLM_JWT_ISSUER", "").strip()
        expected_aud = os.environ.get("HBLLM_JWT_AUDIENCE", "").strip()
        if expected_iss:
            decode_kwargs["issuer"] = expected_iss
        if expected_aud:
            decode_kwargs["audience"] = expected_aud
        try:
            payload = pyjwt.decode(token, secret_key, **decode_kwargs)
            tenant_id = payload.get("tenant_id", "")
            if not tenant_id:
                await ws.close(code=1008, reason="Token missing tenant_id")
                return
            raw_uid = payload.get("user_id") or payload.get("sub") or ""
            user_id = str(raw_uid).strip()
            if not user_id:
                await ws.close(code=1008, reason="Token missing user_id/sub")
                return
            token_exp: float | None = (
                float(payload["exp"]) if payload.get("exp") is not None else None
            )
        except pyjwt.ExpiredSignatureError:
            await ws.close(code=1008, reason="Token expired")
            return
        except pyjwt.InvalidTokenError:
            await ws.close(code=1008, reason="Invalid token")
            return
    if "token_exp" not in locals():
        token_exp = None

    await ws.accept()
    logger.info("Audio WebSocket connected: tenant=%s user=%s", tenant_id, user_id)

    bus = _state.get("bus")
    if not bus:
        await ws.send_json({"type": "error", "message": "Bus not initialized"})
        await ws.close(code=1011)
        return

    # ── Subscribe to audio response chunks (bounded + tenant/principal-verified, CU-R06/MM-037) ──
    audio_queue: asyncio.Queue[dict] = asyncio.Queue(maxsize=128)
    dropped_frames = 0

    def _enqueue_bounded(item: dict) -> None:
        nonlocal dropped_frames
        try:
            audio_queue.put_nowait(item)
        except asyncio.QueueFull:
            dropped_frames += 1
            if item.get("is_final") or item.get("type") == "error":
                try:
                    audio_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
                try:
                    audio_queue.put_nowait({**item, "overflow_dropped": dropped_frames})
                except asyncio.QueueFull:
                    pass
            logger.warning(
                "Audio WS queue full for tenant=%s session=%s; dropped=%d",
                tenant_id,
                session_id[:8],
                dropped_frames,
            )

    def _principal_allowed(msg: Message) -> bool:
        """Fail-closed outbound scoping (CU-R06): require matching principal and device."""
        msg_pid = str(msg.payload.get("principal_id") or "").strip()
        if not msg_pid or msg_pid != user_id:
            return False
        msg_dev = str(getattr(msg, "device_id", "") or msg.payload.get("device_id") or "").strip()
        if msg_dev and msg_dev != device_id:
            return False
        return True

    async def _on_audio_chunk(msg: Message) -> None:
        if (
            msg.session_id == session_id
            and (msg.tenant_id or "") == tenant_id
            and _principal_allowed(msg)
        ):
            _enqueue_bounded(
                {
                    "type": "audio_chunk",
                    "audio": msg.payload.get("audio", ""),
                    "sample_rate": msg.payload.get("sample_rate", 24000),
                    "is_final": msg.payload.get("is_final", False),
                    "text": msg.payload.get("text", ""),
                }
            )

    async def _on_output(msg: Message) -> None:
        if (
            msg.session_id == session_id
            and (msg.tenant_id or "") == tenant_id
            and _principal_allowed(msg)
        ):
            text = msg.payload.get("text", "")
            _enqueue_bounded({"type": "response_text", "text": text})
            if text.strip():
                tts_msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="audio_ws",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    device_id=device_id,
                    topic="sensory.audio.out",
                    payload={"text": text, "stream": True, "principal_id": user_id},
                )
                await bus.publish("sensory.audio.out", tts_msg)

    async def _on_transcription(msg: Message) -> None:
        if (
            msg.session_id == session_id
            and (msg.tenant_id or "") == tenant_id
            and _principal_allowed(msg)
        ):
            _enqueue_bounded(
                {
                    "type": "transcription",
                    "text": msg.payload.get("text", ""),
                    "speaker_id": msg.payload.get("speaker_id", "unknown"),
                    "speaker_name": msg.payload.get("speaker_name", ""),
                    "speaker_confidence": msg.payload.get("speaker_confidence", 0.0),
                }
            )

    sub_chunk = await bus.subscribe("sensory.audio.chunk", _on_audio_chunk)
    sub_output = await bus.subscribe("sensory.output", _on_output)
    sub_transcription = await bus.subscribe("sensory.transcription", _on_transcription)

    # ── Background task: forward audio responses to WebSocket ──
    async def _send_loop() -> None:
        try:
            while True:
                data = await audio_queue.get()
                if token_exp is not None and time.time() >= token_exp:
                    try:
                        await ws.close(code=1008, reason="Token expired before outbound send")
                    except Exception as exc:
                        logger.debug("Audio WS expired close failed: %s", exc)
                    break
                try:
                    await ws.send_json(data)
                except Exception:
                    break
        except asyncio.CancelledError:
            pass

    send_task = asyncio.create_task(_send_loop())

    try:
        while True:
            if token_exp is not None and time.time() >= token_exp:
                await ws.close(code=1008, reason="Token expired mid-session")
                break
            idle_timeout = (
                max(0.1, min(30.0, token_exp - time.time())) if token_exp is not None else 30.0
            )
            try:
                data = await asyncio.wait_for(ws.receive_json(), timeout=idle_timeout)
            except asyncio.TimeoutError:
                if token_exp is not None and time.time() >= token_exp:
                    await ws.close(code=1008, reason="Token expired while idle")
                    break
                continue
            msg_type = data.get("type", "audio")

            if msg_type == "audio":
                # Forward audio chunk to ASR
                chunk_data = data.get("chunk", "")
                logger.debug(
                    "WS audio chunk received: %d hex chars, sr=%s, final=%s",
                    len(chunk_data),
                    data.get("sample_rate"),
                    data.get("is_final"),
                )
                stream_msg = Message(
                    type=MessageType.EVENT,
                    source_node_id="audio_ws",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    device_id=device_id,
                    topic="sensory.audio.stream",
                    payload={
                        "chunk": chunk_data,
                        "sample_rate": data.get("sample_rate", 16000),
                        "is_final": data.get("is_final", False),
                        "principal_id": user_id,
                    },
                )
                await bus.publish("sensory.audio.stream", stream_msg)

            elif msg_type == "config":
                # Update voice config (honest dispatched ack, not unverified "updated")
                config_msg = Message(
                    type=MessageType.EVENT,
                    source_node_id="audio_ws",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    device_id=device_id,
                    topic="voice.config",
                    payload={
                        "tenant_id": tenant_id,
                        "principal_id": user_id,
                        "voice_id": data.get("voice_id", "af_heart"),
                        "speed": data.get("speed", 1.0),
                        "backend": data.get("backend", "kokoro"),
                        "emotion": data.get("emotion"),
                    },
                )
                await bus.publish("voice.config", config_msg)
                await ws.send_json(
                    {"type": "config_ack", "status": "dispatched", "verified": False}
                )

            elif msg_type == "synthesize":
                # Direct TTS request
                tts_msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="audio_ws",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    device_id=device_id,
                    topic="sensory.audio.out",
                    payload={
                        "text": data.get("text", ""),
                        "stream": True,
                        "principal_id": user_id,
                    },
                )
                await bus.publish("sensory.audio.out", tts_msg)

            elif msg_type == "query":
                # Client-side transcribed text → send to brain for response + TTS
                text = data.get("text", "").strip()
                if text:
                    logger.info(
                        "Voice query from tenant=%s chars=%d [redacted]", tenant_id, len(text)
                    )

                    # Send transcription event so frontend gets confirmation
                    trans_msg = Message(
                        type=MessageType.EVENT,
                        source_node_id="audio_ws",
                        tenant_id=tenant_id,
                        session_id=session_id,
                        device_id=device_id,
                        topic="sensory.transcription",
                        payload={"text": text, "principal_id": user_id},
                    )
                    await bus.publish("sensory.transcription", trans_msg)

                    # Forward to brain router for response
                    query_msg = Message(
                        type=MessageType.QUERY,
                        source_node_id="audio_ws",
                        tenant_id=tenant_id,
                        session_id=session_id,
                        device_id=device_id,
                        topic="router.query",
                        payload={"text": text, "source": "voice_chat", "principal_id": user_id},
                    )
                    asyncio.create_task(bus.publish("router.query", query_msg))

    except WebSocketDisconnect:
        logger.info("Audio WebSocket disconnected: tenant=%s", tenant_id)
    except Exception as e:
        logger.error("Audio WebSocket error: %s", e)
    finally:
        send_task.cancel()
        try:
            await send_task
        except asyncio.CancelledError:
            pass
        await bus.unsubscribe(sub_chunk)
        await bus.unsubscribe(sub_output)
        await bus.unsubscribe(sub_transcription)
