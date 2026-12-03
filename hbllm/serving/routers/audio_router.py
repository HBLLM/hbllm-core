"""Audio transcription, synthesis, voice preferences, speaker enrollment, and audio WebSocket routes."""

from __future__ import annotations

import asyncio
import logging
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


@router.post("/v1/audio/transcribe")
async def audio_transcribe(api_req: Request, file: UploadFile = File(...)) -> Any:
    """Upload an audio file and transcribe it to text using NVIDIA Whisper / Local fallback."""
    import asyncio
    import os
    import shutil
    import tempfile

    from fastapi import HTTPException

    # Write file to temp location
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        temp_file_path = tmp.name
        shutil.copyfileobj(file.file, tmp)

    try:
        bus = _state.get("bus")
        if bus and hasattr(bus, "request"):
            try:
                msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="api_server",
                    topic="sensory.audio.in",
                    payload={"file_path": temp_file_path},
                )
                resp = await asyncio.wait_for(
                    bus.request("sensory.audio.in", msg, timeout=30.0), timeout=30.0
                )
                if resp and resp.type != MessageType.ERROR:
                    text = resp.payload.get("text", "")
                    return {"text": text}
            except Exception as e:
                logger.debug(
                    "Transcription via message bus failed: %s. Falling back to direct call.", e
                )

        # Direct call fallback
        from hbllm.perception.audio_in_node import AudioInputNode

        node = AudioInputNode(node_id="api_temp_audio_in")
        text = await node._transcribe_file(temp_file_path)
        return {"text": text}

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
    """Synthesize text to audio using NVIDIA Riva / Local SpeechT5 fallback."""
    import os

    from fastapi import HTTPException
    from fastapi.responses import FileResponse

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
                    topic="sensory.audio.out",
                    payload={"text": text},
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
            topic="sensory.audio.out",
            payload={"text": text},
        )
        resp = await node.handle_synthesize(msg)
        if resp and resp.type != MessageType.ERROR:
            audio_path = resp.payload.get("audio_path")
            if audio_path and os.path.exists(audio_path):
                return FileResponse(audio_path, media_type="audio/wav")
        raise HTTPException(status_code=500, detail="Audio synthesis failed")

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
        try:
            payload = pyjwt.decode(
                token, secret_key, algorithms=["HS256"], options={"require": ["tenant_id"]}
            )
            tenant_id = payload.get("tenant_id", "")
            if not tenant_id:
                await ws.close(code=1008, reason="Token missing tenant_id")
                return
            user_id = payload.get("user_id") or tenant_id
        except pyjwt.ExpiredSignatureError:
            await ws.close(code=1008, reason="Token expired")
            return
        except pyjwt.InvalidTokenError:
            await ws.close(code=1008, reason="Invalid token")
            return

    await ws.accept()
    logger.info("Audio WebSocket connected: tenant=%s user=%s", tenant_id, user_id)

    bus = _state.get("bus")
    if not bus:
        await ws.send_json({"type": "error", "message": "Bus not initialized"})
        await ws.close(code=1011)
        return

    # ── Subscribe to audio response chunks ──
    audio_queue: asyncio.Queue[dict] = asyncio.Queue()

    async def _on_audio_chunk(msg: Message) -> None:
        if msg.session_id == session_id:
            logger.info(
                "[AudioWS] Received audio chunk for session %s: %d hex chars, sr=%s, final=%s",
                session_id[:8],
                len(msg.payload.get("audio", "")),
                msg.payload.get("sample_rate"),
                msg.payload.get("is_final"),
            )
            await audio_queue.put(
                {
                    "type": "audio_chunk",
                    "audio": msg.payload.get("audio", ""),
                    "sample_rate": msg.payload.get("sample_rate", 24000),
                    "is_final": msg.payload.get("is_final", False),
                    "text": msg.payload.get("text", ""),
                }
            )

    async def _on_output(msg: Message) -> None:
        logger.info(
            "[AudioWS] sensory.output received: session=%s (ours=%s), text=%s",
            (msg.session_id or "")[:8],
            session_id[:8],
            (msg.payload.get("text", ""))[:50],
        )
        if msg.session_id == session_id:
            text = msg.payload.get("text", "")
            await audio_queue.put(
                {
                    "type": "response_text",
                    "text": text,
                }
            )
            # Auto-trigger TTS for voice chat responses
            if text.strip():
                logger.info(
                    "[AudioWS] Triggering TTS for session %s: '%s'", session_id[:8], text[:50]
                )
                tts_msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="audio_ws",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    topic="sensory.audio.out",
                    payload={"text": text, "stream": True},
                )
                await bus.publish("sensory.audio.out", tts_msg)

    async def _on_transcription(msg: Message) -> None:
        if msg.session_id == session_id:
            await audio_queue.put(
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
                try:
                    await ws.send_json(data)
                except Exception:
                    break
        except asyncio.CancelledError:
            pass

    send_task = asyncio.create_task(_send_loop())

    try:
        while True:
            data = await ws.receive_json()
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
                    topic="sensory.audio.stream",
                    payload={
                        "chunk": chunk_data,
                        "sample_rate": data.get("sample_rate", 16000),
                        "is_final": data.get("is_final", False),
                    },
                )
                await bus.publish("sensory.audio.stream", stream_msg)

            elif msg_type == "config":
                # Update voice config
                config_msg = Message(
                    type=MessageType.EVENT,
                    source_node_id="audio_ws",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    topic="voice.config",
                    payload={
                        "tenant_id": tenant_id,
                        "voice_id": data.get("voice_id", "af_heart"),
                        "speed": data.get("speed", 1.0),
                        "backend": data.get("backend", "kokoro"),
                        "emotion": data.get("emotion"),
                    },
                )
                await bus.publish("voice.config", config_msg)
                await ws.send_json({"type": "config_ack", "status": "updated"})

            elif msg_type == "synthesize":
                # Direct TTS request
                tts_msg = Message(
                    type=MessageType.QUERY,
                    source_node_id="audio_ws",
                    tenant_id=tenant_id,
                    session_id=session_id,
                    topic="sensory.audio.out",
                    payload={
                        "text": data.get("text", ""),
                        "stream": True,
                    },
                )
                await bus.publish("sensory.audio.out", tts_msg)

            elif msg_type == "query":
                # Client-side transcribed text → send to brain for response + TTS
                text = data.get("text", "").strip()
                if text:
                    logger.info("Voice query from %s: '%s'", tenant_id, text[:80])

                    # Send transcription event so frontend gets confirmation
                    trans_msg = Message(
                        type=MessageType.EVENT,
                        source_node_id="audio_ws",
                        tenant_id=tenant_id,
                        session_id=session_id,
                        topic="sensory.transcription",
                        payload={"text": text},
                    )
                    await bus.publish("sensory.transcription", trans_msg)

                    # Forward to brain router for response
                    query_msg = Message(
                        type=MessageType.QUERY,
                        source_node_id="audio_ws",
                        tenant_id=tenant_id,
                        session_id=session_id,
                        topic="router.query",
                        payload={"text": text, "source": "voice_chat"},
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
