"""
Shared SSRF-gated, DNS-pinned REST client for optional NVIDIA Cloud Whisper ASR.

Consolidates the duplicate ``httpx.AsyncClient`` implementations previously
living in ``audio_in_node.py`` and ``moonshine_speech_provider.py`` onto the
stdlib-only :mod:`hbllm.security.outbound_http` transport gate.
"""

from __future__ import annotations

import json
import os
import secrets
import ssl
from collections.abc import Mapping

from hbllm.security.outbound_http import (
    DnsResolver,
    OutboundHttpError,
    OutboundHttpPolicy,
    default_dns_resolver,
    pinned_http_request,
    validate_outbound_url,
)

DEFAULT_NVIDIA_ASR_URL = "https://integrate.api.nvidia.com/v1/audio/transcriptions"
DEFAULT_NVIDIA_ASR_MODEL = "openai/whisper-large-v3"
MAX_NVIDIA_AUDIO_BYTES = 25 * 1024 * 1024

# Fail-closed default: HTTPS only, no restricted/loopback IPs, no redirects
# (prevents Bearer token forwarding or redirect SSRF), bounded response body.
DEFAULT_NVIDIA_ASR_POLICY = OutboundHttpPolicy(
    allowed_hosts=None,
    allow_loopback=False,
    max_redirects=0,
    max_response_bytes=1_048_576,
    timeout_seconds=60.0,
)


def resolve_nvidia_asr_url(override: str | None = None) -> str:
    """Return configured ``NVIDIA_ASR_URL`` or the default NVIDIA Cloud endpoint."""
    if override is not None:
        return override
    return os.getenv("NVIDIA_ASR_URL", DEFAULT_NVIDIA_ASR_URL)


def _sanitize_disposition_token(raw: str, fallback: str) -> str:
    cleaned = os.path.basename(raw).replace('"', "").replace("\r", "").replace("\n", "")
    cleaned = cleaned.replace("\0", "").strip()
    return cleaned or fallback


def encode_multipart_form_data(
    fields: Mapping[str, str],
    *,
    file_field: str,
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> tuple[str, bytes]:
    """Encode a deterministic ``multipart/form-data`` payload using stdlib only."""
    boundary = f"----hbllm-{secrets.token_hex(16)}"
    safe_file_field = _sanitize_disposition_token(file_field, "file")
    safe_filename = _sanitize_disposition_token(filename, "audio.wav")
    safe_ctype = content_type.replace("\r", "").replace("\n", "").replace("\0", "").strip()
    if not safe_ctype:
        safe_ctype = "application/octet-stream"

    parts: list[bytes] = []
    for key, value in fields.items():
        safe_key = _sanitize_disposition_token(key, "field")
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{safe_key}"\r\n'
            f"\r\n"
            f"{value}\r\n".encode()
        )

    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{safe_file_field}"; '
        f'filename="{safe_filename}"\r\n'
        f"Content-Type: {safe_ctype}\r\n"
        f"\r\n".encode()
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return f"multipart/form-data; boundary={boundary}", b"".join(parts)


def transcribe_nvidia_audio_bytes(
    audio_bytes: bytes,
    api_key: str,
    *,
    filename: str = "audio.wav",
    url: str | None = None,
    model: str = DEFAULT_NVIDIA_ASR_MODEL,
    policy: OutboundHttpPolicy | None = None,
    resolver: DnsResolver = default_dns_resolver,
    ssl_context: ssl.SSLContext | None = None,
) -> str:
    """
    Upload audio bytes to NVIDIA Whisper REST ASR via DNS-pinned outbound HTTP.

    Raises :class:`OutboundHttpError` on policy violations, redirects, non-2xx
    statuses, oversized payloads/responses, or network/TLS errors.
    """
    if len(audio_bytes) > MAX_NVIDIA_AUDIO_BYTES:
        raise OutboundHttpError(
            f"audio payload exceeds MAX_NVIDIA_AUDIO_BYTES ({MAX_NVIDIA_AUDIO_BYTES})"
        )
    target_url = resolve_nvidia_asr_url(url)
    effective_policy = policy or DEFAULT_NVIDIA_ASR_POLICY
    validate_outbound_url(effective_policy, target_url)

    content_type, body = encode_multipart_form_data(
        {"model": model},
        file_field="file",
        filename=filename,
        content_type="audio/wav",
        file_bytes=audio_bytes,
    )
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": content_type,
        "Accept": "application/json",
    }
    resp = pinned_http_request(
        effective_policy,
        "POST",
        target_url,
        headers=headers,
        body=body,
        resolver=resolver,
        ssl_context=ssl_context,
    )
    resp.raise_for_status()
    try:
        payload = json.loads(resp.content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OutboundHttpError(f"invalid JSON from NVIDIA ASR endpoint: {exc}") from exc
    if not isinstance(payload, dict):
        raise OutboundHttpError("unexpected non-object JSON payload from NVIDIA ASR endpoint")
    return str(payload.get("text", "")).strip()


__all__ = [
    "DEFAULT_NVIDIA_ASR_MODEL",
    "DEFAULT_NVIDIA_ASR_POLICY",
    "DEFAULT_NVIDIA_ASR_URL",
    "MAX_NVIDIA_AUDIO_BYTES",
    "encode_multipart_form_data",
    "resolve_nvidia_asr_url",
    "transcribe_nvidia_audio_bytes",
]
