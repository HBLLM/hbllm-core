"""Security, real-loopback HTTP/TLS, webhook-tenant, and NVIDIA ASR SSRF tests."""

from __future__ import annotations

import http.client
import json
import os
import ssl
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from hbllm.actions.browser_node import BrowserNode
from hbllm.network.messages import Message, MessageType
from hbllm.perception.audio_in_node import AudioInputNode
from hbllm.perception.nvidia_asr import (
    MAX_NVIDIA_AUDIO_BYTES,
    encode_multipart_form_data,
    transcribe_nvidia_audio_bytes,
)
from hbllm.perception.providers.moonshine_speech_provider import MoonshineSpeechProvider
from hbllm.security.outbound_http import (
    OutboundHttpError,
    OutboundHttpPolicy,
    PinnedHttpResponse,
    _open_pinned_connection,
    is_loopback_ip,
    pinned_http_request,
    resolve_and_authorize_connect,
)
from hbllm.serving.notifications import Notification, WebhookBackend


class _LoopbackHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/redir1":
            self.send_response(302)
            self.send_header("Location", "/final")
            self.end_headers()
        elif self.path == "/loop_a":
            self.send_response(302)
            self.send_header("Location", "/loop_b")
            self.end_headers()
        elif self.path == "/loop_b":
            self.send_response(302)
            self.send_header("Location", "/loop_a")
            self.end_headers()
        elif self.path == "/hop1":
            self.send_response(302)
            self.send_header("Location", "/hop2")
            self.end_headers()
        elif self.path == "/hop2":
            self.send_response(302)
            self.send_header("Location", "/final")
            self.end_headers()
        elif self.path == "/big":
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(b"x" * 131_072)
        elif self.path == "/final":
            host = self.headers.get("Host", "")
            body = f"ok host={host}".encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/cross-origin":
            port = self.server.server_address[1]  # type: ignore[union-attr]
            self.send_response(302)
            self.send_header("Location", f"http://other.example.test:{port}/echo-auth")
            self.end_headers()
        elif self.path == "/echo-auth":
            sensitive = {
                k.lower(): v
                for k, v in self.headers.items()
                if k.lower()
                in (
                    "authorization",
                    "proxy-authorization",
                    "cookie",
                    "x-api-key",
                    "x-hook-secret",
                    "x-auth-token",
                    "x-webhook-signature",
                    "x-benign",
                )
            }
            body = json.dumps(sensitive, sort_keys=True).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        if self.path == "/hook-redir":
            self.send_response(307)
            self.send_header("Location", "/hook-ok")
            self.end_headers()
        elif self.path == "/hook-ok":
            secret = self.headers.get("X-Hook-Secret", "")
            body = f"delivered:{secret}".encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/v1/audio/transcriptions":
            auth = self.headers.get("Authorization", "")
            ctype = self.headers.get("Content-Type", "")
            if auth != "Bearer nv-test-key" or not ctype.startswith("multipart/form-data;"):
                self.send_response(401)
                self.end_headers()
                return
            assert b"openai/whisper-large-v3" in raw_body
            assert b"RIFFDATA" in raw_body
            body = json.dumps({"text": "pinned transcript"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/v1/audio/redir":
            self.send_response(307)
            self.send_header("Location", "/v1/audio/transcriptions")
            self.end_headers()
        elif self.path == "/v1/audio/bad-json":
            body = b'["not-an-object"]'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/v1/audio/oversize":
            body = b'{"text":"' + b"a" * 4096 + b'"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()


@pytest.fixture()
def loopback_server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://example.com/",
        "file:///etc/passwd",
        "https://localhost/v1",
        "https://sub.localhost/v1",
        "https://printer.local/v1",
        "https://169.254.169.254./latest/meta-data/",
        "https://example.com./v1",
        "https://user:pass@example.com/",
        "https://2130706433/",
        "https://0x7f000001/",
        "https://0177.0.0.1/",
        "https://example.com:0/",
        "https://example.com:99999/",
        "https://example.com:abc/",
        "https://[::1/bad",
        "https://example.com/\r\nX-Inject: 1",
    ],
)
def test_resolve_rejects_unsafe_urls(bad_url: str) -> None:
    policy = OutboundHttpPolicy(allow_loopback=False)
    with pytest.raises(OutboundHttpError):
        resolve_and_authorize_connect(policy, bad_url, resolver=lambda h, p: ["93.184.216.34"])


@pytest.mark.parametrize(
    "bad_ip",
    [
        "127.0.0.1",
        "10.0.0.5",
        "172.16.0.9",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "198.18.0.1",
        "::1",
        "fc00::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
    ],
)
def test_resolve_rejects_restricted_dns_answers(bad_ip: str) -> None:
    policy = OutboundHttpPolicy(allow_loopback=False)
    with pytest.raises(OutboundHttpError):
        resolve_and_authorize_connect(
            policy, "https://api.example.com/", resolver=lambda h, p: [bad_ip]
        )


def test_resolve_rejects_mixed_public_and_private_dns_and_non_allowlisted_host() -> None:
    policy = OutboundHttpPolicy(allow_loopback=False)
    with pytest.raises(OutboundHttpError):
        resolve_and_authorize_connect(
            policy,
            "https://api.example.com/",
            resolver=lambda h, p: ["93.184.216.34", "10.0.0.5"],
        )
    allow_policy = OutboundHttpPolicy(allowed_hosts=frozenset({"html.duckduckgo.com"}))
    with pytest.raises(OutboundHttpError):
        resolve_and_authorize_connect(
            allow_policy,
            "https://evil.example.com/",
            resolver=lambda h, p: ["93.184.216.34"],
        )


def test_open_pinned_connection_dials_ip_and_preserves_tls_sni() -> None:
    policy = OutboundHttpPolicy(allowed_hosts=frozenset({"api.example.com"}))
    target = resolve_and_authorize_connect(
        policy,
        "https://api.example.com:8443/v1",
        resolver=lambda h, p: ["93.184.216.34"],
    )
    fake_sock = MagicMock()
    fake_tls_sock = MagicMock()
    fake_ctx = MagicMock()
    fake_ctx.wrap_socket.return_value = fake_tls_sock
    with patch(
        "hbllm.security.outbound_http.socket.create_connection", return_value=fake_sock
    ) as cc:
        conn = _open_pinned_connection(target, 5.0, fake_ctx)
        cc.assert_called_once_with(("93.184.216.34", 8443), timeout=5.0)
        fake_ctx.wrap_socket.assert_called_once_with(fake_sock, server_hostname="api.example.com")
        assert conn.sock is fake_tls_sock


def test_pinned_request_loopback_dns_once_proxy_ignored_redirects_and_size(
    loopback_server: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    port = loopback_server
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    dns_calls = 0

    def resolver(host: str, p: int) -> list[str]:
        nonlocal dns_calls
        dns_calls += 1
        return ["127.0.0.1"]

    policy = OutboundHttpPolicy(allow_loopback=True, max_redirects=2, max_response_bytes=1024)
    resp = pinned_http_request(
        policy, "GET", f"http://pinned.example.test:{port}/final", resolver=resolver
    )
    assert resp.status == 200
    assert resp.content == f"ok host=pinned.example.test:{port}".encode()
    assert dns_calls == 1

    # Cross-origin redirect strips Authorization, Cookie, and custom credential headers.
    dns_calls = 0
    resp_co = pinned_http_request(
        policy,
        "GET",
        f"http://origin.example.test:{port}/cross-origin",
        headers={
            "Authorization": "Bearer secret",
            "Proxy-Authorization": "Basic abc",
            "Cookie": "sid=abc",
            "X-Api-Key": "k-123",
            "X-Hook-Secret": "s-123",
            "X-Auth-Token": "t-123",
            "X-Webhook-Signature": "sig-123",
            "X-Benign": "keep-me",
        },
        resolver=resolver,
    )
    assert resp_co.status == 200
    assert json.loads(resp_co.content.decode("utf-8")) == {"x-benign": "keep-me"}

    # Redirect loop fails closed.
    with pytest.raises(OutboundHttpError, match="loop"):
        pinned_http_request(
            policy, "GET", f"http://loop.example.test:{port}/loop_a", resolver=resolver
        )

    # Hop ceiling fails closed.
    strict_hop = OutboundHttpPolicy(allow_loopback=True, max_redirects=1, max_response_bytes=1024)
    with pytest.raises(OutboundHttpError, match="redirect limit"):
        pinned_http_request(
            strict_hop, "GET", f"http://hop.example.test:{port}/hop1", resolver=resolver
        )

    # Streaming response-size cap aborts oversized body.
    with pytest.raises(OutboundHttpError, match="max_response_bytes"):
        pinned_http_request(policy, "GET", f"http://big.example.test:{port}/big", resolver=resolver)

    # CRLF header injection fails closed.
    with pytest.raises(OutboundHttpError, match="header"):
        pinned_http_request(
            policy,
            "GET",
            f"http://hdr.example.test:{port}/final",
            headers={"X-Bad": "ok\r\nEvil: 1"},
            resolver=resolver,
        )


def test_https_to_http_redirect_downgrade_denied() -> None:
    policy = OutboundHttpPolicy(allow_loopback=False, max_redirects=2)
    fake_resp = MagicMock(spec=http.client.HTTPResponse)
    fake_resp.status = 302
    fake_resp.getheaders.return_value = [("Location", "http://api.example.com/insecure")]
    fake_conn = MagicMock()
    fake_conn.getresponse.return_value = fake_resp
    with patch("hbllm.security.outbound_http._open_pinned_connection", return_value=fake_conn):
        with pytest.raises(OutboundHttpError, match="downgrade"):
            pinned_http_request(
                policy,
                "GET",
                "https://api.example.com/start",
                resolver=lambda h, p: ["93.184.216.34"],
            )


@pytest.mark.asyncio
async def test_webhook_backend_blocks_ssrf_and_redirects_and_succeeds_on_allowed_loopback(
    loopback_server: int,
) -> None:
    port = loopback_server
    for unsafe_url in (
        "http://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/hook",
        "https://[::ffff:10.0.0.1]/hook",
    ):
        n = Notification(tenant_id="t1", title="alert")
        be = WebhookBackend(unsafe_url, allowed_tenants=frozenset({"t1"}))
        assert await be.deliver(n) is False
        assert n.delivered is False

    # Redirect denied by default (max_redirects=0).
    loop_policy = OutboundHttpPolicy(allow_loopback=True, max_redirects=0, max_response_bytes=4096)
    n_redir = Notification(tenant_id="t1", title="alert")
    be_redir = WebhookBackend(
        f"http://127.0.0.1:{port}/hook-redir",
        allowed_tenants=frozenset({"t1"}),
        policy=loop_policy,
    )
    assert await be_redir.deliver(n_redir) is False
    assert n_redir.delivered is False

    # Valid tenant + loopback POST succeeds.
    n_ok = Notification(tenant_id="t1", title="alert")
    be_ok = WebhookBackend(
        f"http://127.0.0.1:{port}/hook-ok",
        headers={"X-Hook-Secret": "s3cr3t"},
        allowed_tenants=frozenset({"t1"}),
        policy=loop_policy,
    )
    assert await be_ok.deliver(n_ok) is True
    assert n_ok.delivered is True


@pytest.mark.asyncio
async def test_webhook_backend_enforces_tenant_authorization_fail_closed(
    loopback_server: int,
) -> None:
    port = loopback_server
    loop_policy = OutboundHttpPolicy(allow_loopback=True, max_redirects=0, max_response_bytes=4096)
    url = f"http://127.0.0.1:{port}/hook-ok"

    # Default WebhookBackend has empty allowed_tenants -> denies even tenant t1.
    with patch("hbllm.security.outbound_http.pinned_http_request") as mock_req:
        n_default = Notification(tenant_id="t1", title="default-deny")
        be_default = WebhookBackend(url, policy=loop_policy)
        assert await be_default.deliver(n_default) is False
        assert n_default.delivered is False

        # Wrong tenant denied.
        be_t1 = WebhookBackend(url, allowed_tenants=frozenset({"t1"}), policy=loop_policy)
        n_wrong = Notification(tenant_id="t2", title="cross-tenant")
        assert await be_t1.deliver(n_wrong) is False
        assert n_wrong.delivered is False

        # Empty tenant_id denied.
        n_empty = Notification(tenant_id="", title="missing-tenant")
        assert await be_t1.deliver(n_empty) is False
        assert n_empty.delivered is False

        mock_req.assert_not_called()


def test_trailing_dot_rejected_even_in_loopback_mode_and_allowlist() -> None:
    loop_policy = OutboundHttpPolicy(allow_loopback=True)
    with pytest.raises(OutboundHttpError, match="trailing dot"):
        resolve_and_authorize_connect(
            loop_policy, "http://127.0.0.1./final", resolver=lambda h, p: ["127.0.0.1"]
        )
    with pytest.raises(OutboundHttpError, match="trailing dot"):
        resolve_and_authorize_connect(
            loop_policy, "https://example.test./final", resolver=lambda h, p: ["127.0.0.1"]
        )
    bad_allow = OutboundHttpPolicy(allow_loopback=True, allowed_hosts=frozenset({"example.test."}))
    with pytest.raises(OutboundHttpError, match="trailing dot"):
        resolve_and_authorize_connect(
            bad_allow, "https://example.test/final", resolver=lambda h, p: ["127.0.0.1"]
        )


@pytest.mark.parametrize(
    "allowed_ip",
    ["127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"],
)
def test_allow_loopback_permits_only_loopback_ips(allowed_ip: str) -> None:
    assert is_loopback_ip(allowed_ip) is True
    loop_policy = OutboundHttpPolicy(allow_loopback=True)
    target = resolve_and_authorize_connect(
        loop_policy, "https://loop.example.test/ok", resolver=lambda h, p: [allowed_ip]
    )
    assert target.pinned_ip == allowed_ip


@pytest.mark.parametrize(
    "denied_ip",
    [
        "169.254.169.254",
        "10.0.0.5",
        "172.16.0.9",
        "192.168.1.1",
        "100.64.0.1",
        "fc00::1",
        "fe80::1",
        "::ffff:10.0.0.5",
        "::ffff:169.254.169.254",
    ],
)
def test_allow_loopback_still_rejects_non_loopback_restricted_ips(denied_ip: str) -> None:
    assert is_loopback_ip(denied_ip) is False
    loop_policy = OutboundHttpPolicy(allow_loopback=True)
    # DNS answer path.
    with pytest.raises(OutboundHttpError, match="SSRF IP denied"):
        resolve_and_authorize_connect(
            loop_policy, "https://bad.example.test/x", resolver=lambda h, p: [denied_ip]
        )
    # Literal IP path.
    host = f"[{denied_ip}]" if ":" in denied_ip else denied_ip
    with pytest.raises(OutboundHttpError, match="SSRF"):
        resolve_and_authorize_connect(
            loop_policy, f"https://{host}/x", resolver=lambda h, p: [denied_ip]
        )


def test_allow_loopback_rejects_local_suffix_and_obfuscated_ipv4() -> None:
    loop_policy = OutboundHttpPolicy(allow_loopback=True)
    for bad_url in ("http://printer.local/x", "http://2130706433/x", "http://0x7f000001/x"):
        with pytest.raises(OutboundHttpError):
            resolve_and_authorize_connect(loop_policy, bad_url, resolver=lambda h, p: ["127.0.0.1"])


def test_real_tls_loopback_pinned_sni_and_cert_verification(tmp_path: Path) -> None:
    """Real OpenSSL TLS handshake: pinned 127.0.0.1 dial, CERT_REQUIRED, check_hostname=True."""
    cert_path = tmp_path / "srv.pem"
    key_path = tmp_path / "srv.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-subj",
            "/CN=tls-pin.example.test",
            "-addext",
            "subjectAltName=DNS:tls-pin.example.test",
        ],
        check=True,
        capture_output=True,
    )

    srv_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    srv_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    srv.socket = srv_ctx.wrap_socket(srv.socket, server_side=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        cli_ctx = ssl.create_default_context(cafile=str(cert_path))
        cli_ctx.check_hostname = True
        cli_ctx.verify_mode = ssl.CERT_REQUIRED
        policy = OutboundHttpPolicy(allow_loopback=True, max_redirects=0, max_response_bytes=4096)

        dns_calls = 0

        def resolver(host: str, p: int) -> list[str]:
            nonlocal dns_calls
            dns_calls += 1
            return ["127.0.0.1"]

        resp = pinned_http_request(
            policy,
            "GET",
            f"https://tls-pin.example.test:{port}/final",
            resolver=resolver,
            ssl_context=cli_ctx,
        )
        assert resp.status == 200
        assert resp.content == f"ok host=tls-pin.example.test:{port}".encode()
        assert resp.target.pinned_ip == "127.0.0.1"
        assert resp.target.tls_server_name == "tls-pin.example.test"
        assert dns_calls == 1

        # Mismatched hostname fails certificate verification closed.
        with pytest.raises(OutboundHttpError):
            pinned_http_request(
                policy,
                "GET",
                f"https://wrong.example.test:{port}/final",
                resolver=resolver,
                ssl_context=cli_ctx,
            )

        # Untrusted default CA store also fails closed against self-signed cert.
        with pytest.raises(OutboundHttpError):
            pinned_http_request(
                policy,
                "GET",
                f"https://tls-pin.example.test:{port}/final",
                resolver=resolver,
                ssl_context=ssl.create_default_context(),
            )
    finally:
        srv.shutdown()
        srv.server_close()


def test_nvidia_asr_shared_helper_loopback_and_fail_closed(loopback_server: int) -> None:
    port = loopback_server
    loop_policy = OutboundHttpPolicy(allow_loopback=True, max_redirects=0, max_response_bytes=1024)
    resolver = lambda h, p: ["127.0.0.1"]  # noqa: E731

    # Unsafe URLs rejected before network dial under default fail-closed policy.
    for bad_url in (
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1/v1/audio/transcriptions",
        "https://integrate.api.nvidia.com./v1/audio/transcriptions",
    ):
        with pytest.raises(OutboundHttpError):
            transcribe_nvidia_audio_bytes(b"RIFFDATA", "nv-test-key", url=bad_url)

    # Oversized audio upload rejected locally.
    with pytest.raises(OutboundHttpError, match="MAX_NVIDIA_AUDIO_BYTES"):
        transcribe_nvidia_audio_bytes(b"x" * (MAX_NVIDIA_AUDIO_BYTES + 1), "nv-test-key")

    # Filename CR/LF/quote/path traversal stripped in multipart encoder.
    ctype, payload = encode_multipart_form_data(
        {"model": "openai/whisper-large-v3"},
        file_field="file",
        filename='../../evil"\r\nX.wav',
        content_type="audio/wav",
        file_bytes=b"RIFFDATA",
    )
    assert ctype.startswith("multipart/form-data; boundary=")
    assert b'filename="evilX.wav"' in payload
    assert b"../../" not in payload
    assert b"\r\nX.wav" not in payload

    # Valid pinned multipart POST succeeds.
    text = transcribe_nvidia_audio_bytes(
        b"RIFFDATA",
        "nv-test-key",
        filename="sample.wav",
        url=f"http://asr.example.test:{port}/v1/audio/transcriptions",
        policy=loop_policy,
        resolver=resolver,
    )
    assert text == "pinned transcript"

    # Redirect rejected (max_redirects=0 prevents Bearer token forwarding).
    with pytest.raises(OutboundHttpError, match="redirect limit"):
        transcribe_nvidia_audio_bytes(
            b"RIFFDATA",
            "nv-test-key",
            url=f"http://asr.example.test:{port}/v1/audio/redir",
            policy=loop_policy,
            resolver=resolver,
        )

    # Non-dict JSON and oversized JSON fail closed.
    with pytest.raises(OutboundHttpError, match="non-object"):
        transcribe_nvidia_audio_bytes(
            b"RIFFDATA",
            "nv-test-key",
            url=f"http://asr.example.test:{port}/v1/audio/bad-json",
            policy=loop_policy,
            resolver=resolver,
        )
    with pytest.raises(OutboundHttpError, match="max_response_bytes"):
        transcribe_nvidia_audio_bytes(
            b"RIFFDATA",
            "nv-test-key",
            url=f"http://asr.example.test:{port}/v1/audio/oversize",
            policy=loop_policy,
            resolver=resolver,
        )


@pytest.mark.asyncio
async def test_audio_in_and_moonshine_gate_unsafe_nvidia_asr_url(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(b"RIFFDATA")
    node = AudioInputNode(node_id="audio-ssrf-test")
    prov = MoonshineSpeechProvider()
    samples = np.zeros(1600, dtype=np.float32)

    with patch.dict(os.environ, {"NVIDIA_ASR_URL": "http://169.254.169.254/latest/meta-data/"}):
        # AudioInputNode fails closed and returns None so local fallback runs.
        assert await node._transcribe_nvidia(str(wav_path), "nv-test-key") is None
        # MoonshineSpeechProvider raises OutboundHttpError (ValueError) before temp WAV creation.
        with pytest.raises(OutboundHttpError):
            await prov._transcribe_nvidia_pcm(samples, "nv-test-key")


@pytest.mark.asyncio
async def test_browser_node_blocks_metadata_href_from_search_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    ddg_html = (
        b"<html><body><div><h2><a href='http://169.254.169.254/latest/meta-data/'>"
        b"Meta</a></h2><a>internal snippet</a></div></body></html>"
    )
    calls: list[tuple[str, str, frozenset[str] | None, bool]] = []

    class _FakeDiv:
        def xpath(self, expr: str) -> list[str]:
            if expr == "./a/@href":
                return ["http://169.254.169.254/latest/meta-data/"]
            if expr == "./h2/a/text()":
                return ["Meta"]
            return ["internal snippet"]

    class _FakeTree:
        def xpath(self, expr: str) -> list[_FakeDiv]:
            return [_FakeDiv()] if expr == "//div[h2]" else []

    fake_bs4 = types.ModuleType("bs4")
    fake_bs4.BeautifulSoup = MagicMock()  # type: ignore[attr-defined]
    fake_lxml = types.ModuleType("lxml")
    fake_lxml_html = types.ModuleType("lxml.html")
    fake_lxml_html.document_fromstring = lambda _content: _FakeTree()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bs4", fake_bs4)
    monkeypatch.setitem(sys.modules, "lxml", fake_lxml)
    monkeypatch.setitem(sys.modules, "lxml.html", fake_lxml_html)

    def fake_pinned(
        policy: OutboundHttpPolicy, method: str, url: str, **kwargs: Any
    ) -> PinnedHttpResponse:
        calls.append((method, url, policy.allowed_hosts, policy.allow_loopback))
        if url == "https://html.duckduckgo.com/html":
            target = resolve_and_authorize_connect(
                policy, url, resolver=lambda h, p: ["93.184.216.34"]
            )
            return PinnedHttpResponse(
                status=200, headers={}, content=ddg_html, final_url=url, target=target
            )
        # Call real authorization gate for the untrusted scraped URL (zero network dial!).
        resolve_and_authorize_connect(policy, url, resolver=lambda h, p: ["169.254.169.254"])
        raise AssertionError("unsafe metadata URL must not pass authorization")

    node = BrowserNode("browser-test")
    msg = Message(
        type=MessageType.TASK,
        source_node_id="caller",
        topic="task.execute.search",
        payload={"query": "test", "max_results": 50},
    )
    with patch("hbllm.security.outbound_http.pinned_http_request", side_effect=fake_pinned):
        resp = await node.handle_search(msg)

    assert resp is not None
    assert calls[0] == (
        "POST",
        "https://html.duckduckgo.com/html",
        frozenset({"html.duckduckgo.com"}),
        False,
    )
    assert calls[1] == ("GET", "http://169.254.169.254/latest/meta-data/", None, False)
    results = resp.payload["results"]
    assert len(results) == 1
    assert "Could not scrape full text" in results[0]["page_content"]
