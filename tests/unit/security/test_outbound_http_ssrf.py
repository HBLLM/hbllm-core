"""Security & real-loopback tests for hbllm.security.outbound_http, BrowserNode, and WebhookBackend."""

from __future__ import annotations

import http.client
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from hbllm.actions.browser_node import BrowserNode
from hbllm.network.messages import Message, MessageType
from hbllm.security.outbound_http import (
    OutboundHttpError,
    OutboundHttpPolicy,
    PinnedHttpResponse,
    _open_pinned_connection,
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
            auth = self.headers.get("Authorization", "")
            cookie = self.headers.get("Cookie", "")
            body = f"auth={auth};cookie={cookie}".encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        _ = self.rfile.read(length)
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

    # Cross-origin redirect strips Authorization and Cookie headers.
    dns_calls = 0
    resp_co = pinned_http_request(
        policy,
        "GET",
        f"http://origin.example.test:{port}/cross-origin",
        headers={"Authorization": "Bearer secret", "Cookie": "sid=abc"},
        resolver=resolver,
    )
    assert resp_co.status == 200
    assert resp_co.content == b"auth=;cookie="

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
        n = Notification(title="alert")
        be = WebhookBackend(unsafe_url)
        assert await be.deliver(n) is False
        assert n.delivered is False

    # Redirect denied by default (max_redirects=0).
    loop_policy = OutboundHttpPolicy(allow_loopback=True, max_redirects=0, max_response_bytes=4096)
    n_redir = Notification(title="alert")
    be_redir = WebhookBackend(f"http://127.0.0.1:{port}/hook-redir", policy=loop_policy)
    assert await be_redir.deliver(n_redir) is False
    assert n_redir.delivered is False

    # Valid loopback POST succeeds.
    n_ok = Notification(title="alert")
    be_ok = WebhookBackend(
        f"http://127.0.0.1:{port}/hook-ok",
        headers={"X-Hook-Secret": "s3cr3t"},
        policy=loop_policy,
    )
    assert await be_ok.deliver(n_ok) is True
    assert n_ok.delivered is True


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
