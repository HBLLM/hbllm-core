"""
Fail-closed outbound HTTP/HTTPS authorization and DNS-pinned transport gate.

Mirrors the invariants of ``hbllm_node::network_core::{OutboundHttpPolicy,
AuthorizedConnectTarget, PinnedOutboundTransport}`` using Python stdlib only
(zero external HTTP dependencies):

1. Scheme & authority validation: HTTPS only outside explicit ``allow_loopback``
   mode (which permits **only** loopback IPs in addition to public IPs — never
   metadata/private/link-local/ULA); rejects control bytes, userinfo spoofing (``@``),
   trailing-dot hosts, decimal/octal/hex obfuscated IPv4 literals, malformed IPv6,
   and ``:0`` / invalid ports.
2. Optional host allowlist enforcement (default-deny when ``allowed_hosts`` is set).
3. Single-shot DNS resolution with fail-closed IP checks: rejects the target if
   **any** returned A/AAAA record is loopback, private (RFC 1918), link-local
   (``169.254.0.0/16``, ``fe80::/10``), ULA (``fc00::/7``), CGNAT (``100.64.0.0/10``),
   TEST-NET/benchmarking (``198.18.0.0/15``), unspecified, multicast, reserved, or
   an IPv4-mapped IPv6 address wrapping any restricted IPv4 address.
4. Wire-level IP pinning: dials ``(str(pinned_ip), port)`` directly via
   ``socket.create_connection`` with zero secondary DNS resolution and ignores
   ambient ``HTTP_PROXY`` / ``HTTPS_PROXY`` / ``ALL_PROXY`` environment variables.
5. TLS SNI & certificate verification: wraps TLS sockets with
   ``server_hostname=target.tls_server_name`` while ``check_hostname=True`` and
   ``verify_mode=ssl.CERT_REQUIRED``.
6. Hop-by-hop redirect re-authorization: rejects ``https -> http`` downgrades,
   redirect loops, hop overflows, and DNS rebinding before opening the next socket;
   strips sensitive credential headers (``Authorization``, ``Proxy-Authorization``,
   ``Cookie``, ``X-Api-Key``, and ``*token*``/``*secret*``/``*key*``/``*auth*``/
   ``*signature*``) on cross-origin redirects.
7. Streaming response-size cap: aborts incrementally as soon as cumulative body
   bytes exceed ``max_response_bytes``.
"""

from __future__ import annotations

import http.client
import ipaddress
import socket
import ssl
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

DnsResolver = Callable[[str, int], list[str]]

_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
_BENCHMARK_NET = ipaddress.IPv4Network("198.18.0.0/15")
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_CHUNK_BYTES = 16_384


class OutboundHttpError(ValueError):
    """Raised whenever outbound HTTP authorization, pinning, or limits fail closed."""


@dataclass(frozen=True)
class OutboundHttpPolicy:
    """Fail-closed policy shared by transitional Python outbound HTTP callers."""

    allowed_hosts: frozenset[str] | None = None
    allow_loopback: bool = False
    max_redirects: int = 3
    max_response_bytes: int = 1_048_576
    timeout_seconds: float = 10.0


@dataclass(frozen=True)
class AuthorizedConnectTarget:
    """IP-pinned outbound target emitted by :func:`resolve_and_authorize_connect`."""

    scheme: str
    host: str
    port: int
    pinned_ip: str
    path_and_query: str

    @property
    def tls_server_name(self) -> str:
        """Original validated hostname preserved for TLS SNI and cert verification."""
        return self.host

    @property
    def host_header(self) -> str:
        """HTTP ``Host`` header preserving non-default ports and IPv6 brackets."""
        default_port = 443 if self.scheme == "https" else 80
        rendered_host = f"[{self.host}]" if ":" in self.host else self.host
        return rendered_host if self.port == default_port else f"{rendered_host}:{self.port}"


@dataclass(frozen=True)
class PinnedHttpResponse:
    """Bounded response returned by :func:`pinned_http_request`."""

    status: int
    headers: dict[str, str]
    content: bytes
    final_url: str
    target: AuthorizedConnectTarget

    def raise_for_status(self) -> None:
        """Raise :class:`OutboundHttpError` for HTTP 4xx/5xx responses."""
        if self.status >= 400:
            raise OutboundHttpError(f"HTTP {self.status} from {self.final_url}")


def _is_restricted_ipv4(ip: ipaddress.IPv4Address) -> bool:
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
        or ip in _CGNAT_NET
        or ip in _BENCHMARK_NET
        or str(ip) == "255.255.255.255"
    )


def is_loopback_ip(raw_ip: str) -> bool:
    """Return True if ``raw_ip`` is loopback (including IPv4-mapped loopback)."""
    ip = ipaddress.ip_address(raw_ip)
    if isinstance(ip, ipaddress.IPv4Address):
        return bool(ip.is_loopback)
    if ip.ipv4_mapped is not None:
        return bool(ip.ipv4_mapped.is_loopback)
    return bool(ip.is_loopback)


def is_restricted_ip(raw_ip: str) -> bool:
    """Return True if ``raw_ip`` is non-public, special-use, or IPv4-mapped restricted."""
    ip = ipaddress.ip_address(raw_ip)
    if isinstance(ip, ipaddress.IPv4Address):
        return _is_restricted_ipv4(ip)
    if ip.ipv4_mapped is not None:
        return _is_restricted_ipv4(ip.ipv4_mapped)
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
    )


def _looks_like_obfuscated_ipv4(host: str) -> bool:
    if host.startswith("0x"):
        return True
    if host.isdigit():
        return True
    parts = host.split(".")
    if 2 <= len(parts) <= 4 and all(p and all(c.isdigit() or c == "x" for c in p) for p in parts):
        return any(p.startswith("0x") or (len(p) > 1 and p.startswith("0")) for p in parts)
    return False


def default_dns_resolver(host: str, port: int) -> list[str]:
    """Resolve ``(host, port)`` once via system DNS, returning deduplicated IP strings."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    seen: dict[str, None] = {}
    for info in infos:
        sockaddr = info[4]
        if sockaddr and isinstance(sockaddr[0], str):
            seen[sockaddr[0]] = None
    return list(seen.keys())


def _authorize_header_map(headers: Mapping[str, str] | None) -> dict[str, str]:
    clean: dict[str, str] = {}
    if not headers:
        return clean
    for k, v in headers.items():
        ks = str(k)
        vs = str(v)
        if any(ch in ks or ch in vs for ch in ("\r", "\n", "\0")):
            raise OutboundHttpError("control byte in HTTP header denied")
        clean[ks] = vs
    return clean


def _parse_url_parts(policy: OutboundHttpPolicy, raw_url: str) -> tuple[str, str, int, str]:
    trimmed = raw_url.strip()
    if not trimmed:
        raise OutboundHttpError("empty outbound URL denied")
    if any(ch in trimmed for ch in ("\r", "\n", "\0")):
        raise OutboundHttpError("control byte in URL denied")

    try:
        parts = urlsplit(trimmed)
    except ValueError as exc:
        raise OutboundHttpError(f"malformed outbound URL: {exc}") from exc
    scheme = parts.scheme.lower()
    if scheme == "https":
        default_port = 443
    elif scheme == "http" and policy.allow_loopback:
        default_port = 80
    else:
        raise OutboundHttpError(f"scheme denied: {scheme!r}")

    netloc = parts.netloc
    if not netloc:
        raise OutboundHttpError("missing host")
    if "@" in netloc:
        raise OutboundHttpError("userinfo in outbound URL denied")

    # Validate raw authority port explicitly so :0 / :abc / :99999 never silently default.
    if netloc.startswith("["):
        if "]" not in netloc:
            raise OutboundHttpError("malformed IPv6 authority")
        raw_host, after = netloc[1:].split("]", 1)
        if not after:
            port = default_port
        elif after.startswith(":"):
            port_str = after[1:]
            if not port_str.isdigit():
                raise OutboundHttpError("invalid port")
            port = int(port_str)
        else:
            raise OutboundHttpError("malformed IPv6 authority")
    elif ":" in netloc:
        raw_host, port_str = netloc.split(":", 1)
        if ":" in port_str or not port_str.isdigit():
            raise OutboundHttpError("invalid port")
        port = int(port_str)
    else:
        raw_host = netloc
        port = default_port

    if port < 1 or port > 65535:
        raise OutboundHttpError("port out of range")

    if raw_host.endswith("."):
        raise OutboundHttpError("trailing dot host denied")
    host = raw_host.lower()
    if not host:
        raise OutboundHttpError("missing host")

    if not policy.allow_loopback:
        if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
            raise OutboundHttpError("private/loopback SSRF target denied")
        if _looks_like_obfuscated_ipv4(host):
            raise OutboundHttpError("obfuscated numeric IP host denied")
        try:
            if is_restricted_ip(host):
                raise OutboundHttpError("private/loopback SSRF IP denied")
        except ValueError:
            pass
    else:
        if host.endswith(".local"):
            raise OutboundHttpError("private/link-local SSRF target denied")
        if _looks_like_obfuscated_ipv4(host):
            raise OutboundHttpError("obfuscated numeric IP host denied")
        try:
            if is_restricted_ip(host) and not is_loopback_ip(host):
                raise OutboundHttpError("non-loopback restricted SSRF IP denied")
        except ValueError:
            pass

    if policy.allowed_hosts is not None:
        allowed_raw = [h.lower() for h in policy.allowed_hosts]
        if any(h.endswith(".") for h in allowed_raw):
            raise OutboundHttpError("trailing dot in allowlist denied")
        if host not in set(allowed_raw):
            raise OutboundHttpError(f"host not in outbound allowlist: {host}")

    path = parts.path or "/"
    path_and_query = f"{path}?{parts.query}" if parts.query else path
    return scheme, host, port, path_and_query


def validate_outbound_url(policy: OutboundHttpPolicy, raw_url: str) -> None:
    """Validate URL scheme, authority, port, trailing dots, literals, and allowlist without DNS."""
    _parse_url_parts(policy, raw_url)


def resolve_and_authorize_connect(
    policy: OutboundHttpPolicy,
    raw_url: str,
    resolver: DnsResolver = default_dns_resolver,
) -> AuthorizedConnectTarget:
    """Validate URL, resolve DNS once, fail closed on any restricted IP, return pinned target."""
    scheme, host, port, path_and_query = _parse_url_parts(policy, raw_url)

    # Literal IP avoids unnecessary DNS lookup while still enforcing policy.
    try:
        ip_obj = ipaddress.ip_address(host)
        addrs = [str(ip_obj)]
    except ValueError:
        try:
            addrs = resolver(host, port)
        except OSError as exc:
            raise OutboundHttpError(f"DNS resolution failed for {host}: {exc}") from exc

    if not addrs:
        raise OutboundHttpError(f"DNS returned no addresses for {host}")

    for raw_ip in addrs:
        try:
            restricted = is_restricted_ip(raw_ip)
            loopback = is_loopback_ip(raw_ip)
        except ValueError as exc:
            raise OutboundHttpError(f"invalid resolved IP {raw_ip!r}") from exc
        if restricted and not (policy.allow_loopback and loopback):
            raise OutboundHttpError(f"private/loopback SSRF IP denied: {raw_ip}")

    return AuthorizedConnectTarget(
        scheme=scheme,
        host=host,
        port=port,
        pinned_ip=addrs[0],
        path_and_query=path_and_query,
    )


def _open_pinned_connection(
    target: AuthorizedConnectTarget,
    timeout_seconds: float,
    ssl_context: ssl.SSLContext | None,
) -> http.client.HTTPConnection:
    # Dial the authorized numeric IP directly — zero secondary DNS lookup and no proxy env use.
    raw_sock = socket.create_connection((target.pinned_ip, target.port), timeout=timeout_seconds)
    try:
        if target.scheme == "https":
            ctx = ssl_context or ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=target.tls_server_name)
        else:
            sock = raw_sock
        conn = http.client.HTTPConnection(target.host, target.port, timeout=timeout_seconds)
        conn.sock = sock
        return conn
    except Exception:
        raw_sock.close()
        raise


def _read_bounded_body(resp: http.client.HTTPResponse, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise OutboundHttpError(f"response body exceeds max_response_bytes ({max_bytes})")
        chunks.append(chunk)
    return b"".join(chunks)


_SENSITIVE_HEADER_SUBSTRINGS = ("token", "secret", "key", "auth", "signature")
_SENSITIVE_HEADERS_EXACT = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "cookie",
        "x-api-key",
        "x-auth-token",
        "x-hook-secret",
        "x-webhook-secret",
        "x-access-token",
        "x-csrf-token",
        "x-session-id",
    }
)


def _strip_sensitive_headers_cross_origin(headers: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl in _SENSITIVE_HEADERS_EXACT or any(s in kl for s in _SENSITIVE_HEADER_SUBSTRINGS):
            continue
        out[k] = v
    return out


def pinned_http_request(
    policy: OutboundHttpPolicy,
    method: str,
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    body: bytes | None = None,
    resolver: DnsResolver = default_dns_resolver,
    ssl_context: ssl.SSLContext | None = None,
) -> PinnedHttpResponse:
    """
    Execute an HTTP/HTTPS request strictly pinned to the authorized resolved IP.

    Enforces zero secondary DNS lookups, original-hostname TLS SNI/certificate
    verification, proxy-env bypass, hop-by-hop redirect re-authorization, loop
    and downgrade blocking, and incremental response-size limits.
    """
    req_method = method.upper()
    if req_method not in ("GET", "POST", "HEAD"):
        raise OutboundHttpError(f"unsupported HTTP method: {req_method!r}")

    req_headers = _authorize_header_map(headers)
    req_body: bytes | None = body
    cur_url = url.strip()
    seen: set[tuple[str, str, int, str]] = set()
    hops = 0

    while True:
        target = resolve_and_authorize_connect(policy, cur_url, resolver=resolver)
        norm_key = (target.scheme, target.host, target.port, target.path_and_query)
        if norm_key in seen:
            raise OutboundHttpError("redirect loop detected")
        seen.add(norm_key)

        send_headers = {
            k: v for k, v in req_headers.items() if k.lower() not in ("host", "connection")
        }
        send_headers["Host"] = target.host_header
        send_headers["Connection"] = "close"

        try:
            conn = _open_pinned_connection(target, policy.timeout_seconds, ssl_context)
        except OSError as exc:
            raise OutboundHttpError(
                f"outbound connect/TLS failed for {target.host}: {exc}"
            ) from exc
        try:
            conn.request(req_method, target.path_and_query, body=req_body, headers=send_headers)
            resp = conn.getresponse()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            status = resp.status
            if status in _REDIRECT_STATUSES and "location" in resp_headers:
                hops += 1
                if hops > policy.max_redirects:
                    raise OutboundHttpError("redirect limit exceeded")
                location = resp_headers["location"].strip()
                if any(ch in location for ch in ("\r", "\n", "\0")):
                    raise OutboundHttpError("control byte in redirect Location denied")
                next_url = urljoin(cur_url, location)
                try:
                    next_parts = urlsplit(next_url)
                    next_port = next_parts.port or (
                        443 if next_parts.scheme.lower() == "https" else 80
                    )
                except ValueError as exc:
                    raise OutboundHttpError(f"malformed redirect URL: {exc}") from exc
                if target.scheme == "https" and next_parts.scheme.lower() == "http":
                    raise OutboundHttpError("https to http redirect downgrade denied")
                next_origin = (
                    next_parts.scheme.lower(),
                    (next_parts.hostname or "").lower(),
                    next_port,
                )
                cur_origin = (target.scheme, target.host, target.port)
                if next_origin != cur_origin:
                    req_headers = _strip_sensitive_headers_cross_origin(req_headers)
                if status == 303 or (status in (301, 302) and req_method == "POST"):
                    req_method = "GET"
                    req_body = None
                    req_headers = {
                        k: v for k, v in req_headers.items() if k.lower() != "content-length"
                    }
                cur_url = next_url
                continue

            data = _read_bounded_body(resp, policy.max_response_bytes)
            return PinnedHttpResponse(
                status=status,
                headers=resp_headers,
                content=data,
                final_url=cur_url,
                target=target,
            )
        except OSError as exc:
            raise OutboundHttpError(f"outbound HTTP failed for {target.host}: {exc}") from exc
        finally:
            conn.close()


def extract_http_header_value(headers: Mapping[str, str], name: str, default: str = "") -> str:
    """Case-insensitive lookup helper for response headers."""
    return headers.get(name.lower(), default)


def encode_form_urlencoded(fields: Mapping[str, str]) -> bytes:
    """Encode POST form body cleanly using stdlib ``urllib.parse.urlencode``."""
    from urllib.parse import urlencode

    return urlencode(fields).encode("utf-8")


__all__: list[str] = [
    "AuthorizedConnectTarget",
    "DnsResolver",
    "OutboundHttpError",
    "OutboundHttpPolicy",
    "PinnedHttpResponse",
    "default_dns_resolver",
    "encode_form_urlencoded",
    "extract_http_header_value",
    "is_loopback_ip",
    "is_restricted_ip",
    "pinned_http_request",
    "resolve_and_authorize_connect",
    "validate_outbound_url",
]
