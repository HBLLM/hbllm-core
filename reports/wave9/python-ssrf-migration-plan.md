# HBLLM — Python Outbound HTTP & SSRF Migration Plan (Wave 9.3 Prep)

- **Date:** 2027-01-01
- **Branch:** `feat/rust-hcir-migration`
- **Baseline HEAD:** `589c47b0bd8a35e3ca2151400d0281459c11eced`
- **Status:** **`PHASES S1 & S2 CLOSED (Python containment & hardening)`** — `hbllm/security/outbound_http.py` gates `browser_node.py`, `notifications.py` (`WebhookBackend`, tenant fail-closed), and the consolidated `hbllm/perception/nvidia_asr.py` helper (`audio_in_node.py` + `moonshine_speech_provider.py`) with stdlib DNS-pinned sockets, real OpenSSL-verified loopback TLS tests, SNI/Host preservation, narrowed loopback-only mode, trailing-dot rejection, expanded cross-origin credential header stripping, redirect re-authorization, and streaming byte caps. Phases S3 (`backup.py`) and S4 (future live Rust client) remain open. Pure-Rust `hbllm_node::network_core::{OutboundHttpPolicy, AuthorizedConnectTarget, PinnedOutboundTransport}` remains ready for future Rust outbound clients.

---

## 1. Inventory of Existing Python Outbound HTTP Paths

No centralized Python SSRF helper currently exists in `hbllm/`. Five legacy/ecosystem paths perform direct outbound HTTP requests:

| # | File & Lines | Client Library | URL Source & Trust | Current Gaps | Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `hbllm/actions/browser_node.py:82,128` | `requests.post` (DDG HTML), `requests.get` (`scrape_url`) | **Untrusted** externally returned search `href` URLs | Zero scheme allowlist (accepts `http://169.254.169.254`, `127.0.0.1`, RFC 1918, IPv6 ULA/mapped), default `allow_redirects=True` (redirect SSRF / downgrade / rebinding), default `trust_env=True` (proxy env inheritance), zero DNS/IP pinning, unbounded `resp.content` buffering | **P0** |
| 2 | `hbllm/serving/notifications.py:111-128` | `httpx.AsyncClient` (`WebhookBackend.deliver`) | Caller-supplied `self.url` + `self.headers` (verify tenant/admin origin at every constructor site) | Zero scheme/allowlist check, zero private/loopback/link-local/IPv6-mapped IP check, zero DNS/IP pinning, default `trust_env=True`, unbounded response buffering; posts full `notification.to_dict()` JSON | **P0/P1** |
| 3 | `hbllm/perception/audio_in_node.py:712-728` | `httpx.AsyncClient` (`_transcribe_nvidia`) | Env `NVIDIA_ASR_URL` (default `integrate.api.nvidia.com`) + Bearer `api_key` | Zero scheme/host validation (unlike `moonshine_speech_provider.py`), zero DNS/IP pinning, unbounded response read; `trust_env=False` and `follow_redirects=False` (httpx default) are present | **P1** |
| 4 | `hbllm/perception/providers/moonshine_speech_provider.py:391-415` | `httpx.AsyncClient` (`_transcribe_nvidia_pcm`) | Env `NVIDIA_ASR_URL` + Bearer `api_key` | Checks `https` or literal `localhost`/`127.0.0.1`/`::1`, but omits `trust_env=False`, lacks trailing-dot/IPv4-mapped/obfuscated IPv4 checks, zero DNS/IP pinning, unbounded response read; duplicates `_transcribe_nvidia` | **P1** |
| 5 | `hbllm/persistence/backup.py:511-555` | `boto3` S3 client + `httpx.Client` fallback (`_push_via_http`) | Operator `_cloud_config["endpoint"]` | Zero scheme/allowlist/IP-pinning check on `endpoint`, default `trust_env=True`, full backup loaded via `f.read()` into RAM before `PUT`, unbounded response read (`pull_from_cloud` has `safe_name` path-traversal guard but no endpoint SSRF check) | **P1** |

*(Note: `hbllm/serving/api.py` and `hbllm/utils/env_sanitize.py` only sanitize proxy env vars for `::1`; `hbllm/benchmarks/final_release_eval.py` installs an offline canary blocking `socket.create_connection`.)*

---

## 2. Target Shared Authorization Contract (Parity With Rust)

Every outbound HTTP path — Python transitional or future Rust — must enforce the exact same invariants as `hbllm_node::network_core::OutboundHttpPolicy` + `PinnedOutboundTransport`:

1. **Scheme & authority validation:** HTTPS only outside explicit loopback test mode; reject control bytes (`\r`, `\n`, `\0`), userinfo spoofing, trailing-dot bypasses, decimal/octal/hex obfuscated IPv4, malformed IPv6, and `:0`/invalid ports.
2. **Explicit host allowlist + tenant binding:** Default-deny unless the destination host is in the configured per-capability/per-tenant allowlist (for `browser_node.py`, deny restricted IPs across public web fetches even when arbitrary public hosts are permitted).
3. **DNS resolution + fail-closed IP pinning:** Resolve once; reject the target if **any** A/AAAA answer is loopback, RFC 1918 private, link-local (`169.254.0.0/16`, `fe80::/10`), ULA (`fc00::/7`), CGNAT (`100.64.0.0/10`), TEST-NET/benchmarking, unspecified, multicast, or IPv4-mapped restricted IPv6; dial the pinned IP directly with zero secondary DNS lookup (including retries).
4. **TLS SNI & `Host` preservation:** Preserve original validated hostname for TLS certificate verification, SNI, and HTTP `Host` header.
5. **Redirect re-authorization:** Disable automatic client redirects (`allow_redirects=False` / `follow_redirects=False`); re-resolve and validate every hop up to `max_redirects`, rejecting `https -> http` downgrade, loops, and DNS rebinding.
6. **Streaming response-size & proxy controls:** Enforce `trust_env=False` (ignore ambient `HTTP_PROXY`/`HTTPS_PROXY` unless explicitly configured), strict connect/read timeouts, and incremental byte-count abort exceeding `max_response_bytes`.

---

## 3. Phased Migration Order (No Premature Live Rust HTTP Client)

| Phase | Scope | Substrate Recommendation | Verification Gate |
| :--- | :--- | :--- | :--- |
| **Phase S1 (Python containment, P0) — CLOSED & HARDENED** | `browser_node.py` (`scrape_url` + DDG POST) & `notifications.py` (`WebhookBackend`) | Wired through stdlib `hbllm/security/outbound_http.py` (`OutboundHttpPolicy` + `pinned_http_request`): direct pinned-IP socket dial (zero proxy env / zero second DNS lookup), `server_hostname` TLS SNI/cert verification, hop-by-hop redirect re-authorization (`max_redirects=0` on webhooks), `WebhookBackend(allowed_tenants=...)` fail-closed tenant authorization, cross-origin credential header stripping (`Authorization`, `Proxy-Authorization`, `Cookie`, `X-Api-Key`, `*token*`/`*secret*`/`*key*`/`*auth*`/`*signature*`), explicit trailing-dot rejection (URL host & allowlist), narrowed `allow_loopback=True` (permits **only** loopback + public IPs, never metadata/private/link-local/ULA/obfuscated), redirect `urlsplit` and `_open_pinned_connection` `OSError`/`SSLError` wrapping into `OutboundHttpError`, and streaming `max_response_bytes` abort. | **PASS** — `tests/unit/security/test_outbound_http_ssrf.py` (`53/53`, separating mocked unit assertions — `_open_pinned_connection` mock, `https->http` downgrade mock, `BrowserNode` metadata mock — from **real loopback HTTP** server tests and **real OpenSSL TLS loopback** handshake tests with `CERT_REQUIRED` + `check_hostname=True` + ephemeral SAN cert verifying valid pinned SNI succeeds and wrong hostname / untrusted CA fail closed as `OutboundHttpError`) + `tests/unit/serving/test_notification_gateway.py` (`17/17`). |
| **Phase S2 (Consolidate ASR providers, P1) — CLOSED** | `audio_in_node.py` + `moonshine_speech_provider.py` → `hbllm/perception/nvidia_asr.py` | Deduplicated duplicate `httpx.AsyncClient` blocks into stdlib-only `hbllm/perception/nvidia_asr.py` (`encode_multipart_form_data` + `transcribe_nvidia_audio_bytes`): `DEFAULT_NVIDIA_ASR_POLICY` enforces HTTPS-only, zero restricted/loopback IPs, `max_redirects=0` (prevents Bearer forwarding), `trust_env=False` (stdlib socket dial), `MAX_NVIDIA_AUDIO_BYTES=25 MiB` (bounded reads in both callers), `max_response_bytes=1 MiB`, `validate_outbound_url` pre-temp-WAV check, filename header sanitization, and strict JSON-object parsing. Optional cloud ASR stays outside Pure-HCIR Rust core (`plugins/` boundary). | **PASS** — `tests/unit/security/test_outbound_http_ssrf.py` (loopback multipart POST, redirect denial, non-object/oversized JSON, oversized audio, filename sanitization, `AudioInputNode` & `MoonshineSpeechProvider` unsafe `NVIDIA_ASR_URL` rejection) + `tests/unit/perception/test_nvidia_speech.py` (`5/5`) + `test_hb120_hb121_hb122_perception_adapters_honest_ranking_provenance_and_egress` (`1/1`). |
| **Phase S3 (Backup endpoint, P1)** | `backup.py` (`push_to_cloud`, `_push_via_http`, `pull_from_cloud`) | Validate `_cloud_config["endpoint"]` via the shared policy before both `boto3` and `httpx` fallback; stream backup file handle instead of `f.read()`, set `trust_env=False`, `follow_redirects=False`. | Unit tests blocking private/metadata S3 endpoints (unless operator explicitly sets loopback test flag) and verifying streaming upload path. |
| **Phase S4 (Rust cutover, M6+)** | Future live Rust outbound HTTP/TLS client (when actually required by standalone `hbllm-node`) | Implement `PinnedOutboundTransport` using an ADR-approved TLS/HTTP stack dialing `target.socket_addr()` directly with `target.tls_server_name()` SNI and streaming byte cap. | Live loopback HTTP/TLS integration test proving pinned IP socket dial, valid SNI/cert verification, redirect revalidation, and DNS-rebinding rejection at the wire boundary. |

---

## 4. Non-Goals (Scope Discipline)
- No new Cargo HTTP/TLS dependency or live Rust client added in Wave 9.x solely to simulate end-to-end SSRF completion.
- Python compatibility wrappers remain outside Pure-HCIR core (`hbllm/hcir/**`).
- Live WAN connectivity / external cloud provider tests remain `BLOCKED_EXTERNAL` until credentials and approved endpoints exist.
