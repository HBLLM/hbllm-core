---
title: "API Reference — REST & MCP Server"
description: "API documentation for the HBLLM FastAPI serving layer, MCP Server, and chat completions."
---

# REST API & MCP Server

> [!WARNING]
> **Pure-Rust Standalone Route Governance (Pending Owner Sign-off):** Route dispositions between the Python FastAPI server and the standalone pure-Rust `hbllm-node` server are tracked in [`reports/m1-m5-closure/route-dispositions.tsv`](../../reports/m1-m5-closure/route-dispositions.tsv) (`80` core active, `28` aliases, `103` `RETIRED_NON_CORE_410` awaiting owner sign-off `0/103`). New clients should target canonical `/v1/*`, `/mcp`, `/collections/*`, and `/health`/`/ready` endpoints until owner sign-off completes.

HBLLM exposes a **FastAPI-based REST API** with OpenAI-compatible chat completions, plus a **Model Context Protocol (MCP) Server** for tool integration.

> **Building a Flutter / Mobile App?** See the complete [Flutter Mobile App Guide & API Reference](../guides/flutter-app.md) for authentication, WebSocket/SSE protocols, audio/camera streaming, and Dart client patterns.

## Starting the Server

```bash
# Default: http://localhost:8000
hbllm serve --port 8000 --host 0.0.0.0

# Or directly:
python -m hbllm.serving.api
```

## Endpoints

### Pure-HCIR Per-Tenant Routing (`CognitiveSystemRegistry`)

`CognitiveSystemRegistry` (`hbllm.serving.cognitive_registry`) maintains isolated per-tenant `CognitiveSystem` instances built via `build_cognitive_system()`, recording bounded per-session conversation turns (`record_session_turn`, `get_session_turns`) and exposing learned tenant rules (`list_tenant_rules`). All primary chat and memory endpoints (`/v1/chat`, `/v1/chat/stream`, `/v1/chat/completions` with `stream=False` or `stream=True`, `/v1/chat/ws`, `GET /v1/memory/{session_id}`, and `GET /v1/rules`) execute Pure-HCIR first (`X-HBLLM-Engine: pure-hcir`) before falling back to an optional legacy brain/provider pipeline.

### `POST /v1/chat/completions`

OpenAI-compatible chat completions endpoint:

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $HBLLM_API_KEY" \
  -d '{
    "model": "hbllm-500m",
    "messages": [
      {"role": "system", "content": "You are a helpful assistant."},
      {"role": "user", "content": "What is quantum computing?"}
    ],
    "temperature": 0.7,
    "max_tokens": 512
  }'
```

### `GET /v1/cognitive/telemetry`

Live cognitive subsystem telemetry:

```bash
curl http://localhost:8000/v1/cognitive/telemetry
```

### `GET /health`

Health check endpoint for load balancers.

---

## Large-Scale Out-of-Core I/O API (`LargeIOService`)

**Module:** `hbllm.serving.large_io_service` (`LargeIOService.from_cognitive_system(system)` / `LargeIOService.from_env(data_dir=...)`)

Bound per-tenant onto each `CognitiveSystem`'s `KernelServices` (`span_store`, `hybrid_span_index`, `hierarchical_corpus_index`) via `CognitiveSystemRegistry.get_large_io_service(tenant_id)` (or `HBLLM_LARGE_IO_DB` when overridden), `LargeIOService` rehydrates persisted `SQLiteSpanStore` documents across restarts, automatically routes oversized `/v1/chat` and `/v1/chat/completions` payloads (`>= auto_threshold_chars`), and exposes four tenant-authenticated endpoints:

| Endpoint                          | Purpose                                                                            | Modes / Features                                                                                           |
| --------------------------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `POST /v1/large-io/ingest`        | Stream text/code into P0 `SQLiteSpanStore` (`HBZ1`) + P1 `HierarchicalCorpusIndex` | Configurable `target_span_bytes`, `overlap_bytes`, deterministic zero-LLM default                          |
| `POST /v1/large-io/query`         | Navigate millions of tokens via `ContextNavigatorOperator` + `EvidenceBundle`      | Supports all 6 `NavigatorTaskMode`s + optional `<= 16k` `BoundedLLMTransducerProvider`                     |
| `POST /v1/large-io/compile`       | Compile multi-unit verified artifact DAGs (`OutputCompiler`)                       | ContractRegistry + `ContradictionOperator` + `CompilerUnitVerifier`, local repair, streaming serialization |
| `POST /v1/large-io/discover-math` | Run `MathematicalCorpusEngine` over ingested spans                                 | Zero-hardcoded Peano rule synthesis, inductive proving, falsification, provenance graph commits & report   |

### Kernel Math & Multi-Agent Orchestration Endpoints (Pure-HCIR)

When external `hbllm_cloud` plugins are absent, core still exposes tenant-scoped Pure-HCIR capability endpoints alongside natural-language command dispatch via `/v1/chat` and `/v1/chat/completions` (`calculate`, `compute`, `prove`, `discover`, `plan`, `register agent`, `list agents`, `delegate ... to ...`):

| Endpoint                              | Purpose                                               | Kernel Capability |
| ------------------------------------- | ----------------------------------------------------- | ----------------- |
| `POST /v1/math/eval`                  | AST-safe arithmetic / `SymTerm` equational evaluation | `math.eval`       |
| `GET /v1/kernel/agents`               | List tenant-scoped peers in `MultiAgentCoordinator`   | `agents.list`     |
| `POST /v1/kernel/agents/register`     | Register a peer agent with declared capabilities      | `agents.register` |
| `POST /v1/kernel/agents/delegate`     | Delegate a task to a peer agent or capability class   | `agents.delegate` |
| `DELETE /v1/kernel/agents/{agent_id}` | Remove a registered peer agent                        | `agents.remove`   |

---

## MCP Server

The MCP Server (`hbllm.serving.mcp_server`) exposes HBLLM as a tool provider for AI agents:

```bash
# Start MCP server (stdio mode for IDE integration)
python -m hbllm.serving.mcp_server
```

---

## Security & Middleware Stack

The serving layer includes a comprehensive, layered security middleware stack.

### Middleware Order (outermost → innermost)

```
Request → APIVersionMiddleware → PrometheusMiddleware → HTTPRateLimitMiddleware
       → BodySizeLimitMiddleware → JWTAuthMiddleware → [Cloud: ApiSecurityMiddleware]
       → Route Handler
```

| Layer          | Module                      | Purpose                                                    |
| -------------- | --------------------------- | ---------------------------------------------------------- |
| API Versioning | `middleware/api_version.py` | Validates `Accept-Version` header, injects `X-API-Version` |
| Prometheus     | `middleware/prometheus.py`  | Request count, latency histogram, in-flight gauge          |
| Rate Limiting  | `middleware/rate_limit.py`  | Per-tenant token bucket (configurable RPM)                 |
| Body Size      | `serving/security.py`       | Rejects oversized payloads (1–50 MB)                       |
| JWT Auth       | `serving/auth.py`           | Token validation, identity injection                       |

### JWT Authentication (`serving/auth.py`)

`JWTAuthMiddleware` validates Bearer tokens and injects the identity triplet into `request.state`:

```python
request.state.tenant_id  # Organization
request.state.user_id  # User within tenant
request.state.device_id  # Device (edge/IoT)
```

- **Production mode (`HBLLM_ENV=production`)**: Requires `HBLLM_JWT_SECRET` (refuses to boot without it); requires `exp` claim on tokens.
- **Fail-closed by default**: Missing/invalid `Authorization: Bearer <token>` returns `401` unless `HBLLM_UNSAFE_DEV_AUTH=1` is explicitly enabled outside production.
- **Skip paths**: `/health`, `/health/live`, `/health/ready`, `/metrics`, `/v1/federation/mailbox` (plus `/docs`, `/openapi.json` outside production).

### Input Sanitization (`serving/security.py`)

| Function                           | Protection                                              |
| ---------------------------------- | ------------------------------------------------------- |
| `sanitize_input(text, max_length)` | Strip control chars (keeps `\n`, `\t`), truncate        |
| `detect_injection(text)`           | Regex-based prompt injection detection with risk levels |

### Body Size Limits

`BodySizeLimitMiddleware` prevents memory exhaustion from oversized payloads:

| Route                         | Max Size |
| ----------------------------- | -------- |
| `/v1/chat`                    | 1 MB     |
| `/v1/upload`, `/v1/knowledge` | 50 MB    |
| Default                       | 5 MB     |

### API Key Manager

`ApiKeyManager` provides SHA-256 hashed key validation with per-key scoping:

```python
from hbllm.serving.security import ApiKeyManager

akm = ApiKeyManager()
key = akm.add_key("sk-prod-key", tenant_id="acme", scopes=["chat", "knowledge"])
validated = akm.validate("sk-prod-key")  # Returns ApiKey or None
```

### Rate Limiting

Three rate limiters are available:

| Module                                                 | Use Case                                                                           |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| `middleware/rate_limit.py` → `HTTPRateLimitMiddleware` | **Primary** — Per-tenant HTTP rate limiting (token bucket, `HBLLM_RATE_LIMIT_RPM`) |
| `serving/security.py` → `AuthRateLimiter`              | Brute-force protection for auth endpoints (per-IP)                                 |
| `serving/rate_limiter.py` → `RateLimiter`              | Per-tenant/user request throttling (application-level)                             |

When the rate limit is exceeded, the middleware returns:

```json
{"detail": "Rate limit exceeded. Try again in 42s"}
```

With `429 Too Many Requests` status and `Retry-After` header.

### CORS Hardening

`validate_cors_config()` blocks wildcard CORS (`*`) in production, preventing cross-origin credential theft.

### Password Security

`hash_password()` / `verify_password()` — PBKDF2-SHA256, 100k iterations, 16-byte random salts.

### CSRF Protection

`generate_csrf_token()` / `validate_csrf_token()` — HMAC-based form protection for admin endpoints.

> 📖 **[Full Security Architecture →](../security.md)** — Identity triplet, tenant guard, audit log, encryption at rest

---

## Serving Architecture

### Route Modules

Endpoints are organized into modular routers:

| Router                 | Module                    | Endpoints                                                                                                 |
| ---------------------- | ------------------------- | --------------------------------------------------------------------------------------------------------- |
| `health_router`        | `routes/health.py`        | `/health`, `/health/live`, `/health/ready`, `/routing/stats`                                              |
| `memory_router`        | `routes/memory.py`        | `/v1/memory/*`, `/v1/sync/*`, `/v1/feedback/*`, `/v1/knowledge/*`, `/v1/rules`                            |
| `notifications_router` | `routes/notifications.py` | `/v1/notifications/*`, `/v1/notifications/stream` (SSE channel)                                           |
| `studio_router`        | `studio/`                 | `/studio/cognitive/*`, `/studio/emotion/*`, `/studio/hcir/*`, `/studio/perception/*`, `/studio/persona/*` |
| Core API               | `api.py`                  | `/v1/chat/completions`, `/v1/chat`, `/v1/cognitive/telemetry`, `/v1/audio/*`, `/v1/benchmarks/*`          |

### Dependency Injection

`serving/deps.py` provides `Depends()`-based state injection:

```python
from fastapi import Depends
from hbllm.serving.deps import get_brain, get_bus


@router.get("/my-endpoint")
async def my_endpoint(brain=Depends(get_brain)):
    return brain.stats()
```

### Module Map

| Module                  | File                                     | Purpose                                                                        |
| ----------------------- | ---------------------------------------- | ------------------------------------------------------------------------------ |
| REST API                | `serving/api.py`                         | FastAPI app, core endpoints, middleware registration                           |
| Cognitive Registry      | `serving/cognitive_registry.py`          | Per-tenant `CognitiveSystem` cache, session turn tracking, tenant rule listing |
| Route: Health           | `serving/routes/health.py`               | Health probes, routing stats                                                   |
| Route: Memory           | `serving/routes/memory.py`               | Memory, sync, feedback, knowledge                                              |
| Route: Notifications    | `serving/routes/notifications.py`        | REST + SSE notification streaming                                              |
| Studio: Cognitive       | `serving/studio/cognitive.py`            | Live cognitive graph and node inspection                                       |
| Studio: Epistemics      | `serving/studio/hcir_epistemics.py`      | Epistemic hypothesis and calibration visualizer                                |
| Studio: Persona         | `serving/studio/persona.py`              | Persona traits and profile override endpoints                                  |
| Dependencies            | `serving/deps.py`                        | `Depends()` injection for routes                                               |
| Chat                    | `serving/chat.py`                        | Chat completion logic and streaming                                            |
| MCP Server              | `serving/mcp_server.py`                  | MCP tool provider                                                              |
| Pipeline                | `serving/pipeline.py`                    | Cognitive pipeline orchestration                                               |
| Auth                    | `serving/auth.py`                        | JWT authentication middleware                                                  |
| Security                | `serving/security.py`                    | Input sanitization, body limits, CORS, API keys                                |
| Middleware: Rate Limit  | `serving/middleware/rate_limit.py`       | Per-tenant HTTP rate limiting                                                  |
| Middleware: RBAC        | `serving/middleware/rbac.py`             | Role-based endpoint authorization                                              |
| Middleware: Headers     | `serving/middleware/security_headers.py` | OWASP security headers injection                                               |
| Middleware: Prometheus  | `serving/middleware/prometheus.py`       | Prometheus metrics collection                                                  |
| Middleware: Versioning  | `serving/middleware/api_version.py`      | API version headers                                                            |
| Workspace Manager       | `serving/workspace_manager.py`           | Isolated per-tenant session workspaces                                         |
| Cognitive Scheduler     | `serving/cognitive_scheduler.py`         | Background autonomous task queue                                               |
| Token Optimizer         | `serving/token_optimizer.py`             | Context budget management                                                      |
| Launcher                | `serving/launcher.py`                    | Server startup and configuration                                               |
| **Cognitive Daemon**    | `serving/daemon.py`                      | Always-on cognitive process with autonomy heartbeat                            |
| **Proactive Processor** | `serving/proactive.py`                   | Routes autonomy actions to user-facing output via SSE                          |
| **Device Bridge**       | `serving/device_bridge.py`               | Cross-device session continuity and presence tracking                          |

---

## Cognitive Daemon

**Module:** `hbllm.serving.daemon.CognitiveDaemon`

Long-running daemon process that boots the canonical `CognitiveSystem` via `build_cognitive_system()`, starts `ExecutiveRuntime` and `ProactiveProcessor`, and optionally serves HTTP. Manages the complete lifecycle:

1. Boot `CognitiveSystem` via `build_cognitive_system()`
2. Start `ExecutiveRuntime` (cognitive heartbeat & idle consolidation)
3. Start `ProactiveProcessor` (output bridge)
4. Optionally start HTTP server (FastAPI)
5. Run until shutdown signal (SIGTERM/SIGINT)
6. Graceful drain and persist state

### CLI Usage

```bash
# Foreground (Pure-HCIR default)
python -m hbllm.serving.daemon

# Custom host/port
python -m hbllm.serving.daemon --host 0.0.0.0 --port 8000

# As a systemd service (journal-compatible logging)
python -m hbllm.serving.daemon --mode systemd
```

### Programmatic Usage

```python
from hbllm.serving.daemon import CognitiveDaemon

daemon = CognitiveDaemon(
    provider="pure-hcir",
    host="0.0.0.0",
    port=8000,
    data_dir="data",
)
await daemon.start()

# Get telemetry
snap = daemon.snapshot()
# {"uptime_s": 3600, "brain_nodes": 28, "autonomy": {...}, "proactive": {...}}

await daemon.stop()
```

---

## Proactive Processor & SSE Channel

**Module:** `hbllm.serving.proactive.ProactiveProcessor`

Routes AutonomyCore cognitive actions to user-facing output. When the AutonomyCore
generates a cognitive action (proactive reminder, anomaly detection, background
insight), this processor enriches it via the CognitivePipeline and delivers the
result through multiple channels.

### Delivery Channels

| Channel             | Class      | Description                   |
| ------------------- | ---------- | ----------------------------- |
| NotificationGateway | Persistent | Pollable notification store   |
| SSE Channel         | Real-time  | Per-tenant Server-Sent Events |
| Bus broadcast       | Internal   | `proactive.output` topic      |

### SSEChannel

```python
from hbllm.serving.proactive import SSEChannel, ProactiveEvent

channel = SSEChannel(max_queue_size=100)

# Push an event
await channel.push(
    ProactiveEvent(
        tenant_id="user1",
        title="Goal Complete",
        body="Your research task finished",
    )
)

# Stream events (used by API endpoint)
async for event in channel.stream("user1"):
    yield f"data: {event.to_dict()}\n\n"
```

---

## Device Bridge

**Module:** `hbllm.serving.device_bridge.DeviceBridge`

Enables seamless conversation handoff between devices — start a conversation on
your phone, continue on your laptop. Tracks device presence via heartbeat and
routes notifications to the best available device.

### Usage

```python
from hbllm.serving.device_bridge import DeviceBridge, DeviceInfo

bridge = DeviceBridge(bus=message_bus)
await bridge.start()

# Register a device
bridge.register_device(
    DeviceInfo(
        device_id="iphone-1",
        tenant_id="user1",
        device_type="mobile",
        capabilities=["audio", "display"],
        push_token="fcm:abc123",
    )
)

# Find best device for notification
best = bridge.get_best_device("user1", required_capabilities=["display"])

# Handoff session between devices
await bridge.handoff_session("session-1", from_device="iphone-1", to_device="macbook-1")

# Stats
bridge.stats()
# {"total_devices": 3, "active_devices": 2, "tenants": 1, "handoffs": 1}
```

### Bus Events

| Topic              | When                                 |
| ------------------ | ------------------------------------ |
| `device.register`  | New device connects                  |
| `device.heartbeat` | Device sends presence ping           |
| `device.handoff`   | Session transfer requested           |
| `device.inactive`  | Device went stale (5-minute timeout) |

## Speaker Identification API

HBLLM supports per-tenant voice identification — enrolling speakers, identifying them in real-time, and retroactively matching unknowns.

### `POST /studio/voice/speakers/enroll`

Enroll a speaker's voice for identification:

```bash
curl -X POST http://localhost:8000/studio/voice/speakers/enroll \
  -H "Content-Type: application/json" \
  -d '{
    "speaker_id": "dumith",
    "speaker_name": "Dumith",
    "audio_hex": "<hex-encoded 16-bit PCM, 3+ seconds>",
    "sample_rate": 16000,
    "tenant_id": "default"
  }'
```

### `GET /studio/voice/speakers`

List all enrolled speakers for a tenant:

```bash
curl http://localhost:8000/studio/voice/speakers?tenant_id=default
```

### `DELETE /studio/voice/speakers/{speaker_id}`

Delete an enrolled speaker profile:

```bash
curl -X DELETE http://localhost:8000/studio/voice/speakers/dumith?tenant_id=default
```

---

## Studio Multimodal REST & Live WebSocket Hubs

For full request/response schemas and Flutter `NativePerceptionCore` FFI details, see [Open-World Native Multimodal API](../architecture/multimodal-openworld-api.md). All hubs isolate state by authenticated `(tenant_id, scene_id)` via `JWTAuthMiddleware` (fail-closed) and commit strictly via `TransactionOperation`s:

| Surface | Endpoints | Purpose |
| :--- | :--- | :--- |
| **Visual Canvas** | `/studio/canvas`, `POST /patch`, `POST /de-render`, `POST /synthesize`, `WS /studio/canvas/ws` | Live 2D SVG scene patch streaming, de-rendering & UI |
| **Soundscape** | `/studio/audio`, `POST /patch`, `POST /de-render`, `POST /synthesize`, `WS /studio/audio/ws` | WebAudio synthesizer, acoustic event de-rendering & streaming |
| **Sensory** | `/studio/sensory`, `POST /patch`, `POST /de-render`, `POST /synthesize`, `WS /studio/sensory/ws` | Multi-channel telemetry, 2D field & 3D cluster streaming |
| **Motion & Video** | `/studio/motion`, `POST /patch`, `POST /de-render`, `POST /av/de-render`, `WS /studio/motion/ws` | Trajectory playback & synchronized A/V ingestion |
| **Open-World Multimodal & Live Stream** | `POST /studio/multimodal/{correlate,bind-knowledge,verify-beliefs,learn-visual,learn-speech,dialogue,curiosity/self-teach,curiosity/resolve,synthesize-speech}`, `GET /recall/...`, `GET /curiosity`, `GET /streams`, `WS /studio/multimodal/ws` | Zero-LLM concept learning, curiosity, speech synthesis, real-time PCM VAD + camera + telemetry streaming (`multimodal.stream.update` bus topic) |

---

## Security Package (`hbllm.security`)

Core security modules that are platform-independent (no serving dependency):

| Module            | File                       | Purpose                                                                                       |
| ----------------- | -------------------------- | --------------------------------------------------------------------------------------------- |
| Tenant Guard      | `security/tenant_guard.py` | `contextvars`-based identity propagation, `@require_tenant` decorator                         |
| Trust Interceptor | `security/trust.py`        | MessageBus interceptor for signature verification, replay protection, and internal node trust |
| Audit Log         | `security/audit_log.py`    | Append-only SQLite audit trail with identity context                                          |
| Encryption        | `security/encryption.py`   | Field-level symmetric encryption (XOR keystream + HMAC-SHA256)                                |
