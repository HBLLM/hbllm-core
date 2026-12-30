---
title: "Flutter Mobile App Guide & API Reference"
description: "Complete standalone implementation blueprint, Laravel JWT broker pattern, code-verified REST/SSE/WebSocket API reference, Dart client patterns, and offline Rust FFI integration for building a separate Flutter mobile/tablet client against HBLLM Core."
---

# Flutter Mobile App Guide & Complete API Reference

Build a **separate Flutter repository** (iOS, Android, Tablet, macOS/Desktop) backed by **HBLLM Core** (`hbllm serve`) for deterministic Pure-HCIR dialogue (`en` / `si` / `ta`), Home Assistant / device control, real-time camera + microphone perception, Human-in-the-Loop (HITL) approvals, and offline edge sync.

> [!NOTE]
> Every HTTP path, query parameter, JSON field, WebSocket message type, and Rust FFI signature in this guide was verified directly against `hbllm/serving/` and `rust/perception/src/ffi.rs`.

---

## 1. System & Deployment Topology

HBLLM Core runs as a **stateless-HTTP / persistent-HCIR-graph FastAPI cognitive server**. In a multi-tenant production deployment, pair it with **Laravel + Filament** for user registration, billing, family/member invites, and admin management:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     Separate Flutter App Repository                     │
│  Chat & Voice · Camera Teaching · Home Controls · HITL Approvals · Edge │
└───────────────┬─────────────────────────────────────────┬───────────────┘
                │ 1. Login / Refresh (Sanctum)            │ 2. Cognitive APIs
                │    POST /api/hbllm/token                │    REST + SSE + WS
                ▼                                         ▼
┌───────────────────────────────┐        ┌────────────────────────────────┐
│   Laravel + Filament Portal   │        │     HBLLM Core (FastAPI)       │
│  • Tenant / Household RBAC    │◄──────►│  • JWTAuthMiddleware (HS256)   │
│  • User / Device Registry     │ Shared │  • Pure-HCIR VM + Registry     │
│  • Mints short-lived HS256    │ Secret │  • Multimodal Stream Hub (WS)  │
│    JWTs (`HBLLM_JWT_SECRET`)  │        │  • HITL Interventions & SSE    │
└───────────────────────────────┘        └────────────────┬───────────────┘
                                                          │ Plugins / Drivers
                                                          ▼
                                         ┌────────────────────────────────┐
                                         │ Home Assistant / IoT / Devices │
                                         │ (`plugins/hbllm_home_assistant`)│
                                         └────────────────────────────────┘
```

### Runtime Modes: Pure-HCIR Core vs. Full Brain Bus

When designing screens in Flutter, be aware of which endpoints run **out of the box in Pure-HCIR Core mode** (`hbllm serve`) versus endpoints that require an attached **Brain / MessageBus / DeviceBridge** (`_state["brain"]` / `_state["bus"]` / `_state["device_bridge"]` / `_state["synapse_gateway"]`):

| Readiness Mode | Endpoints | Notes for Flutter |
|---|---|---|
| **Always Ready (Pure-HCIR Core)** | `/health*`, `/v1/chat`, `/v1/chat/stream`, `/v1/chat/completions`, `WS /v1/chat/ws`, `/studio/multimodal/*`, `WS /studio/multimodal/ws`, `/studio/{canvas,audio,sensory,motion}/*`, `/v1/interventions*`, `/v1/personalization/profile`, `/v1/memory/*`, `/v1/sync/*`, `/v1/feedback`, `/v1/knowledge/*`, `/v1/rules`, `/v1/large-io/*`, `/v1/math/eval`, `/v1/kernel/agents*`, `/v1/cognitive/telemetry` | Zero external LLM calls; isolated per `tenant_id` via `CognitiveSystemRegistry`. |
| **Hybrid (Bus w/ Direct Node Fallback)** | `POST /v1/audio/transcribe`, `POST /v1/audio/synthesize`, `GET /v1/audio/voices` | Uses `bus.request(...)` if initialized; falls back cleanly to `AudioInputNode` / `AudioOutputNode` / `VoiceRegistry`. |
| **Requires Brain / Bus / Bridge** | `/v1/notifications*`, `/v1/autonomy/status`, `WS /v1/audio/ws`, `/studio/voice/speakers*`, `/v1/devices*`, `WS /v1/synapse/ws`, `/v1/synapse/webrtc/offer` | Returns HTTP `503` (or WS close `1011`) if `brain` / `bus` / `device_bridge` / `synapse_gateway` is not booted on the server. |

> [!WARNING]
> **Pure-Rust Standalone Route Governance (Pending Owner Sign-off):** In the standalone pure-Rust `hbllm-node` runtime, several legacy UI/SaaS paths listed in this guide (`/studio/voice/speakers*`, `/studio/canvas*`, `/studio/audio*`, `/studio/sensory*`, `/studio/motion*`, `/studio/multimodal/ws`, `/v1/notifications*`) are classified as `RETIRED_NON_CORE_410` with `OWNER_REVIEW_REQUIRED` (`0/103` owner-signed) in [`reports/m1-m5-closure/route-dispositions.tsv`](../../reports/m1-m5-closure/route-dispositions.tsv). Do not build new mobile client dependencies on those paths until the product owner signs off on `KEEP`/`IMPLEMENT_NATIVE`/`ALIAS`/`RETIRE`.

---

## 2. Authentication, JWT Contract & Multi-Tenant Roles

Configured in `hbllm/serving/auth.py` (`JWTAuthMiddleware`).

### Transport Rules

- **HTTP / SSE:** `Authorization: Bearer <HS256-JWT>` header on all endpoints **except** `/health`, `/health/live`, `/health/ready`, `/admin/static/*`, `/studio/static/*`, `/portal/static/*`, plus `/docs` and `/openapi.json` when `HBLLM_ENV != production`.
- **WebSockets:** Pass the JWT as a query parameter: `?token=<HS256-JWT>`. For `WS /studio/multimodal/ws`, also pass `&scene_id=<scene_id>`.
- **CORS / Origin Check:** `WS /studio/multimodal/ws` checks `Origin` against `HBLLM_WS_ALLOWED_ORIGINS` (comma-separated). Leave unset in pure-mobile deployments or include your Flutter Web / Capacitor origin when targeting browsers.

### HS256 JWT Claims Contract

Sign tokens using **HS256** with the exact same `HBLLM_JWT_SECRET` configured on HBLLM Core.

| Claim | Type | Required | Description |
|---|---|---|---|
| `tenant_id` | `string` | **Yes (always)** | Strict workspace, graph, and memory partition key (`Household` / `Organization`). |
| `exp` | `int` (Unix sec) | **Prod HTTP + Always on `/studio/multimodal/ws`** | Token expiration. Active `/studio/multimodal/ws` connections disconnect mid-session with code `1008` once `exp` is reached! |
| `user_id` | `string` | Recommended | Principal ID for HITL ownership, user-scoped personalization, and audit logs (defaults to `"default"`). |
| `device_id` | `string` | Recommended | Mobile device identifier for `DeviceBridge` presence & device-scoped personalization (defaults to `"default"`). |
| `role` | `string` | Recommended | Maps to ADR 009 `TrustTier` (see table below; unmapped strings fail closed to `UNTRUSTED`). |
| `trust_tier` | `int` (`0..4`) | Optional | Explicit integer override clamped to `[0, 4]` if issued by Laravel. |
| `authorized_scene_ids` (or `scene_ids`) | `list[string]` | Optional | Restricts `WS /studio/multimodal/ws` so a room tablet or guest phone can only join approved `scene_id`s. |
| `iss` / `aud` | `string` | If server sets `HBLLM_JWT_ISSUER` / `HBLLM_JWT_AUDIENCE` | Checked on `WS /studio/multimodal/ws` when env vars are set. |

### Role → ADR 009 `TrustTier` Mapping (`_ROLE_TRUST_MAP`)

Use **only** the exact role strings below in your Laravel token broker; unknown role strings fail closed to `UNTRUSTED (0)`:

| `role` Claim Value | `TrustTier` | Mobile Capabilities |
|---|---|---|
| `system` | `SYSTEM (4)` | Internal kernel/daemon use only — never mint to end-user phones. |
| `owner`, `admin` | `ADMIN (3)` | Full home/org owner: approve/deny/modify any HITL intervention, mint & revoke `DelegationGrant`s, set `tenant`-scoped policies, trigger break-glass safety controls. |
| `member`, `family`, `user` | `MEMBER (2)` | Standard household/team member: chat, teach concepts, receive `MEMBER`-tier notifications/interventions, manage `user`/`device` preferences, request actions. |
| `guest`, `visitor` | `GUEST (1)` | Limited read/dialogue; blocked from `/v1/interventions/stream` (`403`) and cannot resolve protected interventions. |
| `untrusted`, `unknown`, `intruder` | `UNTRUSTED (0)` | Fail-closed lowest privilege tier. |

> [!WARNING]
> **Local Development Bypass:** When `HBLLM_ENV != production` and `HBLLM_UNSAFE_DEV_AUTH=1`, HBLLM Core falls back to `resolve_sovereign_identity()` for unauthenticated local smoke tests. Never enable `HBLLM_UNSAFE_DEV_AUTH` in staging or production.

### Recommended Laravel Token Broker Pattern

Instead of embedding `HBLLM_JWT_SECRET` inside your compiled Flutter app (which can be reverse-engineered from APKs/IPAs):

1. Flutter authenticates the user against **Laravel** (Sanctum / Passport / email + password / biometrics).
2. Flutter calls Laravel `POST /api/hbllm/token` (passing `device_id`, `device_name`, and platform).
3. Laravel verifies the user's household/organization membership and `role`, mints a short-lived (e.g. **15–60 minute**) HS256 JWT signed with `config('hbllm.jwt_secret')`, and returns:
   ```json
   {
     "token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
     "expires_at": 1796680000,
     "hbllm_base_url": "https://core.example.com",
     "hbllm_ws_url": "wss://core.example.com",
     "tenant_id": "home_silva",
     "user_id": "usr_42",
     "role": "owner"
   }
   ```
4. Flutter stores the JWT in `flutter_secure_storage` and refreshes it automatically 60 seconds before `expires_at` (or upon HTTP `401` / WS `1008`).

---

## 3. Recommended Flutter Project Structure & Packages

Create a dedicated Flutter repository (e.g. `hbllm_mobile`) with a feature-first Clean Architecture layout:

```text
hbllm_mobile/
├── pubspec.yaml
├── lib/
│   ├── app/
│   │   ├── app.dart                     # MaterialApp.router + theme + localization (en, si, ta)
│   │   └── router.dart                  # go_router routes + auth redirect
│   ├── core/
│   │   ├── config/app_env.dart          # --dart-define env (HBLLM_BASE_URL, HBLLM_WS_URL, etc.)
│   │   ├── auth/
│   │   │   ├── auth_repository.dart     # Laravel Sanctum login + POST /api/hbllm/token
│   │   │   └── token_manager.dart       # Secure storage + proactive JWT refresh lock
│   │   ├── network/
│   │   │   ├── hbllm_dio_client.dart    # Dio + Bearer JWT interceptor + 401 retry
│   │   │   ├── sse_client.dart          # Streaming SSE reader (http.ByteStream)
│   │   │   └── ws_client.dart           # Auto-reconnecting WS wrapper + exp-aware reconnect
│   │   ├── audio/
│   │   │   ├── mic_streamer.dart        # 16 kHz mono PCM16 LE chunking (record package)
│   │   │   └── wav_player.dart          # Plays binary or base64 WAV replies
│   │   └── camera/
│   │       └── frame_capturer.dart      # Throttled JPEG resize/encode for camera.frame
│   └── features/
│       ├── chat/                        # /v1/chat, /v1/chat/stream, WS /v1/chat/ws
│       ├── multimodal/                  # /studio/multimodal/* + WS /studio/multimodal/ws
│       ├── curiosity/                   # Discovery cards & tap-to-teach labels
│       ├── devices/                     # /v1/devices* & presence/handoff
│       ├── interventions/               # HITL approval inbox + SSE + Delegations
│       ├── notifications/               # Proactive alerts + SSE + mark read
│       ├── knowledge/                   # Memory history, Graph explorer & Rules viewer
│       └── settings/                    # /v1/personalization/profile (en/si/ta, thresholds)
└── rust_ffi/                            # Optional native Rust NativePerceptionCore bridge
```

### Recommended `pubspec.yaml` Dependencies

```yaml
dependencies:
  flutter:
    sdk: flutter
  flutter_localizations:
    sdk: flutter
  intl: any

  # State management & routing
  flutter_riverpod: ^2.6.1
  go_router: ^14.6.0

  # Networking (REST, SSE, WebSocket)
  dio: ^5.7.0
  http: ^1.2.2
  web_socket_channel: ^3.0.1

  # Immutable models & serialization
  freezed_annotation: ^2.4.4
  json_annotation: ^4.9.0

  # Auth & local persistence (for offline sync queue)
  flutter_secure_storage: ^9.2.2
  shared_preferences: ^2.3.3

  # Audio, Camera & Notifications
  record: ^5.1.3                # 16 kHz mono PCM16 streaming & WAV recording
  audioplayers: ^6.1.0          # Play BytesSource WAV from audio_wav_b64 / FileResponse
  camera: ^0.11.0+2
  image_picker: ^1.1.2
  image: ^4.3.0                 # Client-side resize before base64 upload (< 2 MiB WS cap)
  flutter_local_notifications: ^18.0.1

dev_dependencies:
  build_runner: ^2.4.13
  freezed: ^2.5.7
  json_serializable: ^6.8.0
```

### Environment Configuration (`--dart-define`)

```dart
// lib/core/config/app_env.dart
class AppEnv {
  static const hbllmBaseUrl = String.fromEnvironment(
    'HBLLM_BASE_URL',
    defaultValue: 'http://10.0.2.2:8000', // Android emulator -> host localhost:8000
  );
  static const hbllmWsUrl = String.fromEnvironment(
    'HBLLM_WS_URL',
    defaultValue: 'ws://10.0.2.2:8000',
  );
  static const laravelBaseUrl = String.fromEnvironment(
    'LARAVEL_API_URL',
    defaultValue: 'http://10.0.2.2:8080',
  );
  static const defaultSceneId = String.fromEnvironment(
    'DEFAULT_SCENE_ID',
    defaultValue: 'living_room',
  );
}
```

- **Android Emulator → host machine:** `http://10.0.2.2:8000`
- **iOS Simulator → host machine:** `http://localhost:8000`
- **Physical Phone on LAN:** `http://<mac-or-server-lan-ip>:8000` (start server with `hbllm serve --host 0.0.0.0 --port 8000`).

---

## 4. Complete API Reference

Unless noted otherwise, every endpoint below requires `Authorization: Bearer <HS256-JWT>`.

### 4.1 Health, Metrics & Cognitive Telemetry

Source: `hbllm/serving/routes/health.py`, `hbllm/serving/api.py`, `hbllm/serving/routers/device_router.py`.

| Method | Path | Auth | Purpose & Response Shape |
|---|---|---|---|
| `GET` | `/health` | No | Server health: `{"status": "healthy", "nodes_registered": 1, "bus_type": "...", "provider_mode": "..."}` |
| `GET` | `/health/live` | No | Kubernetes liveness probe: `{"status": "alive"}` |
| `GET` | `/health/ready` | No | Readiness probe (`200` `"ready"` or `503` `"not_ready"`): `{"status": "ready", "checks": {"brain": "ok", "bus": "...", "provider": "..."}}` |
| `GET` | `/metrics` | Yes | JSON snapshot of `bus.metrics` (or `{"error": ...}` if no bus) |
| `GET` | `/metrics/prometheus` | Yes | Prometheus text exposition metrics |
| `GET` | `/routing/stats` | Yes | `{"status": "hcir_native", "message": "Pure-HCIR routing active"}` or `dual_router` stats |
| `GET` | `/v1/cognitive/telemetry` | Yes | Active goals, consolidated skill count, budget, SNN stats |

`GET /v1/cognitive/telemetry` response:

```json
{
  "goals": [
    {
      "goal_id": "goal_01",
      "name": "stabilize_living_room",
      "description": "Turn on fan when room feels warm",
      "goal_type": "hcir",
      "priority": 0.5,
      "status": "active",
      "progress": 0.0
    }
  ],
  "decision_traces": [],
  "active_budget": {
    "max_tokens": 8192,
    "max_time_ms": 15000.0,
    "max_branches": 20,
    "tokens_spent": 0,
    "branches_spent": 0,
    "elapsed_time_ms": 0.0,
    "is_exhausted": false
  },
  "consolidated_skills": 42,
  "snn_activations": [],
  "average_error": 0.0
}
```

---

### 4.2 Chat, Casual Dialogue & Real-Time Streaming

Source: `hbllm/serving/api.py`, `hbllm/serving/schemas.py`.

| Method / Protocol | Path | Mode | Purpose |
|---|---|---|---|
| `POST` | `/v1/chat` | Core | Single-turn or session chat (handles casual talk, Home Assistant commands, large-I/O routing, and HITL intervention flagging). |
| `POST` | `/v1/chat/stream` | Core | SSE (`text/event-stream`) token-by-token streaming response. |
| `POST` | `/v1/chat/completions` | Core | OpenAI-compatible chat completions (`stream: false` JSON or `stream: true` SSE). |
| `WS` | `/v1/chat/ws?token=<jwt>` | Core | Bidirectional chat WebSocket streaming tokens per utterance. |

#### `POST /v1/chat` Request (`ChatRequest`) & Response (`ChatResponse`)

> [!IMPORTANT]
> `tenant_id`, `user_id`, and `device_id` on `ChatRequest` are always overwritten from the verified JWT. Do not pass external providers (`"openai"`, `"anthropic"`): Pure-HCIR Core rejects non-`"pure-hcir"`/`"hcir"` values with HTTP `503`.

```json
// Request
{
  "text": "Good morning! How are you doing? Also turn off the hallway light.",
  "session_id": "mobile_session_01",
  "provider": "pure-hcir"
}

// Response
{
  "tenant_id": "home_silva",
  "user_id": "usr_42",
  "device_id": "pixel_9_pro",
  "session_id": "mobile_session_01",
  "correlation_id": "c7b8a91e-...",
  "response_text": "Good morning! Doing great here. Hallway light turned off.",
  "source_node": "pure-hcir",
  "confidence": 1.0,
  "provider_used": "pure-hcir",
  "usage": {
    "prompt_tokens": 11,
    "completion_tokens": 9,
    "total_tokens": 0
  },
  "intervention_id": null,
  "pending_intervention": false
}
```

If an action requires human confirmation (for example unlocking a front door or arming/disarming a security zone at insufficient trust tier), `pending_intervention` is `true` and `intervention_id` is populated so Flutter can immediately prompt the user to approve via `/v1/interventions/{intervention_id}/resolve`.

#### `POST /v1/chat/stream` SSE Format

Responds with `Content-Type: text/event-stream` and header `X-HBLLM-Engine: pure-hcir`:

```text
data: {"token": "Good", "done": false}

data: {"token": " morning!", "done": false}

data: {"token": "", "done": true, "correlation_id": "c7b8a91e-...", "source_node": "pure-hcir"}
```

#### `WS /v1/chat/ws?token=<jwt>`

- **Client → Server:** `{"text": "Hey there!", "session_id": "mobile_session_01"}`
- **Server → Client:**
  - Chunk: `{"token": "Hey!", "done": false}`
  - Final: `{"token": "", "done": true, "correlation_id": "...", "engine": "pure-hcir"}`
  - Error: `{"error": "Missing 'text' field"}` or `{"token": "", "done": true, "error": "timeout"}`

---

### 4.3 Open-World Multimodal Perception, Teaching & Live Streaming

Source: `hbllm/serving/studio/multimodal.py`. **All endpoints work directly in Pure-HCIR Core** and are ideal for Flutter camera + microphone assistants.

| Method / Protocol | Path | Purpose |
|---|---|---|
| `POST` | `/studio/multimodal/dialogue` | Typed text or spoken WAV (`wav_b64`) grounded dialogue turn with optional native WAV voice reply (`audio_wav_b64`). |
| `POST` | `/studio/multimodal/learn-visual` | Few-shot visual concept learning from camera photo (`image_b64` + `concept_label`). |
| `POST` | `/studio/multimodal/learn-speech` | Few-shot speaker-normalized spoken word learning (`word` + `wav_b64`). |
| `POST` | `/studio/multimodal/synthesize-speech` | Pure-Rust articulatory speech synthesis (`text` or `articulatory_tokens`) returning base64 PCM16 WAV. |
| `POST` | `/studio/multimodal/correlate` | Temporal cross-modal binding across Vision, Motion, Audio, and Sensory streams. |
| `POST` | `/studio/multimodal/bind-knowledge` | Bind active scene percepts/words to ingested document `ConceptNode`s & `GroundedConceptNode`s. |
| `POST` | `/studio/multimodal/verify-beliefs` | Verify `BeliefNode` claims against live scene measurements & emit `PredictionErrorNode`s. |
| `GET` | `/studio/multimodal/recall/concept/{term}` | Recall linked Vision/Motion/Audio/Sensory node IDs & beliefs for a term. |
| `GET` | `/studio/multimodal/recall/percept/{node_id}?scene_id=default` | Reverse-lookup concepts & peer modalities for a percept node. |
| `GET` | `/studio/multimodal/curiosity?scene_id=&commit_goals=false` | List unknown visual/speech observations awaiting labels ("What is this object?"). |
| `POST` | `/studio/multimodal/curiosity/self-teach` | Auto-resolve unknowns from nearby OCR/book context. |
| `POST` | `/studio/multimodal/curiosity/resolve` | Interactive tap-to-teach resolution for a `hypothesis_id`. |
| `GET` | `/studio/multimodal/streams` | List active streaming sessions for the tenant. |
| `WS` | `/studio/multimodal/ws?token=<jwt>&scene_id=<scene>` | Full-duplex live audio PCM16, camera frame, sensor telemetry, and interactive curiosity socket. |

#### Exact Request Schemas (`hbllm/serving/studio/multimodal.py`)

```json
// POST /studio/multimodal/dialogue (MultimodalDialogueRequest)
{
  "text": "What is near the kettle?",
  "wav_b64": null,
  "scene_id": "kitchen",
  "language": "en",
  "synthesize_voice": true,
  "use_native": true
}
// Note: provide EITHER "text" OR "wav_b64" (base64 WAV).
// Response: {"ok": true, "tenant_id": "...", "scene_id": "kitchen", "turn": {...}, "audio_wav_b64": "<b64-wav-or-null>"}

// POST /studio/multimodal/learn-visual (LearnVisualConceptRequest)
{
  "concept_label": "espresso_machine",
  "image_b64": "<base64 PNG or JPEG>",
  "scene_id": "kitchen",
  "bbox": [0.15, 0.20, 0.75, 0.85],
  "recognize_scene": true,
  "use_native": true
}

// POST /studio/multimodal/learn-speech (LearnSpokenWordRequest)
{
  "word": "lights_off",
  "wav_b64": "<base64 PCM16 WAV>",
  "speaker_id": "usr_42",
  "lang": "en",
  "use_native": true
}

// POST /studio/multimodal/synthesize-speech (SynthesizeSpeechRequest)
{
  "text": "Watering pump is now off.",
  "articulatory_tokens": null,
  "sample_rate": 16000,
  "f0_hz": 135.0,
  "phone_duration_s": 0.075,
  "use_native": true
}
// Response: {"ok": true, "tenant_id": "...", "sample_rate": 16000, "wav_size_bytes": 48044, "audio_wav_b64": "..."}

// POST /studio/multimodal/correlate (CorrelateSceneRequest)
{ "scene_id": "kitchen", "max_temporal_gap_s": 2.0, "max_edges": 128 }

// POST /studio/multimodal/bind-knowledge (BindKnowledgeRequest)
{ "scene_id": "kitchen", "ostensive_labels": {"percept_01": ["coffee mug"]} }

// POST /studio/multimodal/verify-beliefs (VerifyBeliefsRequest)
{ "scene_id": "kitchen" }

// POST /studio/multimodal/curiosity/self-teach (SelfTeachRequest)
{ "scene_id": "kitchen", "max_spatial_dist_px": 160.0 }

// POST /studio/multimodal/curiosity/resolve (ResolveCuriosityRequest)
{
  "hypothesis_id": "hyp_8a92f1",
  "label": "router",
  "image_b64": null,
  "wav_b64": null,
  "speaker_id": "usr_42",
  "lang": "en",
  "use_native": true
}
```

#### Live Bidirectional WebSocket Protocol: `WS /studio/multimodal/ws`

- **URL:** `wss://<host>/studio/multimodal/ws?token=<HS256-JWT>&scene_id=<scene_id>`
- **Hard Requirements:** JWT **must** contain `exp` and `tenant_id`. Optional `authorized_scene_ids` (or `scene_ids`) restricts which `scene_id` values the socket may join.
- **Server Limits:** `max_payload_bytes = 2,097,152` (2 MiB per JSON frame), `max_messages_per_second = 60`.
- **Initial Frame Sent on Connect:** `{"type": "multimodal.status", "status": {...}}`

| Direction | `type` | Payload Fields & Description |
|---|---|---|
| Client → Server | `ping` | `{}` → Server replies `{"type": "pong", "timestamp": 1796680123.4}` |
| Client → Server | `status` | `{}` → Server replies `{"type": "multimodal.status", "status": {...}}` |
| Client → Server | `audio.pcm` | `{"pcm_b64": "<b64 16kHz mono PCM16 LE>", "timestamp_s": 1.25}` (`timestamp_s` optional) |
| Client → Server | `audio.flush` | `{"timestamp_s": 2.10}` (`timestamp_s` optional; flushes current utterance buffer) |
| Client → Server | `camera.frame` | `{"image_b64": "<b64 JPEG/PNG>", "timestamp_s": 1.25, "ocr_regions": [], "auto_ocr": false}` |
| Client → Server | `telemetry.sample` | `{"channel": "temperature", "value": 24.5, "unit": "C", "timestamp_s": 1.25, "flush": false}` |
| Client → Server | `curiosity.resolve` | `{"hypothesis_id": "...", "label": "espresso machine", "image_b64": null, "wav_b64": null}` |
| Server → Clients | `multimodal.update` | Broadcast to all subscribers in `(tenant_id, scene_id)`: `{"type": "multimodal.update", "update": {...}}` |
| Server → Client | `multimodal.error` | `{"type": "multimodal.error", "code": "payload_too_large" \| "rate_limited" \| "invalid_json" \| "unsupported_type" \| "invalid_message", "error": "..."}` |

---

### 4.4 Voice, Audio & Speaker Identification

Source: `hbllm/serving/routers/audio_router.py`.

| Method / Protocol | Path | Mode | Request & Response |
|---|---|---|---|
| `POST` | `/v1/audio/transcribe` | Hybrid | `multipart/form-data` with field `file` (`.wav`, `.m4a`, etc.) → `{"text": "..."}` |
| `POST` | `/v1/audio/synthesize` | Hybrid | JSON `{"text": "Hello"}` → Binary `audio/wav` stream (`FileResponse`) |
| `GET` | `/v1/audio/voices?backend=kokoro` | Hybrid | Returns `{"voices": [...], "backend": "kokoro"}` |
| `POST` | `/studio/voice/speakers/enroll` | Bus req. | JSON `{"speaker_id": "usr_42", "speaker_name": "Dumith", "audio_hex": "<hex PCM16 >=3s>", "sample_rate": 16000}` |
| `GET` | `/studio/voice/speakers` | Bus req. | Lists enrolled speakers for the authenticated tenant |
| `DELETE` | `/studio/voice/speakers/{speaker_id}` | Bus req. | Deletes an enrolled speaker profile |
| `WS` | `/v1/audio/ws?token=<jwt>` | Bus req. | Full-duplex voice bus WebSocket (see frames below) |

`WS /v1/audio/ws` message frames:
- **Client → Server:**
  - `{"type": "config", "voice_id": "af_heart", "speed": 1.0}`
  - `{"type": "audio", "chunk": "<hex-encoded-pcm>", "sample_rate": 16000, "is_final": false}`
- **Server → Client:**
  - `{"type": "transcription", "text": "..."}`
  - `{"type": "response_text", "text": "..."}`
  - `{"type": "audio_chunk", "audio": "<hex-pcm>", "sample_rate": 24000, "is_final": false, "text": "..."}`

---

### 4.5 HITL Interventions, Safety Approvals & Scoped Delegations (ADR 009)

Source: `hbllm/serving/routes/interventions.py`. Crucial for Home Assistant / Jarvis physical actions (locks, garage doors, HVAC schedules, sensitive tools).

| Method | Path | Role Requirement | Purpose |
|---|---|---|---|
| `GET` | `/v1/interventions?status=pending&limit=50` | `MEMBER+` | List interventions (`status`: `pending`, `approved`, `denied`, `all`). Returns `{"interventions": [...], "pending_count": N}`. |
| `GET` | `/v1/interventions/{intervention_id}` | Clearance-checked | Fetch a single intervention record (`403` if insufficient trust tier). |
| `POST` | `/v1/interventions/{intervention_id}/resolve` | Required tier (`ADMIN` for Tier-2/high-risk) | Resolve intervention (`approve`, `deny`, `modify`, `clarify`) and resume checkpointed command. |
| `GET` | `/v1/interventions/delegations` | `MEMBER+` | List active non-expired `DelegationGrant`s visible to the caller. |
| `DELETE` | `/v1/interventions/delegations/{grant_id}?reason=...` | `ADMIN` / owner | Immediately revoke a temporary `DelegationGrant`. |
| `GET` | `/v1/interventions/stream` | `TrustTier > UNTRUSTED (0)` | SSE stream pushing `hitl.intervention.*` events in real time. |

#### Resolving an Intervention (`InterventionResolveRequest`)

```json
// POST /v1/interventions/intv_91c2/resolve
{
  "decision": "approve",
  "comment": "Confirmed from living room phone",
  "modified_params": null,
  "clarification": null,
  "grant_ttl_seconds": 3600.0
}

// Response
{
  "status": "resolved",
  "intervention": { "...": "..." },
  "evidence_node_id": "ev_...",
  "delegation_grant_id": "grant_...",
  "execution_receipt": {
    "command_id": "cmd_...",
    "capability": "motor.interact",
    "target": "front_door_lock",
    "success": true,
    "result": { "...": "..." },
    "error": null,
    "evidence_node_id": "ev_..."
  }
}
```

#### `GET /v1/interventions/stream` SSE Format

- Events arrive as:
  ```text
  event: intervention
  data: {"event_type": "hitl.intervention.created", "tenant_id": "home_silva", "intervention_id": "intv_91c2", "...": "..."}

  : keepalive
  ```

---

### 4.6 Proactive Notifications & Autonomy

Source: `hbllm/serving/routes/notifications.py` (requires `brain` initialized on server).

| Method | Path | Purpose & Payload |
|---|---|---|
| `GET` | `/v1/notifications?category=&limit=50` | Unread notifications → `{"notifications": [...], "unread_count": N}` |
| `GET` | `/v1/notifications/all?limit=100&include_read=false` | All notifications → `{"notifications": [...], "total": N}` |
| `POST` | `/v1/notifications/read` | Body `{"notification_id": "abc123"}` or `{"all": true}` → `{"marked_read": N}` |
| `GET` | `/v1/notifications/stream` | SSE stream: `event: notification\ndata: {...}\n\n` with 30s `: keepalive\n\n` |
| `GET` | `/v1/autonomy/status` | `AutonomyCore`, proactive processor, and notification gateway telemetry |

---

### 4.7 Personalization, Language (`en` / `si` / `ta`) & Fuzzy Thresholds

Source: `hbllm/serving/routes/personalization.py`. **Runs in Pure-HCIR Core.**

Layered resolution priority: **`device > user > tenant > default`**.

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/personalization/profile` | Resolve caller's effective layered profile (`preferences`, `language`, `fuzzy_thresholds`, `hard_policies`). |
| `PATCH` | `/v1/personalization/profile` | Update preferences, `preferred_language` (`"en"`, `"si"`, `"ta"`), or personal fuzzy thresholds. |
| `DELETE` | `/v1/personalization/profile?dimension=&scope=user` | Reset a specific dimension or entire scope (`user` \| `tenant` \| `device`). |

`PATCH /v1/personalization/profile` (`PreferencePatchRequest`) — note `scope: "tenant"` requires `ADMIN` (`owner` / `admin`):

```json
{
  "preferences": {
    "conciseness": 0.8,
    "voice_confirmations": 0.9
  },
  "scope": "user",
  "preferred_language": "si",
  "fuzzy_thresholds": [
    {
      "target_id": "bedroom_warm_c",
      "value": 27.5,
      "contextual_scope": "night"
    }
  ],
  "reason": "Updated from Flutter Settings screen"
}
```

---

### 4.8 Memory, Offline Edge Sync, Feedback & Knowledge Graph

Source: `hbllm/serving/routes/memory.py`, `hbllm/serving/schemas.py`. **All work in Pure-HCIR Core.**

| Method | Path | Request / Query & Notes |
|---|---|---|
| `GET` | `/v1/memory/{session_id}?limit=20` | Retrieve conversation turns → `{"session_id": "...", "tenant_id": "...", "turns": [...]}` |
| `POST` | `/v1/sync/episodic` | Body `{"memories": [{"session_id": "...", "content": "...", "outcome": "...", "reward": 1.0}]}` (SHA-256 deduplicated). |
| `POST` | `/v1/sync/semantic` | Body `{"knowledge_items": [{"claim": "Kitchen kettle uses plug 2", "...": "..."}]}` (SHA-256 deduplicated). |
| `POST` | `/v1/feedback` | Thumbs up/down (`1`/`-1`/`0`), corrections, preferences, fuzzy targets, or ADMIN `hard_policy`. See `FeedbackRequest` below. |
| `GET` | `/v1/knowledge/stats` | `{"entity_count": N, "relation_count": M, "tenant_id": "..."}` |
| `GET` | `/v1/knowledge/{entity}?direction=both&relation_type=` | Graph neighbors (`in`, `out`, `both`). |
| `GET` | `/v1/knowledge/subgraph/{entity}?depth=2` | Extract `{entities, relations}` subgraph for mobile visualization. |
| `GET` | `/v1/knowledge/path?from_entity=A&to_entity=B&max_depth=5` | Shortest path trail between two graph entities. |
| `GET` | `/v1/rules` | Learned tenant `Rule` / `LearnedRuleNode` list (`{"rules": [...], "total": N}`). |

#### `POST /v1/feedback` (`FeedbackRequest`)

```json
{
  "tenant_id": "home_silva",
  "message_id": "c7b8a91e-...",
  "rating": 1,
  "feedback_type": "reward",
  "prompt": "Dim the living room lights",
  "response": "Living room lights dimmed to 30%.",
  "comment": "Just right for movie night",
  "scope_level": "user"
}
```

Supported `feedback_type` values: `"reward"`, `"correction"`, `"preference"`, `"clarification"`. Optional fields include `execution_id`, `skill_id`, `rule_id`, `intervention_id`, `corrected_action`, `corrected_response`, `preference_dimension`, `preference_weight` (`0.0..1.0`), `device_id`, `fuzzy_target`, `hard_policy` (`ADMIN` only), `clarification`.

---

### 4.9 Smart-Home Devices, Presence, Session Handoff & Edge Synapse

Source: `hbllm/serving/routers/device_router.py`.

| Method / Protocol | Path | Mode | Purpose & Payload |
|---|---|---|---|
| `GET` | `/v1/devices` | Hybrid | Lists hardware drivers (`devices`) and connected mobile/client devices (`client_devices`). Returns empty lists if `DriverManager` is absent. |
| `GET` | `/v1/devices/{device_id}` | `DriverManager` | Descriptor, connection status, and capabilities for one device. |
| `POST` | `/v1/devices/{device_id}/action` | `DriverManager` | Body `{"action_id": "...", "semantic_intent": "turn_off", "parameters": {}, "confidence": 1.0}` → `success`, `causal_delta`, `info`. |
| `DELETE` | `/v1/devices/{device_id}` | `DriverManager` | Detach / disconnect an active driver. |
| `POST` | `/v1/devices/presence/register` | `DeviceBridge` | Register this Flutter device: `{"device_id": "pixel_9", "device_type": "mobile_android", "capabilities": ["mic","camera","speaker","push"], "push_token": "<fcm-or-apns>", "metadata": {}}`. |
| `POST` | `/v1/devices/presence/{device_id}/heartbeat` | `DeviceBridge` | Keepalive heartbeat (`{"status": "ok", "device_id": "..."}`). |
| `POST` | `/v1/devices/presence/handoff` | `DeviceBridge` | Seamless session transfer: `{"session_id": "...", "from_device": "pixel_9", "to_device": "kitchen_ipad"}`. |
| `GET` | `/v1/devices/presence/active` | Hybrid | Active client devices for the tenant (`devices`, `count`). |
| `GET` | `/v1/devices/presence/best?capabilities=speaker,mic` | `DeviceBridge` | Select best active client matching capabilities. |
| `WS` | `/v1/synapse/ws?token=<jwt>` | `SynapseGateway` | Bidirectional edge telemetry/command socket (JWT requires `tenant_id`, `user_id`, `device_id`). |
| `POST` | `/v1/synapse/webrtc/offer` | `WebRTCGateway` | P2P perception SDP signaling: `{"sdp": "...", "type": "offer"}`. |

---

### 4.10 4-Modality Studio Hubs (Power-User / Sensor Inspector)

For tablet dashboards or specialized sensor tools, HBLLM also exposes dedicated per-modality REST + WebSocket hubs (documented in [Open-World Multimodal & FFI](../architecture/multimodal-openworld-api.md)):

| Hub Module | Paths |
|---|---|
| Visual Canvas (`hbllm/serving/studio/canvas.py`) | `WS /studio/canvas/ws`, `POST /studio/canvas/patch`, `POST /studio/canvas/de-render` |
| Soundscape Audio (`hbllm/serving/studio/soundscape.py`) | `WS /studio/audio/ws`, `POST /studio/audio/patch`, `POST /studio/audio/de-render`, `POST /studio/audio/synthesize` |
| Multi-Channel Sensory (`hbllm/serving/studio/sensory.py`) | `WS /studio/sensory/ws`, `POST /studio/sensory/patch`, `POST /studio/sensory/de-render`, `POST /studio/sensory/synthesize` |
| Temporal Motion (`hbllm/serving/studio/motion.py`) | `WS /studio/motion/ws`, `POST /studio/motion/patch`, `POST /studio/motion/de-render`, `POST /studio/motion/de-render-av`, `POST /studio/motion/synthesize` |

---

### 4.11 Large-Scale Documents, Math & Multi-Agent Kernel

Source: `hbllm/serving/routers/large_io_router.py`, `hbllm/serving/schemas.py`. **All work in Pure-HCIR Core.**

| Method | Path | Request Model Fields |
|---|---|---|
| `POST` | `/v1/large-io/ingest` | `doc_id`, `content`, `target_span_bytes=6144`, `overlap_bytes=256`, `max_spans_per_section=12` |
| `POST` | `/v1/large-io/query` | `doc_id`, `query`, `mode="local"`, `top_k=8`, `max_bundle_tokens=4096`, `enum_pattern`, `agg_pattern`, `seed_symbols`, `use_transducer=true` |
| `POST` | `/v1/large-io/compile` | `blueprint_id`, `doc_id`, `title`, `target_format="markdown"`, `units`, `contracts` |
| `POST` | `/v1/large-io/discover-math` | `doc_id`, `discover_theories=true`, `max_proofs=12`, `max_vars=3`, `compile_report=false` |
| `POST` | `/v1/math/eval` | `expression`, `term`, `rules`, `variables`, `fuel=256` |
| `GET` | `/v1/kernel/agents` | List tenant-scoped peers in `MultiAgentCoordinator` |
| `POST` | `/v1/kernel/agents/register` | `name`, `agent_id`, `capabilities`, `endpoint`, `metadata` |
| `POST` | `/v1/kernel/agents/delegate` | `description`, `agent_id`, `required_capabilities`, `input_data`, `timeout_s=30.0`, `priority=0` |
| `DELETE` | `/v1/kernel/agents/{agent_id}` | Remove a registered peer agent |

---

## 5. Production Flutter / Dart Implementation Patterns

### 5.1 Token Manager & Authenticated `Dio` Client

```dart
// lib/core/network/hbllm_dio_client.dart
import 'package:dio/dio.dart';

typedef TokenProvider = Future<String> Function({bool forceRefresh});

Dio createHbllmDio({
  required String baseUrl,
  required TokenProvider getToken,
}) {
  final dio = Dio(BaseOptions(
    baseUrl: baseUrl,
    connectTimeout: const Duration(seconds: 10),
    receiveTimeout: const Duration(seconds: 60),
    headers: {'Content-Type': 'application/json'},
  ));

  dio.interceptors.add(
    QueuedInterceptorsWrapper(
      onRequest: (options, handler) async {
        final token = await getToken();
        options.headers['Authorization'] = 'Bearer $token';
        handler.next(options);
      },
      onError: (err, handler) async {
        if (err.response?.statusCode == 401 &&
            err.requestOptions.extra['retried'] != true) {
          final freshToken = await getToken(forceRefresh: true);
          final opts = err.requestOptions..extra['retried'] = true;
          opts.headers['Authorization'] = 'Bearer $freshToken';
          final retryResp = await dio.fetch(opts);
          return handler.resolve(retryResp);
        }
        handler.next(err);
      },
    ),
  );
  return dio;
}
```

### 5.2 SSE Reader for `/v1/chat/stream`, `/v1/interventions/stream` & `/v1/notifications/stream`

Using `package:http` directly handles both `POST` SSE (`/v1/chat/stream`) and long-lived `GET` SSE streams (`/v1/interventions/stream`, `/v1/notifications/stream`), ignoring `: keepalive` comments cleanly:

```dart
// lib/core/network/sse_client.dart
import 'dart:async';
import 'dart:convert';
import 'package:http/http.dart' as http;

class SseEvent {
  const SseEvent({required this.event, required this.data});
  final String event;
  final String data;
  Map<String, dynamic> get json => jsonDecode(data) as Map<String, dynamic>;
}

Stream<SseEvent> openSseStream({
  required Uri uri,
  required String jwt,
  String method = 'GET',
  Map<String, dynamic>? body,
}) async* {
  final client = http.Client();
  try {
    final req = http.Request(method, uri)
      ..headers['Authorization'] = 'Bearer $jwt'
      ..headers['Accept'] = 'text/event-stream';
    if (body != null) {
      req.headers['Content-Type'] = 'application/json';
      req.body = jsonEncode(body);
    }

    final streamed = await client.send(req);
    if (streamed.statusCode != 200) {
      throw StateError('SSE failed with HTTP ${streamed.statusCode}');
    }

    var currentEvent = 'message';
    final dataLines = <String>[];

    await for (final line
        in streamed.stream.transform(utf8.decoder).transform(const LineSplitter())) {
      if (line.isEmpty) {
        if (dataLines.isNotEmpty) {
          yield SseEvent(event: currentEvent, data: dataLines.join('\n'));
          currentEvent = 'message';
          dataLines.clear();
        }
      } else if (line.startsWith(':')) {
        continue; // Server keepalive comment (: keepalive)
      } else if (line.startsWith('event:')) {
        currentEvent = line.substring(6).trim();
      } else if (line.startsWith('data:')) {
        dataLines.add(line.substring(5).trim());
      }
    }
  } finally {
    client.close();
  }
}
```

### 5.3 Live Multimodal Streaming Controller (`WS /studio/multimodal/ws`)

Handles `?token=<jwt>&scene_id=<scene_id>`, periodic `ping`, `audio.pcm` + `audio.flush`, throttled `camera.frame`, `telemetry.sample`, and `multimodal.update` broadcasts:

```dart
// lib/features/multimodal/multimodal_stream_client.dart
import 'dart:async';
import 'dart:convert';
import 'dart:typed_data';
import 'package:web_socket_channel/web_socket_channel.dart';

class MultimodalStreamClient {
  MultimodalStreamClient({
    required this.wsBaseUrl,
    required this.sceneId,
    required this.getFreshToken,
  });

  final String wsBaseUrl;
  final String sceneId;
  final Future<String> Function({bool forceRefresh}) getFreshToken;

  WebSocketChannel? _channel;
  Timer? _pingTimer;
  final _updates = StreamController<Map<String, dynamic>>.broadcast();
  Stream<Map<String, dynamic>> get updates => _updates.stream;

  Future<void> connect() async {
    final token = await getFreshToken();
    final uri = Uri.parse('$wsBaseUrl/studio/multimodal/ws').replace(
      queryParameters: {'token': token, 'scene_id': sceneId},
    );
    _channel = WebSocketChannel.connect(uri);
    await _channel!.ready;

    _pingTimer?.cancel();
    _pingTimer = Timer.periodic(
      const Duration(seconds: 20),
      (_) => _send({'type': 'ping'}),
    );

    _channel!.stream.listen(
      (raw) {
        final msg = jsonDecode(raw as String) as Map<String, dynamic>;
        _updates.add(msg);
      },
      onDone: () async {
        _pingTimer?.cancel();
        // Close code 1008 happens on mid-session JWT exp -> refresh & reconnect
        if (_channel?.closeCode == 1008) {
          await getFreshToken(forceRefresh: true);
        }
      },
      onError: (Object err) => _updates.addError(err),
    );
  }

  /// Send 16 kHz mono signed 16-bit little-endian PCM chunks (e.g., 40–100 ms each).
  void sendAudioPcm16(Uint8List pcmBytes, {double? timestampS}) {
    _send({
      'type': 'audio.pcm',
      'pcm_b64': base64Encode(pcmBytes),
      if (timestampS != null) 'timestamp_s': timestampS,
    });
  }

  void flushAudio({double? timestampS}) {
    _send({'type': 'audio.flush', if (timestampS != null) 'timestamp_s': timestampS});
  }

  /// Upload resized JPEG/PNG bytes (< 2 MiB max frame limit; stay <= 250 KiB on mobile).
  void sendCameraFrame(Uint8List jpegBytes, {double? timestampS, bool autoOcr = false}) {
    _send({
      'type': 'camera.frame',
      'image_b64': base64Encode(jpegBytes),
      'auto_ocr': autoOcr,
      if (timestampS != null) 'timestamp_s': timestampS,
    });
  }

  void sendTelemetry(String channel, double value, {String unit = '', bool flush = false}) {
    _send({
      'type': 'telemetry.sample',
      'channel': channel,
      'value': value,
      'unit': unit,
      'flush': flush,
    });
  }

  void resolveCuriosity(String hypothesisId, String label) {
    _send({
      'type': 'curiosity.resolve',
      'hypothesis_id': hypothesisId,
      'label': label,
    });
  }

  void _send(Map<String, dynamic> payload) {
    _channel?.sink.add(jsonEncode(payload));
  }

  Future<void> dispose() async {
    _pingTimer?.cancel();
    await _channel?.sink.close();
    await _updates.close();
  }
}
```

### 5.4 Playing Native Base64 WAV Replies (`audio_wav_b64`)

Both `POST /studio/multimodal/dialogue` (with `synthesize_voice: true`) and `POST /studio/multimodal/synthesize-speech` return a standard 16 kHz PCM16 RIFF WAV encoded in `audio_wav_b64`:

```dart
// lib/core/audio/wav_player.dart
import 'dart:convert';
import 'package:audioplayers/audioplayers.dart';

class HbllmWavPlayer {
  final AudioPlayer _player = AudioPlayer();

  Future<void> playBase64Wav(String audioWavB64) async {
    final bytes = base64Decode(audioWavB64);
    await _player.stop();
    await _player.play(BytesSource(bytes, mimeType: 'audio/wav'));
  }

  Future<void> dispose() => _player.dispose();
}
```

### 5.5 HITL Intervention Approval Flow

Two ways an intervention surfaces in Flutter:
1. **Inline from Chat:** `POST /v1/chat` returns `pending_intervention: true` and `intervention_id: "intv_..."` → open an approval modal card right below the assistant message.
2. **Real-Time Global Listener:** Keep `/v1/interventions/stream` open in a Riverpod `StreamProvider` so high-risk actions triggered by automations or other family members pop an approval banner anywhere in the app.

Actions available in the modal map directly to `POST /v1/interventions/{id}/resolve`:
- **Approve Once:** `{"decision": "approve"}`
- **Approve for 1 Hour:** `{"decision": "approve", "grant_ttl_seconds": 3600}` (mints an ADR 009 `DelegationGrant`)
- **Deny:** `{"decision": "deny", "comment": "Not right now"}`
- **Modify Parameters:** `{"decision": "modify", "modified_params": {...}}`

---

## 6. Optional On-Device Offline Edge Rust FFI (`rust/perception/src/ffi.rs`)

HBLLM Core ships a pure-Rust, **zero-Python** perception facade `NativePerceptionCore` in `rust/perception/src/ffi.rs` (crate `hbllm_perception_rs`, `rlib`-safe). Using [`flutter_rust_bridge`](https://cjycode.com/flutter_rust_bridge/) or Mozilla UniFFI, your Flutter app can compile those exact kernels for `aarch64-linux-android` and `aarch64-apple-ios` to reduce bandwidth and keep basic perception responsive offline:

| Method on `NativePerceptionCore` | Input | Purpose on Mobile |
|---|---|---|
| `new_streaming_vad(...)` | `sample_rate`, `frame_ms`, thresholds | **On-device Voice Activity Detection (`StreamingSpeechVad`)** — avoids streaming silent microphone frames over Wi-Fi/cellular to `WS /studio/multimodal/ws`. |
| `visual_descriptor_from_rgba(...)` | RGBA frame (`width`, `height`) | Extracts L2-normalized 64-D visual descriptor on device. |
| `natural_visual_regions_from_rgba(...)` | RGBA frame, `min_area`, `max_regions` | Foreground region proposals + 64-D descriptors on textured backgrounds. |
| `multiscale_patch_descriptors_from_rgba(...)` | RGBA frame, `max_patches` | Rotation/scale/occlusion-invariant patch + LIF-SNN descriptors. |
| `match_patch_bags(...)` | `query`, `proto`, `top_k_ratio` | Trimmed bidirectional Chamfer cosine matcher. |
| `speech_frames_from_wav(...)` / `_robust(...)` | WAV bytes | Extracts 10 ms cochlear/MFCC+Δ frames locally. |
| `speech_dtw_distance(...)` & `speech_subsequence_match(...)` | Frame sequences | On-device spoken keyword / wake-word DTW matching. |
| `synthesize_articulatory_wav(...)` & `synthesize_text_wav(...)` | Articulatory tokens or text | Offline formant WAV speech generation (`PCM16` bytes). |

**Hybrid Online/Offline Sync Pattern:**
1. Record audio/observations while offline in local app storage + run `StreamingSpeechVad` on-device.
2. When connectivity returns, replay queued turns and observations in batches to `POST /v1/sync/episodic` and `POST /v1/sync/semantic` (both are idempotent via server-side SHA-256 deduplication).

---

## 7. Local Setup, Test JWT Minting & Flutter Implementation Checklist

### 7.1 Boot HBLLM Core & Verify From Host

```bash
# From HBLLM/core/
export HBLLM_JWT_SECRET="dev-shared-secret-change-in-prod"
.venv/bin/python -m hbllm serve --host 0.0.0.0 --port 8000
```

Mint a test `owner` JWT for Flutter development (`tenant_id="home_silva"`):

```bash
.venv/bin/python - <<'PY'
import os, time, jwt
print(jwt.encode(
    {
        "tenant_id": "home_silva",
        "user_id": "usr_dev",
        "device_id": "flutter_sim_1",
        "role": "owner",
        "exp": int(time.time()) + 86400,
    },
    os.environ["HBLLM_JWT_SECRET"],
    algorithm="HS256",
))
PY
```

Quick smoke test with `curl`:

```bash
export DEV_JWT="<paste-token-here>"
curl -s http://localhost:8000/health | jq .
curl -s -X POST http://localhost:8000/v1/chat \
  -H "Authorization: Bearer $DEV_JWT" \
  -H "Content-Type: application/json" \
  -d '{"text": "Good morning! How are you?", "session_id": "flutter_smoke"}' | jq .
```

### 7.2 Phased Implementation Checklist for the Separate Flutter Repo

- [ ] **Phase 1 — Auth, Localization & Grounded Chat**
  - Laravel Sanctum login + `POST /api/hbllm/token` HS256 JWT fetch + proactive refresh
  - `GET /health` server status pill + `GET`/`PATCH /v1/personalization/profile` language picker (`en` / `si` / `ta`)
  - Chat UI over `POST /v1/chat/stream` + `GET /v1/memory/{session_id}` + 👍/👎 `POST /v1/feedback`
- [ ] **Phase 2 — Voice, Smart Home & HITL Safety Approvals**
  - Hold-to-talk audio → `POST /studio/multimodal/dialogue` (`wav_b64`, `synthesize_voice: true`) + `audio_wav_b64` playback
  - HITL Intervention Inbox & modal backed by `GET /v1/interventions`, `GET /v1/interventions/stream`, `POST /v1/interventions/{id}/resolve`, and `GET/DELETE /v1/interventions/delegations`
  - Device & Presence cards (`/v1/devices`, `/v1/devices/presence/{register,heartbeat,handoff}`) + SSE notifications (`/v1/notifications/stream`)
- [ ] **Phase 3 — Live Multimodal Camera + Audio Room & Curiosity Teaching**
  - Real-time `WS /studio/multimodal/ws?token=...&scene_id=...` session with mic PCM16 streaming and throttled JPEG `camera.frame` uploads
  - Tap-to-teach object/device screen (`POST /studio/multimodal/learn-visual` & `POST /studio/multimodal/learn-speech`)
  - Curiosity card feed (`GET /studio/multimodal/curiosity` → `POST /studio/multimodal/curiosity/resolve`)
  - Knowledge Graph & Learned Rules explorer (`GET /v1/knowledge/stats`, `/v1/knowledge/subgraph/{entity}`, `/v1/rules`)
- [ ] **Phase 4 — Offline Resilience & Edge Rust FFI**
  - Offline action/episode queue synced on reconnect via `POST /v1/sync/episodic` and `POST /v1/sync/semantic`
  - Optional `flutter_rust_bridge` wrapping `rust/perception/src/ffi.rs` (`NativePerceptionCore`) for on-device `StreamingSpeechVad` gating and offline speech synthesis
