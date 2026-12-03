# HBLLM Security & Governance

HBLLM is designed for enterprise environments where data isolation, secure code execution, and model integrity are mission-critical. This document outlines the security architecture implemented in the `core` package.

## 1. Code Sandboxing & Capability Isolation (`CapabilitySandboxManager`)

Autonomous tool and Python execution is protected by a formal two-tier sandboxing pipeline in `hbllm.hcir.kernel.capability_sandboxing` (see **[Sandboxing Architecture](architecture/sandboxing.md)**):

- **Tier 1 (Logical Policy Sandbox):** `PermissionEngine` + `CapabilitySandboxManager` checks `TrustLevel` (`SYSTEM`, `VERIFIED`, `UNTRUSTED`), `CapabilityPermissions` (`allow_filesystem`, `allow_network`, `allow_subprocess`, `allow_db_write`), and `infer_capability_permissions()` before dispatch.
- **Tier 2 (Physical Process Isolation):** `SandboxedExecutor` validates Python ASTs (blocking `exec`, `eval`, `__import__`, `__subclasses__`, `os`, `sys`, `subprocess`), executes inside `python -I`, while `run_sandboxed_command()` (`hbllm.hcir.kernel.subprocess_sandbox`) isolates external plugin subprocesses (`plugins/hbllm_terminal`, `plugins/compiler-verification`) with POSIX `RLIMIT_AS` / `RLIMIT_CPU` / `RLIMIT_FSIZE` quotas, `unshare --user --net` when available, immediate parent write-end pipe closure, and `os.killpg` timeout cleanup.
- **Multi-Tenant Workspace & Tx Enforcement:** `TieredWorkspace`, `HCIRWorkspaceState`, `HCIRInterpreter`, and `HCIRGateway` propagate `Scope(tenant_id=...)` into every `HCIRTransaction` verified by `ConstitutionalVerifier`.
- **SSRF-Protected Web Fetch:** `WebCapabilityExecutor` (`hbllm.hcir.capabilities.web_capabilities`) validates every URL with `is_safe_url()` before connecting.

## 2. Multi-Tenant Identity & Data Isolation

HBLLM enforces strict multi-tenant data isolation using an **identity triplet** — every operation is scoped to a `(tenant_id, user_id, device_id)` context.

### Identity Triplet

All security-sensitive operations require a fully resolved identity:

| Field | Purpose | Source |
|-------|---------|--------|
| `tenant_id` | Organization-level isolation | JWT payload or API key |
| `user_id` | User-level isolation within a tenant | JWT payload |
| `device_id` | Device-level isolation (edge/IoT) | JWT payload or device registration |

### Tenant Guard (`hbllm.security.tenant_guard`)

The `TenantGuard` module uses Python `contextvars` to propagate identity through async call chains. It supports three configurable enforcement modes:

| Mode | Behavior | Use Case |
|------|----------|----------|
| `OFF` | No enforcement — all access allowed | Local development, single-user |
| `WARN` | Log violations but allow access | Staging, migration monitoring |
| `STRICT` | Raise `TenantIsolationError` on violations | Production, compliance |

Configure via YAML (`hbllm.yaml.example`) or environment variable:

```yaml
security:
  tenant_guard_mode: WARN  # OFF | WARN | STRICT
  isolation_level: TENANT  # TENANT | USER | DEVICE
```

Or via environment variable:

```bash
export HBLLM_TENANT_GUARD_MODE=STRICT
```

### `@require_tenant` Decorator

All data-access methods are protected with the `@require_tenant` decorator, which validates the identity context before any read or write:

```python
from hbllm.security.tenant_guard import require_tenant


@require_tenant
async def store(self, content: str, metadata: dict, *, tenant_id: str, **kwargs):
    # tenant_id is validated before this code runs
    ...
```

**Protected layers:**

- `HCIRMemoryBackend` (`hbllm.hcir.adapters.hcir_memory_backend`) — `store_episode()`, `store_concept()`, `search_across_memory_types()`
- `TieredWorkspace` (`hbllm.hcir.workspace_tiers`) — `Working`, `Brain`, `Persistent`, and `Meta` tiers scoped by `tenant_id`
- `SQLiteSpanStore` / `SQLiteEventStore` (`hbllm.hcir.stores`) — all tenant-scoped span and ledger reads/writes

### Logical Data Isolation

- Every message on the `CognitiveEventBus` carries a mandatory `tenant_id` and `session_id`.
- `TieredWorkspace`, `SQLiteEventStore`, and `SQLiteSpanStore` partition all storage, graph nodes, and span indexes by `tenant_id`. An agent reasoning on behalf of Tenant A cannot access or "remember" data from Tenant B.
- `WorkspaceManager` (`hbllm.serving.workspace_manager`) isolates session scratchpad directories per tenant and session.

*(Verified via automated tests: `test_integration.py::TestEndToEndPipeline::test_multi_tenant_isolation`, `test_e2e_tenant.py`, `test_identity_isolation.py`)*

## 3. Constitutional Transaction Integrity (`ConstitutionalVerifier`)

Every state mutation in the Pure-HCIR Cognitive OS flows through `TransactionManager` and `ConstitutionalVerifier` (`hbllm.hcir.kernel.governance.constitutional_verifier`):

- **Commit Authority Grants (`CommitAuthorityRegistry`):** Tracks authorized writers and scope boundaries per tier (`Working`, `Brain`, `Persistent`, `Meta`).
- **6-Stage Verification Pipeline (`create_default_pipeline`):** Validates `ScopeVerifier`, `SchemaVerifier`, `ResourceVerifier`, `PolicyVerifier`, `BranchModeVerifier`, and `ConstitutionalVerifier`, triggering atomic in-flight rollback on rejection.
- **Hash-Chained Event Store:** `SQLiteEventStore` (`hbllm.hcir.stores.sqlite_event_store`) verifies historical ledger integrity via `verify_chain_integrity()`.

## 4. Input Sanitization & Serving Security

The serving layer (`hbllm.serving.security`) provides defense-in-depth for all HTTP and WebSocket endpoints:

### Input Sanitization

| Function | Protection |
|----------|-----------|
| `sanitize_input()` | Strips control characters, truncates to configurable max length |
| `detect_injection()` | Regex-based prompt injection detection with risk scoring (`none`, `low`, `high`) |

Injection patterns detected include:
- `ignore previous instructions`
- `you are now in X mode`
- `disregard all prior` 
- Raw model tokens (`[INST]`, `<|im_start|>`)

### Request Body Limits

`BodySizeLimitMiddleware` enforces per-endpoint body size limits:

| Endpoint Pattern | Max Size |
|-----------------|----------|
| `/v1/chat` | 1 MB |
| `/v1/upload`, `/v1/knowledge` | 50 MB |
| All other endpoints | 5 MB |

### Authentication

- **Fail-Closed JWT Authentication (`hbllm.serving.auth`):** `JWTAuthMiddleware` requires valid `Bearer` tokens containing `tenant_id` (and `exp` in production). Unauthenticated fallback is disabled by default and requires explicit `HBLLM_UNSAFE_DEV_AUTH=1` outside production. Production deployments (`HBLLM_ENV=production`) refuse to boot without `HBLLM_JWT_SECRET`.
- **API Key Manager (`hbllm.serving.security`):** SHA-256 hashed API keys with per-key scoping and tenant resolution.

### CORS Hardening

`validate_cors_config()` blocks wildcard CORS (`*`) in production environments, preventing cross-origin credential theft.

### Auth Rate Limiting

`AuthRateLimiter` uses per-IP sliding windows to prevent brute-force attacks on authentication endpoints (default: 5 attempts per 15 minutes per IP).

### Password Security

PBKDF2-SHA256 with 100,000 iterations and 16-byte random salts for admin password storage.

## 5. Audit Logging (`hbllm.security.audit_trail`)

An append-only, SOC2/GDPR-compliant, cryptographically hash-chained audit ledger captures every security-sensitive operation and AI action with tamper-evident integrity:

```python
from hbllm.security.audit_trail import AuditAction, AuditSeverity, AuditTrail

audit = AuditTrail(db_path="data/audit_trail.db")

audit.log(
    action=AuditAction.AUTH_FAILED,
    tenant_id="acme",
    user_id="user-123",
    device_id="edge-01",
    severity=AuditSeverity.WARNING,
    ip_address="192.168.1.100",
    details={"reason": "invalid_key"},
)
```

### Tracked Events

| Category | Events |
|----------|--------|
| **Auth** | Login, failed login, logout, token refresh, key generated/revoked |
| **WebSocket** | Connect, disconnect, capability registration |
| **Tenant** | Created, updated, deactivated, data purged |
| **Data** | Accessed, created, updated, deleted, exported |
| **Policy** | Created, updated, deleted |
| **Chat** | Message, conversation created/deleted |
| **Tools** | Executed, failed |
| **Admin** | Config changed, admin actions |
| **Webhooks** | Registered, delivered, failed |

### Compliance Features

- **Query by tenant/user/action/severity/time range** — indexed for fast lookups
- **Export JSON** — full audit trail for a tenant (GDPR data portability)
- **Purge old entries** — configurable retention period (default: 365 days)
- **Failed login tracking** — `failed_logins(hours=24)` for security alerting

## 6. PII Redactor (`hbllm.security.pii_redactor`)

Automatic detection and redaction of personally identifiable information in all inputs and outputs.

### Supported PII Categories

| Category | Detection Method | Redaction |
|----------|-----------------|-----------|
| **Email addresses** | Regex | `[EMAIL_REDACTED]` |
| **Phone numbers** | Regex + format normalization | `[PHONE_REDACTED]` |
| **Credit card numbers** | Luhn validation + regex | `[CC_REDACTED]` |
| **Social Security Numbers** | Regex | `[SSN_REDACTED]` |
| **IP addresses** | Regex | `[IP_REDACTED]` |
| **Physical addresses** | Pattern matching | `[ADDRESS_REDACTED]` |
| **Names** | NER (when available) / pattern | `[NAME_REDACTED]` |

### Usage

```python
from hbllm.security.pii_redactor import PIIRedactor

redactor = PIIRedactor()
clean = redactor.redact("Contact john@example.com or call 555-0123")
# "Contact [EMAIL_REDACTED] or call [PHONE_REDACTED]"

# Check if text contains PII without redacting
has_pii = redactor.contains_pii("My SSN is 123-45-6789")
# True
```

### Integration Points

- **Pre-processing** — Applied to all user inputs before they reach the cognitive pipeline.
- **Post-processing** — Applied to all outputs before delivery to the user.
- **Memory storage** — Applied before persisting to `TieredWorkspace` or `SQLiteSpanStore`.
- **Audit logging** — PII is redacted in audit trail entries.

## 7. Voice Authentication (`hbllm.security.voice_auth`)

Speaker verification for voice-activated commands using embedding similarity.

### Authentication Flow

```mermaid
sequenceDiagram
    participant U as User (Voice)
    participant VA as VoiceAuth
    participant EM as Embedding Model
    participant DB as Speaker DB

    U->>VA: Speak command
    VA->>EM: Extract voice embedding
    EM-->>VA: 256-dim embedding vector
    VA->>DB: Compare against enrolled speakers
    DB-->>VA: Similarity scores
    alt Similarity > threshold
        VA-->>U: ✅ Authenticated (speaker_id)
    else Below threshold
        VA-->>U: ❌ Rejected (unknown speaker)
    end
```

### Enrollment & Verification

```python
from hbllm.security.voice_auth import VoiceAuthenticator

auth = VoiceAuthenticator(threshold=0.85)

# Enroll a speaker (requires 3+ samples)
auth.enroll("user_01", audio_samples=[sample1, sample2, sample3])

# Verify identity
result = auth.verify(audio_clip)
# {"authenticated": True, "speaker_id": "user_01", "confidence": 0.92}
```

### Security Features

- **Replay detection** — Rejects previously-seen audio segments.
- **Liveness detection** — Optional integration with liveness detection models.
- **Configurable threshold** — Per-tenant sensitivity settings (default: 0.85).
- **Multi-speaker enrollment** — Supports multiple authorized speakers per tenant.

## 8. Encryption at Rest (`hbllm.security.encryption`)

Field-level encryption for sensitive tenant data using symmetric encryption with HMAC-SHA256 authentication:

```python
from hbllm.security.encryption import EncryptionVault

vault = EncryptionVault.from_key_file("data/encryption.key")
encrypted = vault.encrypt("sensitive-api-key")
original = vault.decrypt(encrypted)
```

- **Key derivation**: PBKDF2-SHA256 (100k iterations) from password, or random 32-byte key
- **Key rotation**: `vault.rotate_key()` creates a new vault with a fresh key
- **Key fingerprinting**: `vault.key_fingerprint` for safe logging (first 12 chars of SHA-256)
- **Dict encryption**: `vault.encrypt_dict()` / `vault.decrypt_dict()` for structured data

## 9. Policy Engine

- **Constitutional AI layer** intercepting all outputs. Responses are evaluated against safety policies (`DENY`, `TRANSFORM`, `SCOPE`) before delivery.
- Per-tenant policy scoping with configurable `BLOCK`, `WARN`, `APPEND`, `PREPEND`, `REPLACE`, `RESTRICT` actions.

> 📖 **[Full Policy Engine Reference →](api/governance.md)**

## 10. Configuration Reference

Configure security settings in your YAML config (see `hbllm.yaml.example`) under `security:` or via `HBLLM_*` environment variables:

```yaml
security:
  tenant_guard_mode: WARN     # OFF | WARN | STRICT
  isolation_level: TENANT     # TENANT | USER | DEVICE
  audit_enabled: true
  audit_db_path: data/audit.db
  rate_limiting_enabled: true
  rate_limit_rpm: 60
  encryption_enabled: false
  encryption_key_file: data/encryption.key
```

---
*For reporting vulnerabilities, please do not open a public issue. Email our security team directly.*
