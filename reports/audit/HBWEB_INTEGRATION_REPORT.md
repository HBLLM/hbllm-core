# HBLLM × Agentic Web Integration Audit & Remediation Report

- **Date:** 2026-12-20
- **Branch:** `feat/adli-autonomous-developmental-learning`
- **Base ADLI SHA:** `d416723d288da4a567008454d21efd0727d7ebcf`
- **Prior Serving Hardening SHAs:** `671a5c00`, `6888aa1d`
- **Final Closure Code SHA:** `d50ac776de30121da960b922eb26b095c464678e` (`d50ac776`)
- **Latest Verification at `d50ac776`:** `test_hbweb_integration_boundary.py` + `test_adli_final_closure_f01_f05.py` + ADLI/NCIO/security/architecture batch **`102/102`** passing (incl. `test_f04` direct cancellation rerun `1/1`), `test_studio_learning_endpoints.py` **`6/6`**, MyPy (`Success: no issues found in 1187 source files`), Ruff ✓, Ruff format ✓, Bandit ✓.
- **Closure Upgrades in `d50ac776` (`ADLI-F01`–`ADLI-F05`):** Removed `except TypeError:` unrestricted fallback (fail closed if `read_only` missing); added real `read_only`/`deadline_mono`/`max_steps`/`cancel_event` to `DialogueService` & `CognitiveSystemRegistry` with `content_hash()` pre/post checks across all 3 tiers; enforced authenticated `site_scope`, `actor_ref`, verified delegation (`delegated_actor_refs` / `DelegationGrant`), and `principal_id`/`actor_ref` idempotency cache isolation; added server-side `TrustedCapabilityDefinition` registry + strict supported JSON Schema validator rejecting malformed schemas & unsupported keywords; separated `python_alloc_peak_kb` from `native_memory_enforced: false` and enforced `max_output_bytes >= 512` on every response path (incl. cached replays); replaced `candidates[-1]` with order-independent provenance/scope/expiry/identity-validated grounding returning `needs_review` on ambiguity or contradiction.
- **Scope Note:** Only `HBLLM/core` is present in this workspace. The external Agentic Web SaaS repository (`Intelligence.php`, Mapping Studio, billing, connectors, public MCP/A2A gateway) is **not** in this workspace and is **explicitly marked external / untouched**.

## HBWEB-001..014 Status Matrix

| ID | Priority | HBLLM-Side Status | Resolution / Evidence |
| :--- | :--- | :--- | :--- |
| `HBWEB-001` | P0 | **FIXED_HBLLM_SIDE** | Versioned `POST /v1/tasks/propose` (`contract_version="1.0"`, strict `extra="forbid"`, JWT-derived tenant/site/actor, durable SQLite `TaskIdempotencyStore` with `principal_id`/`actor_ref` ownership, `409` on payload conflict, `403` on cross-actor/principal replay) at `d50ac776`. SaaS adapter remains external. |
| `HBWEB-002` | P0 | **FIXED_HBLLM_SIDE** | Strictly proposal-only: fails closed if `read_only` pathway unavailable (zero fallback), verifies `content_hash()` isolation across `working_state`, `brain`, `persistent` even on exceptions, always returns `side_effects_executed=False` and `external_model_tokens=0`. |
| `HBWEB-003` | P0 | **VERIFIED_FIXED** | `_normalize_confidence()` in `hbllm/serving/api.py` and `_safe_confidence()` in `tasks.py` preserve genuine `0.0` and map missing/non-finite/out-of-range to `None`; `ChatResponse.confidence` is `float | None = None`. |
| `HBWEB-004` | P0 | **FIXED_HBLLM_SIDE** | Tenant, `site_scope`, `actor_ref`, and verified delegation strictly bound to verified auth claims (`401`/`403` on missing/forged/undelegated); conversation ownership & idempotency cache scoped by `(tenant_id, site_scope, principal_id, actor_ref)`. Multi-process PostgreSQL SaaS identity tests remain external. |
| `HBWEB-005` | P0 | **VERIFIED_FIXED** | `_node_visible_to_tenant()` in `hbllm/serving/routes/memory.py` blocks arbitrary `tenant_id="default"` cross-tenant visibility; only exact tenant match or explicit `("system", "public")` security levels are shared. |
| `HBWEB-006` | P0 | **EXTERNAL_SAAS_OWNED** | HBLLM only proposes trusted allowed capabilities; commercial pricing, immutable offer digests, approvals, and connector execution remain strictly in SaaS platform. |
| `HBWEB-007` | P0 | **VERIFIED_FIXED** | Default `use_transducer=False` in `LargeIOQueryRequest`, `LargeIOService.query_document()`, and `LargeIOService.process_large_turn()`. |
| `HBWEB-008` | P0 | **VERIFIED_FIXED** | Strict `isinstance(raw_principal, PrincipalContext)` check in `hbllm/serving/mcp_server.py`; forged dicts/strings/objects raise `PermissionError`. Public MCP/A2A gateway remains SaaS-owned. |
| `HBWEB-009` | P1 | **PARTIAL_EXTERNAL** | Wall/step/cancel propagation, `python_alloc_peak_kb` telemetry (`native_memory_enforced: false`), and `max_output_bytes >= 512` enforced on every path; container/cgroup/100-site load & PostgreSQL pooling require deployment environment. |
| `HBWEB-010` | P1 | **EXTERNAL_EVAL_PENDING** | Domain-agnostic core preserved; 300-task commercial RFQ held-out evaluation requires independently authored SaaS corpus. |
| `HBWEB-011` | P1 | **EXTERNAL_SAAS_OWNED** | Mapping Studio & vendor schemas belong strictly in SaaS platform. |
| `HBWEB-012` | P1 | **FIXED_HBLLM_SIDE** | `POST /v1/tasks/propose` filters to `visibility == "buyer_visible"`, validates provenance/scope/expiry/identity uniqueness, and returns order-independent `needs_review` on ambiguity or contradiction. |
| `HBWEB-013` | P1 | **EXTERNAL_SAAS_OWNED** | Billing entitlements, margins, and SaaS metering belong in platform; HBLLM reports `wall_ms`, actual `steps`, `python_alloc_peak_kb`, `native_memory_enforced=false`, and `external_model_tokens=0`. |
| `HBWEB-014` | P2 | **DEFERRED** | Ongoing Rust-first migration & public agent network deferred post-MVP per CRASP. |
