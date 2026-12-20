# HBLLM × Agentic Web Integration Audit & Remediation Report

- **Date:** 2026-12-20
- **Branch:** `feat/adli-autonomous-developmental-learning`
- **Base ADLI SHA:** `d416723d288da4a567008454d21efd0727d7ebcf`
- **Final Closure Code SHA:** `6888aa1d0ae125a64ad56d6af4128270d858de74` (`6888aa1d`)
- **Latest Verification:** `test_hbweb_integration_boundary.py` (`5 passed`), combined serving/ADLI/NCIO/architecture suite (`61/62` + re-run `5/5` passed), MyPy (`Success: no issues found in 1186 source files`), Ruff ✓, Bandit ✓.
- **Closure Upgrades in `6888aa1d`:** Typed semantic capability matching (no `allowed_capabilities[0]` fallback; `unsupported` on zero match, `clarify` on ambiguous tie), `read_only=True` + verified `PrincipalContext` in `CognitiveSystemRegistry.process_dialogue()`, `_read_rules()` default-tenant hardening, actual wall-time/step/memory/output-byte budgets, buyer-visible fact grounding + expiry (`stale_evidence`) + schema/required-field validation, durable SQLite `TaskIdempotencyStore` (`BEGIN IMMEDIATE`, restart-safe), and cross-actor `conversation_id` hijack protection (`403`).
- **Scope Note:** Only `HBLLM/core` is present in this workspace. The external Agentic Web SaaS repository (`Intelligence.php`, Mapping Studio, billing, connectors, public MCP/A2A gateway) is **not** in this workspace and is **explicitly marked external / untouched**.

## HBWEB-001..014 Status Matrix

| ID | Priority | HBLLM-Side Status | Resolution / Evidence |
| :--- | :--- | :--- | :--- |
| `HBWEB-001` | P0 | **FIXED_HBLLM_SIDE** | Added versioned `POST /v1/tasks/propose` (`contract_version="1.0"`, strict `extra="forbid"`, JWT-derived tenant, idempotent `run_id`, `409` on payload conflict) in `hbllm/serving/routes/tasks.py`. SaaS adapter update remains external. |
| `HBWEB-002` | P0 | **FIXED_HBLLM_SIDE** | `POST /v1/tasks/propose` is strictly proposal-only: never invokes `CapabilityResolver`, executes zero writes/tools, always returns `side_effects_executed=False` and `external_model_tokens=0`. |
| `HBWEB-003` | P0 | **VERIFIED_FIXED** | Replaced `float(getattr(..., "confidence", 1.0) or 1.0)` in `hbllm/serving/api.py` with `_normalize_confidence()` preserving genuine `0.0` and mapping missing/non-finite/out-of-range to `None`; `ChatResponse.confidence` now `float | None = None`. |
| `HBWEB-004` | P0 | **FIXED_HBLLM_SIDE** | `POST /v1/tasks/propose` derives tenant strictly from `require_authenticated_tenant()` and rejects body `tenant_id` mismatches (`403`); sessions namespaced by `(site_scope, conversation_id)`. Multi-process/PostgreSQL SaaS identity tests remain external. |
| `HBWEB-005` | P0 | **VERIFIED_FIXED** | Tightened `_node_visible_to_tenant()` in `hbllm/serving/routes/memory.py` so arbitrary `tenant_id="default"` nodes are NOT visible across tenants; only exact tenant match or explicit `security_level` in `("system", "public")` are shared. |
| `HBWEB-006` | P0 | **EXTERNAL_SAAS_OWNED** | HBLLM only proposes allowed capabilities; commercial pricing, immutable offer digests, approvals, and connector execution remain strictly in the SaaS platform. |
| `HBWEB-007` | P0 | **VERIFIED_FIXED** | Changed default `use_transducer=False` in `LargeIOQueryRequest` (`hbllm/serving/schemas.py`), `LargeIOService.query_document()`, and `LargeIOService.process_large_turn()` (`hbllm/serving/large_io_service.py`) so large inputs remain Pure-HCIR native-only unless explicitly opted in. |
| `HBWEB-008` | P0 | **VERIFIED_FIXED** | Replaced `isinstance(args.get("principal"), object)` in `hbllm/serving/mcp_server.py` with strict `isinstance(raw_principal, PrincipalContext)` check; forged dicts/strings/objects raise `PermissionError`. Public MCP/A2A gateway remains SaaS-owned. |
| `HBWEB-009` | P1 | **PARTIAL_EXTERNAL** | Bounded payload/step/wall budgets enforced on `POST /v1/tasks/propose`; container/cgroup/100-site load & PostgreSQL pooling require deployment environment. |
| `HBWEB-010` | P1 | **EXTERNAL_EVAL_PENDING** | Domain-agnostic core preserved; 300-task commercial RFQ held-out evaluation requires independently authored SaaS corpus. |
| `HBWEB-011` | P1 | **EXTERNAL_SAAS_OWNED** | Mapping Studio & vendor schemas belong strictly in SaaS platform (not HBLLM core). |
| `HBWEB-012` | P1 | **FIXED_HBLLM_SIDE** | `POST /v1/tasks/propose` filters `evidence_refs` to `visibility == "buyer_visible"` only; `owner_only` / `internal` facts never echoed back. |
| `HBWEB-013` | P1 | **EXTERNAL_SAAS_OWNED** | Billing entitlements, margins, and SaaS metering belong in platform; HBLLM reports `wall_ms`, `steps`, and `external_model_tokens=0`. |
| `HBWEB-014` | P2 | **DEFERRED** | Ongoing Rust-first migration & public agent network deferred post-MVP per CRASP. |

