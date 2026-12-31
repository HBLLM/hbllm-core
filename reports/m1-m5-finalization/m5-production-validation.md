# M5 — Runtime, Security & Production Infrastructure Validation (`PHASE 7`)

- **Milestone Decision:** **`NOT_CLOSED`**
- **Blocking Items:** `M5-02` (`0/103` owner-signed approvals on retired routes), `M5-03` (live external ICE/TURN WebRTC & authorized live HTTP fetch remain `unavailable_provider` / offline-fixture only), `M5-04` (`docker` absent locally), `M5-05` (hosted Linux `ext4` CI pending push & GitHub auth).

## 1. Runtime Infrastructure Audit

| Area | Rust Owner | Status | Notes |
| :--- | :--- | :--- | :--- |
| HTTP server & routing (`211` catalog) | `hbllm_node::server`, `entrypoints.rs` | PASS_LOCAL | Malformed `Content-Length` rejected with `400`; `16 MiB` body cap |
| Authentication & live revocation | `hbllm_node::auth` | PASS_LOCAL | Keyed BLAKE3 / HMAC-SHA256 `ct_eq`, monotonic principal epochs, additive revocation merge, commit-lock revalidation |
| Authorization & tenant isolation | `ScopedWorkspacePort`, `Host` | PASS_LOCAL | Triple-key `(tenant_id, workspace_id, principal_id)` snapshot hash path |
| Plugins & MCP integration | `plugins.rs`, `mcp_handler.rs` | PASS_LOCAL | Verified in `delegation_reward_plugins`, `delegate_network_ws_mcp` |
| SSE streaming & WebSocket (RFC 6455) | `server.rs`, `hcir_handlers.rs` | PASS_LOCAL | `dialogue_and_incremental_sse`, `dialogue_stream_failpoints`, `delegate_network_ws_mcp` |
| Large I/O & document codecs | `large_io.rs`, `doc_extract.rs` | PASS_LOCAL | FlateDecode PDF + bounded ZIP/DOCX/XLSX/EPUB (`flate2 1.1.9`, bomb/CRC/traversal negatives) |
| Federation & delegation | `network.rs`, `state_persist.rs` | PASS_LOCAL | Hop-by-hop scope narrowing, CSPRNG worker lease claims |
| Native manifest, health, readiness, `health-probe` | `server.rs`, `main.rs` | PASS_LOCAL | Added real TCP HTTP `GET /health` `health-probe` subcommand |
| Persistent storage & restart recovery | `state_persist.rs`, `hbllm_hcir_kernel::store` | PASS_LOCAL (APFS) | `2,000`-episode `single_mut_commit=7.30s` debug (`CLOS-015` perf open) |
| Graceful shutdown | `server.rs` | IMPLEMENTED_NOT_STRESS_TESTED | Container signal/graceful-stop test pending Docker / Linux CI |

## 2. External Connectivity (Honest Gap Disclosure)

- **Live two-peer WebRTC / ICE negotiation / TURN relay:** Loopback signaling state machine verified (`delegate_network_ws_mcp.rs`); external ICE/TURN explicitly returns HTTP **`501 unavailable_provider`** (`hcir_handlers.rs:2245`). **NOT production-ready** for WAN WebRTC.
- **Authorized live HTTP web fetch:** Offline-fixture / interface tested only; live outbound fetch requires deployment egress allowlist & policy sign-off.

## 3. Security Test Coverage

| Threat | Test Evidence | Result |
| :--- | :--- | :--- |
| Auth bypass / forged grant | `VerifiedGrant` `compile_fail` doctest, `multimodal_ingress_and_auth` | PASS_LOCAL |
| Unauthorized capability use | `scoped_capability_isolation`, `learning_lifecycle_and_security` (`device.unlock`/`motor.execute`/`system.exec`/`fs.write`/`plugin.load` -> `403`) | PASS_LOCAL |
| Cross-tenant access | `learning_lifecycle_and_security`, `collection_atomic_publication` | PASS_LOCAL |
| Path traversal & symlinks | `language_pack::tests` (leaf + parent symlink, traversal, manifest mutation, oversize, exact bytes, concurrent `clear_cache()` epoch) | PASS_LOCAL |
| Malformed requests & bounds | `server.rs` `Content-Length 400`, `16 MiB` limit, YAML anchors/aliases/tags/tabs rejected, `learning_api` all-slot/empty-literal `400` | PASS_LOCAL |
| Resource exhaustion | `MAX_EXPERIENCE_EPISODES`, `MAX_MATCH_STEPS`, `MAX_YAML_DEPTH/NODES/BYTES`, `MAX_PACK_FILE_BYTES`, `64`-session LRU | PASS_LOCAL |
| Replay attacks | `capability_idem`, `DurableReceiptInbox`, `evicted_idem_digests`, `replay_and_sleep_consolidation` | PASS_LOCAL |
| Live token revocation | `auth.rs` monotonic epochs + commit-lock test in `learning_lifecycle_and_security` | PASS_LOCAL |
| Plugin / construction privilege escalation | `validate_target_capability` declarative allowlist (`action.*`, `dialogue.*`, `massive.*`, `concept:*`); `code.python_ast` fails closed `403` | PASS_LOCAL |
