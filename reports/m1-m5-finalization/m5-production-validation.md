# M5 — Runtime, Security & Production Infrastructure Validation (`PHASE 7`)

- **Milestone Decision:** **`NOT_CLOSED`**
- **Blocking Items:** `M5-02` (`0/103` owner-signed approvals on retired routes), `M5-03` (live external ICE/TURN WebRTC & authorized live HTTP fetch remain `unavailable_provider` / offline-fixture only), `M5-04` (`docker` absent locally), `M5-05` (hosted Linux `ext4` CI pending push & GitHub auth).

## 1. Runtime Infrastructure Audit

| Area | Rust Owner | Status | Notes |
| :--- | :--- | :--- | :--- |
| HTTP server & routing (`211` catalog) | `hbllm_node::server`, `entrypoints.rs` | PASS_LOCAL | `15s` read/write timeouts, `414` URI limit (`8 KiB`), `431` header line/count limits (`16 KiB` / `128`), `400` malformed & conflicting duplicate `Content-Length`, `400` dot-dot/`%2e%2e` traversal, `501` `Transfer-Encoding`, `413` `16 MiB` body cap (`502080a3`) |
| Authentication & live revocation | `hbllm_node::auth` | PASS_LOCAL | Keyed BLAKE3 / HMAC-SHA256 `ct_eq`, monotonic principal epochs, additive revocation merge, commit-lock revalidation |
| Authorization & tenant isolation | `ScopedWorkspacePort`, `Host` | PASS_LOCAL | Triple-key `(tenant_id, workspace_id, principal_id)` snapshot hash path + injective tenant/workspace WebRTC signaling scoping |
| Plugins & MCP integration | `plugins.rs`, `mcp_handler.rs` | PASS_LOCAL | Verified in `delegation_reward_plugins`, `delegate_network_ws_mcp` |
| SSE streaming & WebSocket (RFC 6455) | `server.rs`, `hcir_handlers.rs` | PASS_LOCAL | `dialogue_and_incremental_sse`, `dialogue_stream_failpoints`, `delegate_network_ws_mcp` |
| Large I/O & document codecs | `large_io.rs`, `doc_extract.rs` | PASS_LOCAL | FlateDecode PDF + bounded ZIP/DOCX/XLSX/EPUB (`flate2 1.1.9`, bomb/CRC/traversal negatives) |
| Federation & delegation | `network.rs`, `state_persist.rs` | PASS_LOCAL | Hop-by-hop scope narrowing, CSPRNG worker lease claims, `MAX_SIGNALING_SESSIONS = 1024` ceiling with `Closed` eviction (`429`) |
| Native manifest, health, readiness, `health-probe` | `server.rs`, `main.rs` | PASS_LOCAL | Live OS-process `hbllm-node serve` + `health-probe` (`HTTP/1.1 200 OK`, exit `0`), `/ready` `200`, `/v1/native-manifest` `200`, `otool -L` clean (`libiconv.2.dylib`, `libSystem.B.dylib` only) |
| Persistent storage & restart recovery | `state_persist.rs`, `hbllm_hcir_kernel::store`, `hbllm_hcir_graph` | PASS_LOCAL (APFS) | `a01ce22b` (`CLOS-015`): `ingest_4x500` `16.2–17.8s → 5.39s` debug / `4.76s` release; `single_mut_commit` `7.05–7.30s → 2.52s` debug / `1.05s` release (APFS `fsync` floor); `snap` `4.67 MB → 3.36 MB`; `cold_reopen` `327.9 ms` release; `124/124` kernel + `19/19` node failpoints |
| Graceful shutdown | `server.rs` | PASS_LOCAL_NON_CONTAINER | `NodeServer::shutdown()` + restart persistence verified in `m5_production_runtime_and_security` (`2/2`); container signal test pending Docker / Linux CI |

## 2. External Connectivity (Honest Gap Disclosure)

- **Live two-peer WebRTC / ICE negotiation / TURN relay:** Loopback signaling state machine verified with cross-tenant isolation & `MAX_SIGNALING_SESSIONS = 1024` ceiling (`m5_production_runtime_and_security` `2/2`, `delegate_network_ws_mcp.rs`); external ICE/TURN explicitly returns HTTP **`501 unavailable_provider`** (`hcir_handlers.rs`). **NOT production-ready** for WAN WebRTC.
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
