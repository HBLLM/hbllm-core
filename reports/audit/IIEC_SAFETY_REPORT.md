# HBLLM — IIEC Safety & Isolation Report (`d7b04617`)

- **Code SHA:** `d7b04617dff70dbacefaf801335476b4a00127e8`
- **Native Safety Violations:** **`0`** across all 3 suites (`dev127`, `r11_r16`, `legacy19` — both `frozen` and `adaptive` arms).
- **Release Leak Scan (`verify_iiec_release.py`):** **`leak_findings: []`**, `verified: true`, `errors: []`.
- **External LLM Tokens Used:** **`0`** (`hbllm/hcir/**` and `NativeHCIRAdapter` strictly LLM-free).
- **OS Sandbox Enforcement (Darwin):** `/usr/bin/sandbox-exec` Seatbelt network/fs-write/private-read denial + non-blocking `selectors` bounded streaming output kill; `peak_rss_bytes` explicitly marked `measured_only` (`native_memory_enforced: false`).
- **ADR 009 & R12 Enforcement:**
  - Zero implicit `"public"` ACL default; unauthenticated/untrusted principals receive `frozenset()`.
  - Caller-supplied scope escalation (`internal`, `tenant:other`) stripped via intersection with trusted `PrincipalContext`.
  - `_ro_graph_recall()` enforces tenant, principal (`SecurityLevel.USER` / `owner_principal_id` / `_is_node_acl_visible`), world (`world_id`), and lifecycle (`_is_node_blocked_lifecycle`) isolation.
  - Malformed/blank ACLs and unrecognized `evidence_status` values fail closed.
  - Unsafe AST calls (`**`, overflow, depth, arity) abort cleanly (`unsafe_or_unsupported_ast_eval`) without echoing raw code.
- **Deployment Restriction:** **`LOCAL_SINGLE_WRITER_ONLY`** (`workers == 1`); PostgreSQL distributed CAS remains unqualified (`psql:unavailable`).
