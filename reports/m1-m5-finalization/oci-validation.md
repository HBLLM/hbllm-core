# Standalone Pure-Rust OCI Image Validation (`PHASE 1`)

- **Target file:** `deploy/rust-standalone/Dockerfile.native`
- **Build dependency fix:** `rust/perception/Cargo.toml` + pruned `Cargo.lock` (`-612` lines)
- **Status:** **`BLOCKED_NO_DOCKER_LOCAL`** (`docker` binary is not installed in this environment; build & runtime smoke must execute in hosted CI job `docker-native-smoke` or a Docker-capable host)

## 1. OpenSSL / TLS Dependency Root Cause & Fix

Before this fix, `rustup run stable cargo tree --locked -i native-tls -p hbllm_node --no-default-features` traced:

```text
native-tls v0.2.18
`-- ureq v3.3.0
    [build-dependencies]
    `-- ort-sys v2.0.0-rc.12
        `-- ort v2.0.0-rc.12
            `-- hbllm_perception_rs v0.1.0
                `-- hbllm_hcir_cognition v0.1.0
                    `-- hbllm_node v0.1.0
```

- On Linux (`rust:1.90-slim-bookworm`), `native-tls` pulls `openssl-sys` (requiring `pkg-config` + `libssl-dev`). On macOS it uses `security-framework`, which masked the failure locally.
- **Root cause:** `rust/perception/Cargo.toml` specified `ort = { version = "2.0.0-rc.9", features = ["load-dynamic", "ndarray"] }` without `default-features = false`, enabling `download-binaries` (`dep:ureq`) and `tls-native`.
- **Fix applied:** Changed `ort` to `default-features = false, features = ["std", "api-24", "load-dynamic", "ndarray"]`. Because `load-dynamic` enables `ort-sys/disable-linking` (loading `libonnxruntime` dynamically only if a model is opened at runtime), **neither OpenSSL nor Rustls nor build-time network downloads are required**.
- **Verification after fix:**
  - `rustup run stable cargo tree --locked -i openssl-sys -p hbllm_node --no-default-features` → not in dependency graph
  - `rustup run stable cargo tree --locked -i native-tls -p hbllm_node --no-default-features` → not in dependency graph
  - `rustup run stable cargo tree --locked -i ureq -p hbllm_node --no-default-features` → not in dependency graph
  - `grep -E '^name = "(openssl-sys|native-tls|ureq)"' Cargo.lock` → **0 matches** (`Cargo.lock`: `612` deletions, `0` insertions)
  - `rustup run stable cargo check -p hbllm_perception_rs --no-default-features` → exit `0`
  - All `Cargo.lock` crate MSRVs verified `<= 1.90.0` (`redb 5.0.1`, `roaring 0.12.0`); `Dockerfile.native` builder uses `rust:1.90-slim-bookworm`.

## 2. Static `Dockerfile.native` Audit

| Requirement | Implementation | Verified Locally? |
| :--- | :--- | :--- |
| Builder MSRV (`>= 1.90`) | `FROM rust:1.90-slim-bookworm AS builder` | Static + `Cargo.lock` MSRV scan OK |
| Zero OpenSSL/libssl-dev needed | Removed `download-binaries`/`tls-native`/`ureq` from `ort` | `cargo tree` + `Cargo.lock` verified |
| Zero Python / PyO3 / NumPy | `--no-default-features` across `hbllm_node`, `hbllm_hcir_codec`, `hbllm_hcir_kernel` | `cargo tree` verified (`0` matches); runtime image scan pending Docker |
| Non-root user | `useradd --system --uid 10001 --create-home hbllm` + `USER hbllm` | Static OK; container runtime check pending Docker |
| Persistent writable data dir | `mkdir -p /var/lib/hbllm && chown hbllm:hbllm /var/lib/hbllm` | Static OK; container runtime check pending Docker |
| Real HTTP health check | `HEALTHCHECK ... CMD ["/usr/local/bin/hbllm-node", "health-probe", "127.0.0.1:8080"]` (stdlib TCP `GET /health` checking HTTP `200`) | Verified live on host (`hbllm-node serve 127.0.0.1:18923` + `health-probe` → `HTTP/1.1 200 OK`, exit `0`); container runtime check pending Docker |
| Readiness / native manifest / shutdown / recovery | Verified in `m5_production_runtime_and_security` (`2/2`) + `otool -L` (`libiconv.2.dylib`, `libSystem.B.dylib` only) | Container execution pending Docker |

## 3. Required External Validation Commands

Run in hosted CI (`.github/workflows/ci.yml` `docker-native-smoke`) or a Docker-equipped host:

```bash
docker build -f deploy/rust-standalone/Dockerfile.native -t hbllm-node-native:test .
docker run --rm --entrypoint sh hbllm-node-native:test -c '
  ! command -v python && ! command -v python3
  ! find /usr/local/lib /usr/lib /lib -iname "*libpython*" 2>/dev/null | grep -q .
  ! find /usr/local \( -iname "*pyo3*" -o -iname "*numpy*" \) 2>/dev/null | grep -q .
  ldd /usr/local/bin/hbllm-node | (! grep -i python)
  id -u | grep -qx 10001
  test -w /var/lib/hbllm
'
```
