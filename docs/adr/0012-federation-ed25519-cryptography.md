# ADR 0012: Federation Asymmetric Signing (Ed25519) vs. Symmetric Keyed BLAKE3 MAC

- **Status:** Proposed (Decision Pending Dependency Approval)
- **Date:** 2027-01-01
- **Scope:** `rust/hcir_node/src/federation_security.rs`, `Cargo.toml`, `Cargo.lock`

## Context

The pure-Rust federation mailbox (`FederatedMailbox`) currently authenticates envelopes with `EnvelopeMacCipher`, which uses symmetric keyed **BLAKE3 MAC** (`blake3::keyed_hash`) verified with constant-time equality (`auth::ct_eq`), canonical JSON payload serialization, bidirectional timestamp freshness, recipient binding, and bounded replay ledger tracking (`ReplayLedger`).

Symmetric MAC guarantees integrity and peer authentication **only when two peers share a confidential secret key** and does **not** provide non-repudiation or asymmetric public-key verification (unlike Python's optional `cryptography` Ed25519 `EnvelopeCipher`).

At Wave 8 baseline (`caa1f428`), neither `Cargo.lock` nor the local Cargo cache contains `ed25519-dalek`, `curve25519-dalek`, `ring`, or equivalent audited Ed25519 crates. Per project rules, unapproved Cargo dependencies must not be introduced silently, and hand-rolled elliptic-curve cryptography is strictly forbidden in production code.

## Decision

1. Keep `EnvelopeMacCipher` strictly labeled as **symmetric keyed BLAKE3 MAC** (never describe it as public-key signing).
2. Expose the pluggable `EnvelopeAlgorithm` (`Blake3KeyedMac`, `Ed25519External`) and `EnvelopeSignatureVerifier` trait boundary inside `rust/hcir_node/src/federation_security.rs`.
3. Propose adding an audited Ed25519 implementation (e.g., `ed25519-dalek` with `std`/`zeroize` features, zero `unsafe` in HBLLM crates) under a separate dependency-approval change once maintainers authorize `Cargo.toml` / `Cargo.lock` expansion and offline vendor caching.
4. Require explicit algorithm pinning (reject algorithm downgrade from `Ed25519External` to `Blake3KeyedMac` once asymmetric keys are provisioned for a peer).

## Consequences

- **Positive:** Zero unreviewed hand-rolled crypto; zero unauthorized dependencies; immediate drop-in upgrade path once ADR 0012 is accepted.
- **Negative:** `hbllm/network/federation/cipher.py` remains classified `RUST_PARTIAL` until asymmetric Ed25519 verification passes cross-implementation test vectors.
- **Security Note:** Deployments using `EnvelopeMacCipher` must terminate TLS/mTLS at the transport layer and provision distinct random 32-byte per-peer keys with periodic rotation.
