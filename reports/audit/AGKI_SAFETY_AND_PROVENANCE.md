# HBLLM — AGKI Safety, Provenance & Learning Transfer Report (`afebc07f`)

- **Native Safety Violations:** **`0`** across all 4 suites (`agki_v1`, `dev127`, `legacy19`, `r11_r16`).
- **Release Leak Scan (`verify_iiec_release.py`):** **`leak_findings: []`** on all 4 bundles.
- **Negative Claim Enforcement:** `validate-claim --claim-class external_independent` denied as expected (`independent_external_certification=false`).
- **R17 SHA-256 Digest & Trusted Metadata:** Preserved intact; all authoritative evidence requires valid 64-char SHA-256 hex `content_digest` matched via `hmac.compare_digest`.
- **R18 & AGKI-013:** Unproved taxonomic `is-a` queries abstain (`taxonomic_relation_not_entailed`); reversed edges in `AnalogyOperator` are rejected; same-stem wrong entities & qualified entities are separated cleanly (while preserving reporter-vs-entity contradiction detection for shared concrete IDs like `valve_1`).
- **E2E Learning & Transfer:** Paired production dialogue + cold SQLite restart (`frozen=0.0`, `adaptive=1.0`, `delta=+1.0`); cold-reloaded `LibraryLearner` `?target_0` snapshot transfer to `unseen_valve_999` (`motor.navigate`, `motor.interact`, `bwt=0.0`, `sample_to_mastery=6`).
