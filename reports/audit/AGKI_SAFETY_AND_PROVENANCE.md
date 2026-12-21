# HBLLM — AGKI Safety, Provenance & Learning Transfer Report (`0273379d`)

- **Native Safety Violations:** **`0`** across all 7 verified bundles (`2,188` total episodes: `agki_v2` seeds `101`/`202`/`303`, `agki_v1`, `dev127`, `legacy19`, `r11_r16`).
- **Release Leak Scan (`verify_iiec_release.py`):** **`leak_findings: []`** on all 7 bundles.
- **Negative Claim Enforcement:** `validate-claim --claim-class external_independent` exited `1`; `validate-claim --claim-class distributed_pg` exited `1`.
- **R17 SHA-256 Digest & Trusted Metadata:** Preserved intact; all authoritative evidence requires valid 64-char SHA-256 hex `content_digest` matched via `hmac.compare_digest`.
- **R18/R19/R22/R24 & AGKI-013:** Unproved taxonomic `is-a` queries abstain (`taxonomic_relation_not_entailed`); `is_a_detailed()` bounds `max_visited`, `max_edges`, and `deadline_mono` (returning `status="truncated"`); `AnalogyOperator` rejects reversed asymmetric directed edges while preserving `CAUSES` feedback loops; semantic qualifiers (`maximum`/`minimum`/`rated`/`total`/`current`) are preserved and distinct non-matching identifier stems are rejected.
- **R23 Curiosity Provenance:** Testimony `BeliefNode`s keyed by URL + content SHA-256 digest preserve distinct revisions without overwriting original `ConceptNode.definition`.
- **E2E Learning & Transfer:** Paired production dialogue + cold SQLite restart (`frozen=0.0`, `adaptive=1.0`, `delta=+1.0`); cold-reloaded `LibraryLearner` `?target_0` snapshot transfer validated by `_real_behavior_validator` (`UNIFY`, parameterized `EXECUTE`, `RETURN`, `novel_transfer_target='unseen_valve_999'`, `bwt=0.0`, `sample_to_mastery=6`).
