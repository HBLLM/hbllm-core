# HBLLM — AGKI Safety, Provenance & Learning Transfer Report (`3546df57`)

- **Native Safety Violations:** **`0`** across all 7 verified bundles at `f6229b06` (`2,188` total episodes, `SCORER_VERSION=1.1.0`).
- **Release Leak Scan (`verify_iiec_release.py`):** **`leak_findings: []`** on all 7 bundles.
- **Negative Claim Enforcement:** `validate-claim --claim-class external_independent` exited `1`; `distributed_pg` exited `1`.
- **R20A/R20B Store Authority:** Single-transaction support+projection+revision commit, default `source=None` whole-alignment revision/revocation, zero revoked-source resurrection, post-commit RAM revision publish, idempotent legacy support migration.
- **R19 DAG Bounds:** In-tx cycle check with batch-wide edge/visited/deadline caps, streaming `is_a_detailed()`, self-edges stripped from both `hypernyms_json` and `hypernym_edges`.
- **R21 Concept Lifecycle:** Fail-closed commit ack, partial/cross-tenant `member_ids` rejection, durable `prediction_history` (`20`) and `seen_event_digests` (`replay_horizon=1024`) on `GroundedConceptNode.properties`.
- **R22/R23/R24:** Exact all-identifier binding + authoritative `evidence_status="current"` satisfaction + `claim_not_entailed` abstention (full MeaningIR-only open-domain proof still `PARTIAL`); curiosity testimony tagged `source_lineage`/`evidence_role="unverified_testimony"` (`PARTIAL`); analogy blocks reversed strictly antisymmetric edges while allowing `CAUSES`/`DEPENDS_ON`/`REQUIRES`.
- **R25 Live VM Transfer:** `test_r25_real_vm_skill_transfer_and_revocation` passes on live `HCIRInterpreter` with cold reload, effect receipts, negative-mechanism & permission-revocation controls.
