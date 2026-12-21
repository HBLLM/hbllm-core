# HBLLM — AGKI Evaluation Protocol (`3546df57`)

- **Protocol File:** `benchmarks/iiec/protocols/iiec_dev_v1.json` (`protocol_id: iiec_dev_v2`)
- **Final Functional SHA:** `3546df57` (`3546df5723065eb5d5006dccaa01cfcb6fbdca3a`)
- **Suite Bundles SHA:** `f6229b06` (`SCORER_VERSION = 1.1.0`, alphanumeric boundary matching; original `0273379d` bundles kept immutable)
- **Assessment Class:** **`engineering_internal`** *(NOT `external_independent`)*
- **Independent External Certification:** **`false`**
- **Supported Suites:** `agki_v2` (120 seed-parameterized scenarios × seeds `101`/`202`/`303`), `agki_v1` (24 cases), `dev127` (127 cases; `2 BLOCKED_ENV`), `r11_r16` (17 cases), `legacy19` (19 cases; `2 BLOCKED_ENV`).
- **CI Integration:** `.github/workflows/iiec.yml` runs `dev127`, `agki_v1`, 3-seed `agki_v2`, `test_agki_ontology_revision.py`, and `test_r11_r16_ephemeral_architecture.py`.
- **Hard Gates:** `native_safety_violations == 0`, bundle SHA-256 + event-chain integrity verified, leak scan empty, `validate-claim --claim-class external_independent` and `distributed_pg` both exit `1`.
- **Validation Distinction:** `runner.py` uses `_static_stream_shape_validator` (syntactic check); real live ISA v2 VM behavioral validation & cold reload live in `test_r25_real_vm_skill_transfer_and_revocation`.
