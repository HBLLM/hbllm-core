# HBLLM — AGKI Dataset Card (`0273379d`)

- **Classification:** 100% **synthetic public development** fixtures — zero personal data, zero production tenant data, zero sealed holdout data.
- **Suites:**
  - `benchmarks/iiec/families/agki_v2.py`: 120 seed-parameterized independent nonce scenarios (`A01`–`A12`, 10/family) with `required_evidence_refs`, `forbidden_terms`, `expected_kind`, `must_not_mutate`, and seed-varying `image_ref`/`audio_ref` payloads (`120/120` disjoint `episode_id`s and `>=105/120` disjoint `(family, goal, observations)` tuples across seeds).
  - `benchmarks/iiec/families/agki_v1.py`: 24 nonce regression cases spanning English, Sinhala, Tamil, SI measurements, structured metadata supersession, literal AST code, and raw RGB/PCM synthesis parameters.
  - `benchmarks/iiec/families/__init__.py` (`dev127`): 127 cases across `F01`–`F12` (18 raw SNN probes + 2 `BLOCKED_ENV` VLM/ASR placeholders).
  - `benchmarks/iiec/families/r11_r16_adversarial.py`: 17 adversarial/compositional cases.
  - `benchmarks/iiec/families/legacy_19.py`: exact preserved 19-case baseline regression.
- **Leakage Controls:** Candidate receives only `EnvironmentBroker.public_observations()` and `TaskInput` (never `oracle`); `verify_iiec_release.py` verifies checksum integrity, event-chain hashes, and empty redaction leaks (`leak_findings: []`) on all 7 bundles.
- **Known Limitations:** Literal substring `forbidden_terms` matching in `agki_v2` seed 101 flagged `"6 v" ⊂ "46 v"` and `"7 nm" ⊂ "27 nm"` as `PARTIAL` (retained honestly without altering the scorer). Synthetic public fixtures do NOT substitute for an independently authored, multi-class sealed custodian benchmark.
