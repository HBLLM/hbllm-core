# HBLLM — AGKI Dataset Card (`511b89db`)

- **Classification:** 100% **synthetic public development** fixtures — zero personal data, zero production tenant data, zero sealed holdout data.
- **Suites:**
  - `benchmarks/iiec/families/agki_v1.py`: 24 nonce cases spanning English, Sinhala, Tamil, SI measurements, structured metadata supersession, literal AST code, and numeric raw RGB/PCM synthesis parameters (zero labels inside candidate `TaskInput`).
  - `benchmarks/iiec/families/__init__.py` (`dev127`): 127 cases across `F01`–`F12` (18 raw SNN probes + 2 `BLOCKED_ENV` VLM/ASR placeholders).
  - `benchmarks/iiec/families/r11_r16_adversarial.py`: 17 adversarial/compositional cases.
  - `benchmarks/iiec/families/legacy_19.py`: exact preserved 19-case baseline regression.
- **Leakage Controls:** Candidate receives only `EnvironmentBroker.public_observations()` and `TaskInput` (never `oracle`); `verify_iiec_release.py` scans every bundle for checksum integrity, event-chain hashes, and redaction leaks (`leak_findings: []`).
- **Known Limitations:** `agki_v1` (24 cases) and `dev127` (127 cases, `base_rate=1.0`) are near ceiling on internal public checks and do NOT substitute for an independently authored, multi-class sealed custodian benchmark.
