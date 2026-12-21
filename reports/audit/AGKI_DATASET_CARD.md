# HBLLM — AGKI Dataset Card (`3546df57`)

- **Classification:** 100% **synthetic public development** fixtures — zero personal data, zero production tenant data, zero sealed holdout data.
- **Scorer Version:** **`1.1.0`** (`benchmarks/iiec/scorers/deterministic.py`) — matches ASCII terms on alphanumeric boundaries so `"6 v"` never collides with `"46 v"` and `"7 nm"` never collides with `"27 nm"`. Prior `0273379d` bundles (`1.0.0`) remain immutable.
- **Suites:** `agki_v2` (120 seed-parameterized independent nonce scenarios × 3 seeds), `agki_v1` (24 cases), `dev127` (127 cases; `2 BLOCKED_ENV`), `r11_r16` (17 cases), `legacy19` (19 cases; `2 BLOCKED_ENV`).
- **Leakage Controls:** Candidate receives only `EnvironmentBroker.public_observations()` and `TaskInput` (never `oracle`); `verify_iiec_release.py` reports `leak_findings: []` on all 7 bundles.
- **Known Limitations:** Fixed-template synthetic public suites measure internal regressions and safety boundaries; they do NOT substitute for an independently authored, multi-class sealed custodian benchmark or prove open-ended cross-domain transfer.
