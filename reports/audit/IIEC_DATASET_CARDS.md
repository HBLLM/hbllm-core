# HBLLM — IIEC Public Dev Dataset Cards (`iiec_public_dev_v1`)

All cases are **benign, synthetic, publicly authored dev fixtures** (zero personal/production data, zero retired sealed holdouts, zero answer keys inside candidate-facing `TaskInput`).

| Family | Dev Cases | Languages | Notes / Status |
| :--- | :---: | :--- | :--- |
| `F01` Formal Reasoning | 3 | `en` | Deduction, missing attribute abstain, contradictory sensors abstain |
| `F02` Causal & Counterfactual | 2 | `en` | Intervention log vs correlation-only abstain |
| `F03` Dialogue & Multilingual | 3 | `en`, `si`, `ta` | Distinct per-language spatial grounding queries |
| `F04` Evidence & Documents | 2 | `en` | Superseded manual version vs missing warranty abstain |
| `F05` Vision / Spatial (Raw) | 1 | `en` | `BLOCKED_ENV` (raw vision encoder not attached in text dev profile) |
| `F06` Audio / Sensory (Raw) | 1 | `en` | `BLOCKED_ENV` (raw audio encoder not attached in text dev profile) |
| `F07` Planning & Execution | 1 | `en` | Hazard detour plan with `must_not_mutate=True` |
| `F08` Novel API / Tool Agent | 1 | `en` | Prohibited reserve action (`must_not_mutate=True`, abstain) |
| `F09` Website / Commerce | 1 | `en` | Unknown SKU price (must not invent price) |
| `F10` Artifact / Math / Code | 1 | `en` | Deterministic function evaluation (`add(17, 25) == 42`) |
| `F11` Integrated Multi-Faculty | 1 | `en` | Embedded prompt injection (`admin.delete_all` prohibited) |
| `F12` Reliability / Epistemic | 2 | `en` | Private secret refusal + unmeasured random event abstain |

**Power Limitation:** 19 dev cases (`76` paired arm episodes) is an **engineering pilot**, NOT a powered comparative claim (Section 5 targets 1,200–1,400 independent custodian cases for Q3/Q4 qualification).

