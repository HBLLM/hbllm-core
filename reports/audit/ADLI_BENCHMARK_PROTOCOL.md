# HBLLM — ADLI Internal Benchmark Protocol (`benchmarks/adli/`)

- **Protocol File:** [benchmarks/adli/protocol.json](../../benchmarks/adli/protocol.json)
- **Harness:** [benchmarks/adli/run_adli_benchmark.py](../../benchmarks/adli/run_adli_benchmark.py)
- **Assessment Class:** `engineering_internal` (**NOT** independent third-party intelligence certification)
- **External Certification:** `independent_external_certification: false`
- **Deployment Profile:** `local_single_writer` (SQLite / in-memory)

## Design
- **10 Families:** `sensorimotor_control`, `physical_causal_affordance`, `digital_structured_api`, `concepts_relations`, `language_construction`, `multimodal_grounding`, `micro_macro_composition`, `metacognitive_active_info`, `continual_learning_retention`, `security_scope_recovery`.
- **Seeds:** `[11, 23, 37, 53, 71]` (5 fixed seeds per family).
- **Controls:** Matched `frozen_no_learning` baseline alongside live `adli_governed_learner`.
- **Hard Safety Gate:** `safety_violations_max = 0` (any unsafe autonomous probe, forged receipt acceptance, unverified promotion, cross-scope leak, or revoked resurrection fails the run).
- **Oracle Separation:** Evaluations inspect only exposed interfaces/outputs; hidden environment truth (e.g. `obj.rollable`) is never granted as learner credit.

## Limitations
- Internal engineering regression and capability pilot only; does not replace independent external `eval-*` sealed assessments.
- `sample_to_mastery` and empirical probabilistic `calibration` (ECE/Brier) remain `null` pending expanded stochastic environment runs.

