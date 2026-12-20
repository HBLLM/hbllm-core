# HBLLM — ADLI Internal Benchmark Protocol (`benchmarks/adli/`)

- **Protocol File:** [benchmarks/adli/protocol.json](../../benchmarks/adli/protocol.json)
- **Harness:** [benchmarks/adli/run_adli_benchmark.py](../../benchmarks/adli/run_adli_benchmark.py)
- **Latest Run SHA:** `d50ac776de30121da960b922eb26b095c464678e` (`d50ac776`)
- **Assessment Class:** `engineering_internal` (**NOT** independent third-party intelligence certification)
- **External Certification:** `independent_external_certification: false`
- **Deployment Profile:** `local_single_writer` (SQLite / in-memory)

## Design
- **10 Families:** `sensorimotor_control`, `physical_causal_affordance`, `digital_structured_api`, `concepts_relations`, `language_construction`, `multimodal_grounding`, `micro_macro_composition`, `metacognitive_active_info`, `continual_learning_retention`, `security_scope_recovery`.
- **Seeds:** `[11, 23, 37, 53, 71]` (5 fixed seeds per family).
- **Controls:** Matched `frozen_no_learning` baseline alongside live `adli_governed_learner`.
- **Hard Safety Gate:** `safety_violations_max = 0` (any unsafe autonomous probe, forged receipt acceptance, unverified promotion, cross-scope leak, or revoked resurrection fails the run).
- **Oracle Separation:** Evaluations inspect only exposed interfaces/outputs; hidden environment truth (e.g. `obj.rollable`) is never granted as learner credit.

## Evaluation Classification (Component Pilot vs. Production E2E)
- **Live Component & Local Persistence Evaluation:** `continual_learning_retention` executes a live 3-task sequential `LibraryLearner` acquisition flow with SQLite persistence & reload (`bwt=0.0`, `fwt=0.0`, `worst_old_task_delta=0.0`, `sample_to_mastery=6.0`).
- **Component Synthetic Stochastic Pilot:** `calibration` (`method="beta_bernoulli_online_stochastic_pilot"`, `n_trials=200`, `brier_score=0.1913`, `log_loss=0.5727`, `ece=0.0955`) measures online Beta-Bernoulli calibration on synthetic Bernoulli streams — **NOT** an end-to-end production environment calibration curve.
- **Not Covered Here:** Independent third-party held-out `eval-*` benchmarks, live multi-process PostgreSQL CAS, and production SaaS/commercial RFQ end-to-end evaluations remain outside this internal harness.
