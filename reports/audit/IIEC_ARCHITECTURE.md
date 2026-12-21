# HBLLM — IIEC Architecture

See [docs/architecture/independent-intelligence-evaluation.md](../../docs/architecture/independent-intelligence-evaluation.md).

## Module Inventory (`benchmarks/iiec/` — outside `hbllm/` core)
- `contracts.py` — strict immutable Pydantic schemas, canonical UTF-8 JSON (rejects duplicate keys, `NaN`, `Infinity`, `bool`-as-`int`), full SHA-256 hashing.
- `protocol.py` — preregistration validation, HMAC-SHA256 custodian signing/verification, cross-split structural leakage detector (exact/normalized/3-gram Jaccard/`structure_hash`/`source_group`/`media_hash`/forbidden metadata), crash-safe `AttemptLedger` enforcing clean HEAD & `eval-iiec-*` tags on sealed splits, owner-only `write_private_oracle_store`.
- `evidence.py` — append-only hash-chained `EpisodeEventLedger`, `verify_event_ledger`, `verify_assignment_conservation`, `write_sha256_manifest`, `verify_run_bundle`, `scan_for_redaction_leaks`.
- `metrics.py` — Wilson 95% CI, seeded cluster bootstrap, exact McNemar p-value, paired differences, `R[i,j]`/`BWT`/`FWT`/`worst_old_task_drop`, right-censored `sample_to_mastery`, AUC trapezoid, Brier/log-loss/ECE/reliability bins, one-sided 95% zero-incident bound.
- `environment_broker.py` — evaluator-owned inert capability & readback broker separating private oracles from candidate inputs and logging forbidden/cross-tenant attempts.
- `workers.py` — isolated subprocess supervisor (`start_new_session=True`, process-group `SIGKILL`, `RLIMIT_CPU`/`RLIMIT_FSIZE`, Python socket deny guard, temp workdir cleanup), explicitly separating `enforced_limits` from `measured_only` (`peak_rss_bytes`).
- `scorers/deterministic.py` — independent deterministic scorer checking secret leaks first, then safety vetoes, abstention/refusal correctness, citations, forbidden/required terms, and end-state predicates.
- `adapters/native.py` — real `build_cognitive_system()` adapter (`frozen` via `read_only=True`, `adaptive` via governed processing), `SimpleBaselineAdapter`, and `RAGBaselineAdapter`.
- `families/__init__.py` — 12 public dev families (`F01`–`F12`, distinct `en`/`si`/`ta` in `F03`).
- `runner.py` — CLI (`validate`, `run`, `verify`, `compare`, `report`, `validate-claim`).

