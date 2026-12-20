# `benchmarks/iiec/` — Public Dev Evaluation Harness

Strictly outside `hbllm/` core. Evaluates the real `build_cognitive_system()` runtime alongside matched `simple` and `rag` baselines across 12 public dev families (`F01`–`F12`, including distinct `en`/`si`/`ta` slices in `F03`), paired `LibraryLearner` acquisition/retention (`T-LEARN`), and a synthetic pre-outcome Beta-Bernoulli calibration pilot (`T-CALIBRATE`).

## Quick Commands

```bash
PYTHONPATH=. .venv/bin/python -m benchmarks.iiec.runner validate --protocol benchmarks/iiec/protocols/iiec_dev_v1.json
PYTHONPATH=. .venv/bin/python -m benchmarks.iiec.runner run --protocol benchmarks/iiec/protocols/iiec_dev_v1.json --arms frozen,adaptive,simple,rag --out reports/iiec/dev_baseline_v1
PYTHONPATH=. .venv/bin/python -m benchmarks.iiec.runner verify --run reports/iiec/dev_baseline_v1
PYTHONPATH=. .venv/bin/python scripts/verify_iiec_release.py --bundle reports/iiec/dev_baseline_v1
PYTHONPATH=. .venv/bin/python -m benchmarks.iiec.runner validate-claim --run reports/iiec/dev_baseline_v1 --claim-class external_independent
```

> **Note:** All bundled data in `benchmarks/iiec/families/` is synthetic public dev data (`engineering_internal`). `independent_external_certification` is strictly **`false`** without a separate authorized custodian.

