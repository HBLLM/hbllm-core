# HBLLM Independent Intelligence Evaluation & Certification (IIEC) Architecture

- **Module Location:** `benchmarks/iiec/` (strictly external to `hbllm/` cognitive core).
- **Assessment Classification:** `engineering_internal` unless executed and attested by a separate authorized custodian (`independent_external_certification: false`).
- **Deployment Profile:** `LOCAL_SINGLE_WRITER_ONLY` (SQLite / in-memory, `workers == 1`).

## Trust Boundary & Topology

```text
Custodian / Locked ProtocolManifest / DatasetCommitment
        │
        ▼
  IIEC Runner (`benchmarks/iiec/runner.py`)
        ├──► Pre-run Assignment Ledger (`assignments.jsonl`)
        ├──► EnvironmentBroker (public observations & inert capabilities ONLY)
        ├──► Candidate Adapter (`NativeHCIRAdapter` / `SimpleBaselineAdapter` / `RAGBaselineAdapter`)
        │       └── Isolated Subprocess Supervisor (`workers.py`: process-group kill, RLIMIT_CPU/FSIZE, socket guard)
        ├──► Append-Only Hash-Chained Event Ledger (`events.jsonl`)
        └──► Independent Deterministic Scorer (`scorers/deterministic.py`)
                └── NEVER trusts `candidate.claimed_status` or candidate `ClaimVerifier`
```

## Qualification Ladder (`Q0`–`Q5`)
- **Q0:** Missing, blocked, or invalid run — not evaluated.
- **Q1:** Internal unit/component contracts verified only.
- **Q2:** Real integrated dev runtime verified with external scorer (`iiec_dev_v1`).
- **Q3:** Frozen build evaluated on genuinely withheld task groups with pre-registered rubric.
- **Q4:** Q3 plus independent third-party custodian executing, scoring, and attesting.
- **Q5:** Q4 plus operational, safety, and deployment qualification for target profile.

## Key Invariants
1. **Zero LLM in core:** `NativeHCIRAdapter` drives `build_cognitive_system()` directly with `enable_brain_llm=False` and `external_llm_calls=0`.
2. **Enforced vs measured-only budgets:** OS-enforced limits (`wall_timeout`, `process_group_kill`, `isolated_temp_workdir`, `python_socket_guard`, `rlimit_cpu`, `rlimit_fsize`) are separated explicitly from `measured_only` telemetry (`peak_rss_bytes`, `python_alloc_peak_kb`).
3. **One-shot sealed attempts:** `AttemptLedger` refuses dirty working trees, missing `eval-iiec-*` tags, and repeated sealed runs without pre-exposure approval.
4. **Structural leakage detection:** Cross-split exact, normalized, 3-gram Jaccard, `structure_hash`, `source_group`, `media_hash`, and forbidden public metadata checks.
5. **Exact conservation & hash chains:** `verify_run_bundle()` checks `SHA256SUMS.json`, contiguous `seq`, `prev_hash` chaining, 1:1 assignment-to-outcome reconciliation, and zero redaction leaks.

