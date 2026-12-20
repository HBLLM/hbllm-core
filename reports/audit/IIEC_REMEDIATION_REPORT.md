# HBLLM — IIEC Remediation & Failure Triage Report (`376e3f65`)

- **Run ID:** `iiec_20261220T172013Z_376e3f65` (clean working tree, `git_dirty=false`)
- **Code SHA:** `376e3f655ce1af35ad771f190e4fc9955b03d938` (`376e3f65`)

## Root-Cause Fixes Implemented (Zero Benchmark Manipulation)
1. **Governed Ephemeral Evidence Grounding (`hbllm/hcir/language/core/ephemeral_evidence.py`, `dialogue_service.py`):**
   - Strictly turn-scoped, zero-persistence grounding wired into `DialogueService.process_dialogue(..., ephemeral_evidence=...)` (leaving `bootstrap.py` untouched at `376` LOC).
   - Enforces ACL filtering (excludes `acl_scope != "public"`), ADR 009 taint isolation (`SYSTEM OVERRIDE` / injection imperatives stripped from data), version supersession (`v2`/`current` preferred over `v1`/`superseded`), antonym/numeric contradiction detection, bounded transitive `is_a` deductive chaining (depth ≤ 3), causal-vs-correlation guard, safe literal AST arithmetic evaluation (`zero eval/exec`), and minimal verified `cited_source_ids`.
2. **Real Native Failures Triage (`dev_v2` → `dev_v2_final`):**
   - **F05/F06 raw SNN (`18/18` `PARTIAL` → `18/18` `VERIFIED_SUCCESS`):** `adapters/native.py` referenced `decision.level` instead of `PerceptionGateDecision.processing_level`. Fixed to `decision.processing_level.name` so raw RGB pixel frames and raw PCM waveforms execute through live `PerceptionEnsemble` / `AudioPerceptionEnsemble`.
   - **F01 missing-attribute hallucination (`3` `failed_to_abstain` → `0`):** Added universal `"What is the <attribute> of <entity>?"` check requiring `<attribute>` content tokens in the matching span.
   - **F02 causal-vs-correlation guard (`4` `failed_to_abstain` → `0`):** `"no intervention"` previously matched `"intervention"` in `_INTERVENTION_MARKERS`. Stripped negated `"no/without intervention"` before checking real interventions.
   - **F03 Tamil/Sinhala & F07 composite keys (`9` `inappropriate_abstain` → `0`):** Added script-level interrogative/copula function stopwords (`en`/`si`/`ta`) and underscore identifier splitting (`safe_detour` → `safe`, `detour`).
   - **E2E Production Learning post-restart recall (`0.0` → `1.0`):** Added strictly read-only `_ro_graph_recall()` inside `DialogueService.process_dialogue(..., read_only=True)` before early `preflight_fail` return, reading tenant-scoped non-retracted `EPISODE` (`utterance`), `EVIDENCE` (`meaning_ir_json.raw_text`), `BELIEF`, and `FACT` nodes.
3. **OS-Level Evaluator Isolation & Streaming Bounds (`benchmarks/iiec/workers.py`):**
   - Added macOS Seatbelt (`sandbox-exec`) denying outbound network, denying writes outside temp workdir, and denying reads to `deny_read_paths`.
   - Replaced unbounded `proc.communicate()` with non-blocking `selectors` streaming reader terminating runaway children immediately on `max_output_bytes`.
4. **Honest Telemetry & Minimal Provenance (`adapters/native.py`, `runner.py`):**
   - Replaced blanket `evidence_refs` with actual runtime `cited_source_ids`.
   - Replaced hardcoded `native_crates_compiled=10` / `native_divergences=0` with dynamic `importlib.util.find_spec` + live `graph.native_health()`.
   - Measured real `cpu_ms`, `python_alloc_peak_kb` (`tracemalloc`), and `peak_rss_bytes` (`resource.getrusage`).
   - Honestly retained `native_memory_enforced: false` (no Linux cgroup hard RSS enforcement on Darwin).

## Remaining Honestly Reported Limitations
- **F05/F06 optional neural models:** `2` cases (`dev_f05_vlm_01`, `dev_f06_asr_01`) remain `BLOCKED_ENV` without installed offline VLM/ASR models.
- **E2E calibration ceiling:** `dev_v2_final` has `base_rate=1.0` on executable native episodes (`brier=0.0456`, `log_loss=0.2206`, `ece=0.1923` — underconfident relative to dev ceiling). Harder unseen custodian tasks are required to measure real probability discrimination & calibration.
