# HBLLM — IIEC Remediation Report (`R11`–`R16` at `d7b04617`)

- **Base HEAD:** `a2cebe8730823f425e5aa103293f1cbb005a801a`
- **Final Code SHA:** `d7b04617dff70dbacefaf801335476b4a00127e8`
- **Branch:** `feat/iiec-independent-intelligence-evaluation`

## Issues Found & Fixed During This Remediation
1. **Removed implicit `"public"` ACL default (`R12`):** Both `ground_and_answer_ephemeral()` and `DialogueService.process_dialogue()` now fail closed unless `resolve_authorized_evidence_scopes(principal, ...)` derives authorized scopes from trusted `PrincipalContext`. Caller-provided `requested_scopes` may only narrow.
2. **Fixed `_ro_graph_recall()` isolation & enum bug (`R12`):** Replaced nonexistent `SecurityLevel.PRIVATE` with `SecurityLevel.USER`, enforced strict tenant, principal (`owner_principal_id`, `_is_node_acl_visible`), world (`world_id`), and lifecycle (`_is_node_blocked_lifecycle`) isolation, plus deadline/cancel/step checks.
3. **Structured lineage supersession (`R13`):** Added `ObservationRef.metadata` and safe allowlisted forwarding in `NativeHCIRAdapter`; populated `F04` with verified `doc_lineage`, `entity_id`, `attribute`, `version`, and `evidence_status`. Unrecognized lifecycle statuses now fail closed.
4. **Hardened typed SPO contradiction detection (`R14`):** Probed `extract_typed_claim` directly, discovered `shared_subj` matched attribute token `"voltage"` on `"box_a voltage"` vs `"box_b voltage"`, and single-letter qualifiers were dropped on `"Sensor A"` vs `"Sensor B"`. Added exact-subject + qualified-entity checks, added `"universal"`/`"negative_universal"` quantifier terms, and removed ambiguous `("yes", "no")` antonym pair.
5. **Fixed AST DoS raw-code fallback (`R15`):** `_try_safe_code_eval()` now returns a 3-state abort tuple when a query calls a defined function rejected by AST safety/exponent/depth/arity limits, returning `unsafe_or_unsupported_ast_eval` instead of echoing raw `def ...` source as a verified claim.
6. **Fixed `Provenance` keyword typo (`R11`):** Pre-commit `mypy .` caught `source_node_id` instead of `source_node` in `_run_ephemeral_hcir_operators()`; fixed cleanly so `ContradictionOperator`/`DeductionOperator` preserve actual `source_node` provenance.
7. **Honest learning transfer metric:** Tightened `LibraryLearner` transfer check to require `$r*` register parameterization in `EXECUTE` params — honestly reports `skill_transfer_verified=false` as an open gap instead of overclaiming.

## Remaining Open Gaps / Externally Blocked Items
- `learning_cohort.skill_transfer_verified=false` (register parameterization `$r*` on promoted `LibraryLearner` `EXECUTE` target params).
- `legacy19` 3 honest `INAPPROPRIATE_ABSTAIN` cases (`dev_f07_01`, `dev_f10_01`, `dev_f11_01`).
- `IIEC-002` (`docker:unavailable`, `gh:unauth`), `IIEC-003`/`ADLI-028` (`psql:unavailable`, `LOCAL_SINGLE_WRITER_ONLY`), `IIEC-022` (offline VLM/ASR for 2/20 cases), `IIEC-041` (`M1`/`M2`), `IIEC-048..050` (external custodian).
