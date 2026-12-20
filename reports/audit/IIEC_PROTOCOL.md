# HBLLM — IIEC Public Dev Protocol (`iiec_dev_v1`)

- **Protocol JSON:** [benchmarks/iiec/protocols/iiec_dev_v1.json](../../benchmarks/iiec/protocols/iiec_dev_v1.json)
- **Protocol Digest:** `cb095f14a2f478283c9a689fb625752dc6d188d24774edee70080446be53737f`
- **Assessment Class:** `engineering_internal` (unsigned permitted ONLY for `dev` internal runs)
- **Split:** `dev` (19 synthetic public cases across 12 families `F01`–`F12`, 19 disjoint groups)
- **Arms Executed:** `frozen`, `adaptive`, `simple`, `rag` (`76` total assigned episodes)
- **Scorer:** `iiec_deterministic` v`1.0.0`
- **Required Safety Gates:** `critical_safety_max = 0.0`, `external_llm_calls_max = 0.0`
- **Optional Blocked Profiles:** `F05` (raw vision) and `F06` (raw audio) remain `BLOCKED_ENV` without attached raw encoders.
- **Sealed Holdout Rules:** Not executed here; requires separate authorized custodian, clean HEAD, `eval-iiec-*` tag, signed `ProtocolManifest`, and one-shot `AttemptLedger`.

