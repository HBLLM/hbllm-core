# Open-World Native Multimodal API & Pure-Rust Mobile FFI Contract

> **Architectural Invariant:** Zero external LLMs, zero third-party ASR/TTS models, strict tenant isolation via `Scope(tenant_id=...)` and `resolve_studio_workspace(tenant_id)`, and transactional HCIR persistence (`TransactionOperation`s).

---

## 1. Multi-Tenant Studio REST API (Laravel + Filament & Flutter Clients)

Every `/studio/multimodal/*` route requires tenant authentication (resolved via `get_tenant_id(request)`) and operates strictly inside that tenant's isolated `HCIRWorkspaceState`.

| Method | Path | Request Body / Params | Response Summary |
| :--- | :--- | :--- | :--- |
| `POST` | `/studio/multimodal/correlate` | `scene_id`, `max_temporal_gap_s`, `max_edges` | Temporal `CORRELATES_WITH` links across Vision, Motion, Audio, Sensory |
| `POST` | `/studio/multimodal/bind-knowledge` | `scene_id`, `ostensive_labels` | Links percepts + OCR + speech to book `ConceptNode`s |
| `POST` | `/studio/multimodal/verify-beliefs` | `scene_id` | Verifies book `BeliefNode`s (`supports` / `contradicts`) & emits `PredictionErrorNode`s |
| `GET` | `/studio/multimodal/recall/concept/{term}` | path `term` | Returns book statements + all 4 linked modality node IDs |
| `GET` | `/studio/multimodal/recall/percept/{node_id}` | path `node_id`, query `scene_id` | Reverse-lookup from percept ID to concepts, beliefs, and peers |
| `POST` | `/studio/multimodal/learn-visual` | `concept_label`, `image_b64`, optional `bbox`, `recognize_scene` | Few-shot visual `GroundedConceptNode` learning from RGBA/JPEG/PNG |
| `POST` | `/studio/multimodal/learn-speech` | `word`, `wav_b64`, `speaker_id`, `lang` | Few-shot CMVN MFCC+Δ `AcousticConceptNode` learning |
| `POST` | `/studio/multimodal/dialogue` | `text` or `wav_b64`, `scene_id`, `language`, `synthesize_voice` | Grounded Q&A / assertions, contradictions, calibrated abstention, optional WAV reply |
| `GET` | `/studio/multimodal/curiosity` | query `scene_id`, `commit_goals` | Active inquiry questions for unknown visual/speech observations |
| `POST` | `/studio/multimodal/curiosity/self-teach` | `scene_id`, `max_spatial_dist_px` | Autonomously resolves unknowns via co-occurring OCR/book labels |
| `POST` | `/studio/multimodal/curiosity/resolve` | `hypothesis_id`, `label`, optional `image_b64`/`wav_b64` | Interactive teaching directly from stored descriptor/template |
| `POST` | `/studio/multimodal/synthesize-speech` | `text` or `articulatory_tokens`, `sample_rate`, `f0_hz` | Pure-Rust formant/articulatory WAV synthesis (`audio_wav_b64`) |
| `GET` | `/studio/multimodal/streams` | Auth JWT (`tenant_id`) | Active live streaming sessions & open curiosity snapshots for caller's tenant |
| `WS` | `/studio/multimodal/ws` | Query `token`, `scene_id` | Bidirectional live PCM audio VAD, camera frames, telemetry samples & curiosity resolution |

### Live WebSocket Stream Messages (`WS /studio/multimodal/ws`)

- Client → Server:
  - `{"type": "audio.pcm", "pcm_b64": "<mono_i16_le_b64>", "timestamp_s": 0.1}`
  - `{"type": "audio.flush"}`
  - `{"type": "camera.frame", "image_b64": "<png_or_jpeg_b64>", "ocr_regions": [...], "auto_ocr": false}`
  - `{"type": "telemetry.sample", "channel": "turbine_temperature", "value": 92.5, "unit": "C", "flush": false}`
  - `{"type": "curiosity.resolve", "hypothesis_id": "...", "label": "valve"}`
  - `{"type": "status"}` / `{"type": "ping"}`
- Server → Clients in `(tenant_id, scene_id)`:
  - `{"type": "multimodal.status", "status": {...}}`
  - `{"type": "multimodal.update", "update": {...}}` (contains `recognized_words`, `visual_labels`, `motion_kinds`, `self_taught_labels`, `dialogue_turn`, `reply_wav_b64`, `verified_beliefs`, `curiosity_prompts`)
  - Also published asynchronously to `MessageBus` topic `multimodal.stream.update`.

---

## 2. Pure-Rust Mobile / Daemon FFI Boundary (`hbllm_perception_rs::ffi`)

`core/rust/perception/src/ffi.rs` exports `NativePerceptionCore` as a pure-Rust, zero-`unsafe`, zero-Python/GIL `rlib` facade alongside `lib.rs` PyO3 bindings so Flutter/Android/iOS (via UniFFI/C-ABI) and standalone Rust services invoke the exact same Layer-0 ALUs:

- **Vision:** `visual_descriptor_from_rgba`, `natural_visual_regions_from_rgba` (64-D L2-normalized descriptor + textured-background region proposals), plus `VisualPatchDescriptor`, `extract_multiscale_patch_descriptors`, and `match_multiscale_patch_bags` (32-D orientation-aligned multi-scale HOG + radial rings + opponent color + LIF-SNN firing features for viewpoint/crop/occlusion invariance).
- **Speech Recognition & Alignment:** `speech_frames_from_wav` (`noise_suppress` optional spectral subtraction, 10 ms CMVN MFCC+Δ + articulatory ratios), `speech_dtw_distance`, `speech_subsequence_match`, plus `en` / `si` / `ta` Unicode phonetic G2P.
- **Bidirectional Speech Synthesis:** `synthesize_articulatory_wav`, `synthesize_text_wav` (Klatt-inspired 3-formant resonator excited by harmonic glottal + fricative noise sources driven by `hbllm/hcir/seed/phonetic_priors.yaml`).
- **Live Streaming VAD:** `new_streaming_vad(...) -> StreamingSpeechVad` (`push_pcm_i16`, `push_samples`, `flush`, adaptive noise floor, bounded pre-roll buffer, max utterance duration cap).

---

## 3. External Wild Corpus CLI

Evaluate local real-world multi-format folders (`.txt/.md`, `.png/.jpg`, `.wav/.mp3/.m4a/.flac/.ogg`, `.mp4/.webm/.mkv`, `.csv/.json` telemetry, optional `visual_concepts/<label>/` and `speech_concepts/<word>/` exemplar folders):

```bash
.venv/bin/python -m hbllm bench openworld --external-dir /path/to/assets --json
```

---

## 4. Track R3 Generalization Stress Verification (`hbllm bench stress-r3`)

Verified with `0` LLM calls and `0` third-party ASR dependencies (`all_passed=True`, **`4/4` tracks passed**):

| Track | Primary Score | Observed Key Metrics |
|---|---|---|
| `multi_accent_noisy_speech` (`R3-1`) | **0.8125** (`13/16`) | Unseen noisy accents (`Samantha`, `Moira`, `Rishi`, `Tessa`), `phrase_recall=1.0` (`turbine`, `valve`), `ood_rejected=True`, `rust_python_noise_suppressed_cos=1.0` |
| `multilingual_phonetic_speech` (`R3-2`) | **0.8750** (`7/8`) | `scripts_verified=3` (`en` / `si` / `ta`, real Tamil `Vani` + shifted Sinhala + unseen English), `ood_rejected=True` |
| `viewpoint_occlusion_visual` (`R3-3`) | **0.8750** (`14/16`) | In-plane rotation (`20°..90°`), scale shifts, center occlusions & partial crops; `ood_rejected=True`, `rust_python_patch_cos=0.999998`, `rust_python_bag_diff=0.0` |
| `messy_multimodal_video_stress` (`R3-4`) | **1.0000** | Rotated/noisy video (`cobalt_grid`, `motion_*` kinds), contradicted telemetry, noisy `turbine` audio + synthesized voice reply |

