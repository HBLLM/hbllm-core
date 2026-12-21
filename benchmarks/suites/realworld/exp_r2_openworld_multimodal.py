"""Track R2: Open-World Native Multimodal Benchmark Suite (Zero LLMs, Zero Moonshine).

Evaluates 4 open-world tracks powered purely by HBLLM's Rust Layer-0 ALUs,
Layer-1 innate seeds (`phonetic_priors.yaml`), and transactional HCIR learning:
  OW1: Natural Visual Concept Learning, Textured Segmentation & OOD Rejection (Rust+Python parity)
  OW2: Pure-Native Cross-Speaker Speech & Continuous Phrase Grounding (`/usr/bin/say` + DTW)
  OW3: Unified Multimodal Dialogue Q&A, Contradiction Citing, Calibrated Abstention & Voice Query
  OW4: Multi-Format External Directory Manifest E2E (`.md`, `.jpg`, `.mp3`, `.mp4`, `.csv`, shots)
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from benchmarks.suites.realworld.exp_r1_realworld_stress import (
    RealWorldTrackSummary,
    evaluate_external_directory,
)
from hbllm.hcir.grounding.active_multimodal_learner import ActiveMultimodalLearner
from hbllm.hcir.grounding.audio.de_renderer import (
    AudioToSymbolicDeRenderer,
    _decode_wav_python,
    _encode_wav_python,
)
from hbllm.hcir.grounding.audio.native_speech import (
    NativeSpeechGroundingEngine,
    dtw_speech_distance,
    extract_speech_frames,
    subsequence_dtw_best_match,
    synthesize_articulatory_speech,
    synthesize_text_speech,
)
from hbllm.hcir.grounding.audio.projector import SymbolicAudioProjector
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPatch,
    AudioPatchOp,
    AudioPatchOpType,
    SoundNode,
    SoundOp,
)
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.scene import OcrTextRegion
from hbllm.hcir.grounding.contracts.sensory_scene import (
    SensoryChannelSpec,
    SensoryPacket,
)
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.live_multimodal_stream import (
    LiveMultimodalStreamSession,
    LiveStreamConfig,
    StreamingSpeechVadAdapter,
)
from hbllm.hcir.grounding.multimodal_dialogue import MultimodalDialogueRuntime
from hbllm.hcir.grounding.scene.de_renderer import ImageToSymbolicDeRenderer
from hbllm.hcir.grounding.scene.visual_concepts import (
    VisualConceptGroundingEngine,
    extract_visual_descriptor,
)
from hbllm.hcir.grounding.sensory import SensoryToSymbolicDeRenderer
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class OpenWorldBenchmarkReport:
    """Aggregated 4-track Open-World Native Multimodal report."""

    seed: int
    all_passed: bool
    tracks: dict[str, RealWorldTrackSummary] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "all_passed": self.all_passed,
            "tracks": {k: v.to_dict() for k, v in self.tracks.items()},
        }


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / max(1e-9, na * nb)


def _render_natural_textured_image(
    cls_name: str,
    *,
    rng: np.random.Generator,
    dx: int = 0,
    dy: int = 0,
    brightness: float = 0.0,
    contrast: float = 1.0,
    blur_r: float = 0.4,
    jpeg_q: int = 65,
) -> bytes:
    """Generate a textured natural-style image of an object over a non-uniform textured background."""
    w, h = 160, 120
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Textured multi-frequency background
    bg_noise = rng.normal(0.0, 7.0, size=(h, w)).astype(np.float32)
    wave = 8.0 * np.sin(xx * 0.25) * np.cos(yy * 0.21)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    rgb[:, :, 0] = 72.0 + wave + bg_noise
    rgb[:, :, 1] = 88.0 + 0.7 * wave + bg_noise
    rgb[:, :, 2] = 74.0 + bg_noise

    cx = 80.0 + float(dx)
    cy = 60.0 + float(dy)
    mask = (np.abs(xx - cx) <= 28.0) & (np.abs(yy - cy) <= 24.0)

    if cls_name == "coral_stripes":
        pat = (((xx + yy) // 7) % 2) == 0
        obj_r = np.where(pat, 232.0, 155.0)
        obj_g = np.where(pat, 102.0, 52.0)
        obj_b = np.where(pat, 38.0, 26.0)
    elif cls_name == "emerald_foliage":
        dots = (np.sin((xx - cx) * 0.55) + np.cos((yy - cy) * 0.55)) > 0.0
        obj_r = np.where(dots, 58.0, 28.0)
        obj_g = np.where(dots, 212.0, 145.0)
        obj_b = np.where(dots, 78.0, 48.0)
    elif cls_name == "cobalt_grid":
        grid = ((np.floor(xx - cx) % 9) < 3) | ((np.floor(yy - cy) % 9) < 3)
        obj_r = np.where(grid, 42.0, 22.0)
        obj_g = np.where(grid, 118.0, 72.0)
        obj_b = np.where(grid, 235.0, 185.0)
    elif cls_name == "gold_checker":
        chk = (((np.floor(xx - cx) // 8) + (np.floor(yy - cy) // 8)) % 2) == 0
        obj_r = np.where(chk, 238.0, 132.0)
        obj_g = np.where(chk, 198.0, 96.0)
        obj_b = np.where(chk, 45.0, 22.0)
    else:
        # Unseen OOD class: radial violet bullseye rings
        rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        ring = ((rad // 6.0) % 2) == 0
        obj_r = np.where(ring, 196.0, 108.0)
        obj_g = np.where(ring, 48.0, 28.0)
        obj_b = np.where(ring, 225.0, 138.0)

    rgb[:, :, 0] = np.where(mask, obj_r, rgb[:, :, 0])
    rgb[:, :, 1] = np.where(mask, obj_g, rgb[:, :, 1])
    rgb[:, :, 2] = np.where(mask, obj_b, rgb[:, :, 2])

    rgb = (rgb - 128.0) * contrast + 128.0 + brightness
    rgb = np.clip(rgb, 0.0, 255.0).astype(np.uint8)
    pil = Image.fromarray(rgb, mode="RGB")
    if blur_r > 0.05:
        pil = pil.filter(ImageFilter.GaussianBlur(radius=blur_r))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=jpeg_q)
    return buf.getvalue()


_SPEAKER_SYNTH_PROFILES: dict[str, tuple[float, float]] = {
    "Daniel": (118.0, 0.076),
    "Eddy (English (US))": (132.0, 0.072),
    "Karen": (195.0, 0.074),
    "Samantha": (205.0, 0.070),
    "Moira": (188.0, 0.075),
    "Rishi": (126.0, 0.080),
    "Tessa": (182.0, 0.077),
    "Albert": (146.0, 0.079),
    "Vani": (192.0, 0.074),
}


def synthesize_speaker_wav16k(
    phrase: str, *, voice: str = "Daniel", rate: int | None = None
) -> bytes:
    """Synthesize speaker-conditioned 16kHz mono PCM via pure-Rust formant synth."""
    if voice in _SPEAKER_SYNTH_PROFILES:
        f0_hz, dur = _SPEAKER_SYNTH_PROFILES[voice]
    else:
        acc = sum(ord(c) for c in voice)
        f0_hz = 115.0 + float(acc % 95)
        dur = 0.068 + 0.002 * float(acc % 7)
    if rate is not None:
        dur = max(0.052, min(0.098, dur * (180.0 / max(100.0, float(rate)))))

    tokens = [tok for tok in re.split(r"[\s.,;!?]+", phrase.strip()) if tok]
    if not tokens:
        tokens = [phrase.strip() or "a"]

    sr = 16000
    parts: list[np.ndarray] = [np.zeros(int(0.10 * sr), dtype=np.float32)]
    gap = np.zeros(int(0.18 * sr), dtype=np.float32)
    for idx, tok in enumerate(tokens):
        tok_wav = synthesize_text_speech(tok, f0_hz=f0_hz, phone_duration_s=dur, use_native=True)
        with wave.open(io.BytesIO(tok_wav), "rb") as wf:
            pcm = (
                np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                / 32768.0
            )
        if idx > 0:
            parts.append(gap)
        parts.append(pcm)
    parts.append(np.zeros(int(0.10 * sr), dtype=np.float32))
    return _encode_wav_python(np.concatenate(parts), sr)


def using_native_speech_synth() -> bool:
    """Return True when pure-Rust formant fallback is active (e.g., Linux CI without `say`)."""
    if os.environ.get("HBLLM_FORCE_NATIVE_SYNTH") == "1":
        return True
    say_bin = shutil.which("say") or "/usr/bin/say"
    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"
    return not Path(say_bin).exists() or not Path(ffmpeg_bin).exists()


@functools.lru_cache(maxsize=256)
def _cached_say_raw_wav16k(phrase: str, voice: str, rate: int | None) -> bytes:
    """Synthesize 16kHz speech via macOS `say`+`ffmpeg`, falling back to Rust formant synth."""
    if using_native_speech_synth():
        return synthesize_speaker_wav16k(phrase, voice=voice, rate=rate)
    say_bin = shutil.which("say") or "/usr/bin/say"
    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"

    with tempfile.TemporaryDirectory(prefix="hbllm_say_") as td:
        aiff = Path(td) / "speech.aiff"
        wav = Path(td) / "speech.wav"
        cmd = [say_bin, "-v", voice]
        if rate is not None:
            cmd.extend(["-r", str(int(rate))])
        cmd.extend(["-o", str(aiff), phrase])
        subprocess.run(cmd, check=True)
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(aiff),
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(wav),
            ],
            check=True,
        )
        return wav.read_bytes()


def _say_to_wav16k(phrase: str, *, voice: str = "Daniel", noise_std: float = 0.0) -> bytes:
    """Synthesize spoken audio (cached `say`+`ffmpeg` on macOS, pure-Rust formant fallback)."""
    wav_bytes = _cached_say_raw_wav16k(phrase, voice, None)

    if noise_std > 0.0:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = int(wf.getframerate())
            pcm = (
                np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                / 32768.0
            )
        rng = np.random.default_rng(123)
        noisy = pcm + rng.normal(0.0, noise_std, size=pcm.shape).astype(np.float32)
        wav_bytes = _encode_wav_python(noisy, sr)
    return wav_bytes


def _run_ow1_natural_visual_concepts(rng: np.random.Generator) -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    engine = VisualConceptGroundingEngine()
    tenant = "ow1_tenant"
    classes = ("coral_stripes", "emerald_foliage", "cobalt_grid", "gold_checker")

    # Learn 3 shots per class under varied lighting & blur
    sample_img = b""
    for cls in classes:
        for shot_idx, (br, ct, br_rad, dxy) in enumerate(
            [(-10.0, 1.0, 0.2, 0), (18.0, 0.90, 0.4, 6), (-18.0, 1.12, 0.3, -6)]
        ):
            img_b = _render_natural_textured_image(
                cls, rng=rng, dx=dxy, dy=-dxy // 2, brightness=br, contrast=ct, blur_r=br_rad
            )
            if not sample_img and shot_idx == 0:
                sample_img = img_b
            engine.learn_concept_from_image(ws, img_b, concept_label=cls, tenant_id=tenant)

    # Rust vs Python descriptor parity
    d_rs = extract_visual_descriptor(sample_img, use_native=True)
    d_py = extract_visual_descriptor(sample_img, use_native=False)
    parity_cos = _cosine(d_rs, d_py)

    # Test unseen transformed samples of the 4 learned classes
    correct = 0
    total = 0
    for cls in classes:
        for t_idx in range(2):
            test_b = _render_natural_textured_image(
                cls,
                rng=rng,
                dx=(-12 if t_idx == 0 else 14),
                dy=(8 if t_idx == 0 else -8),
                brightness=(24.0 if t_idx == 0 else -22.0),
                contrast=(0.86 if t_idx == 0 else 1.14),
                blur_r=0.7,
                jpeg_q=50,
            )
            rec = engine.recognize_and_ground(
                ws, test_b, tenant_id=tenant, scene_id=f"ow1_{cls}_{t_idx}"
            )
            top_lbl = next((m.concept_label for m in rec.matches if not m.is_unknown), None)
            if top_lbl == cls:
                correct += 1
            total += 1

    # OOD rejection check on unseen class
    ood_b = _render_natural_textured_image("violet_spiral", rng=rng, brightness=5.0, jpeg_q=60)
    ood_rec = engine.recognize_and_ground(
        ws, ood_b, tenant_id=tenant, scene_id="ow1_ood", similarity_threshold=0.88
    )
    ood_rejected = (
        any(m.is_unknown for m in ood_rec.matches) and len(ood_rec.unknown_structures) > 0
    )

    acc = correct / max(1, total)
    passed = parity_cos > 0.99 and acc >= 0.85 and ood_rejected
    return RealWorldTrackSummary(
        track_id="natural_visual_concepts",
        passed=passed,
        primary_score=round(0.5 * acc + 0.3 * (1.0 if ood_rejected else 0.0) + 0.2 * parity_cos, 4),
        metrics={
            "accuracy": round(acc, 4),
            "correct": correct,
            "total": total,
            "ood_rejected": ood_rejected,
            "rust_python_cosine": round(parity_cos, 6),
        },
    )


def _run_ow2_native_speech_grounding() -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    engine = NativeSpeechGroundingEngine()
    tenant = "ow2_tenant"
    engine.seed_phonetic_priors(ws, tenant_id=tenant)

    vocab = ("turbine", "valve", "siren", "temperature")
    train_voices = ("Daniel", "Eddy (English (US))")
    test_voices = ("Albert", "Flo (English (UK))")

    sample_wav = b""
    for word in vocab:
        for v in train_voices:
            wb = _say_to_wav16k(word, voice=v)
            if not sample_wav:
                sample_wav = wb
            engine.learn_spoken_word(ws, wb, word=word, tenant_id=tenant, speaker_id=v)

    # Rust vs Python speech feature + DTW parity check
    fr_rs = extract_speech_frames(sample_wav, use_native=True)
    fr_py = extract_speech_frames(sample_wav, use_native=False)
    mid = len(fr_rs) // 2
    frame_cos = _cosine(fr_rs[mid].mfcc_cmvn, fr_py[mid].mfcc_cmvn)
    seq_a = [f.mfcc_cmvn for f in fr_rs[5:25]]
    seq_b = [f.mfcc_cmvn for f in fr_rs[10:32]]
    dtw_rs = dtw_speech_distance(seq_a, seq_b, use_native=True)
    dtw_py = dtw_speech_distance(seq_a, seq_b, use_native=False)
    dtw_diff = abs(dtw_rs - dtw_py)
    sub_rs = subsequence_dtw_best_match([f.mfcc_cmvn for f in fr_rs], seq_a, use_native=True)[0]
    sub_py = subsequence_dtw_best_match([f.mfcc_cmvn for f in fr_py], seq_a, use_native=False)[0]
    sub_diff = abs(sub_rs - sub_py)

    # Isolated cross-speaker test on unseen voices (+ gentle additive noise)
    dtw_thresh = 0.35 if using_native_speech_synth() else 0.64
    iso_correct = 0
    iso_total = 0
    for v_idx, v in enumerate(test_voices):
        for word in vocab:
            wb = _say_to_wav16k(word, voice=v, noise_std=0.004 if v_idx == 1 else 0.0)
            res = engine.recognize_speech_wav(
                ws,
                wb,
                tenant_id=tenant,
                scene_id=f"ow2_iso_{word}_{v_idx}",
                max_dtw_distance=dtw_thresh,
                commit_unknowns=False,
            )
            pred = res.hits[0].word if res.hits else ""
            if pred == word:
                iso_correct += 1
            iso_total += 1
    iso_acc = iso_correct / max(1, iso_total)

    # Continuous multi-word phrase spotting without Moonshine
    phrase_words_expected = ("turbine", "valve")
    phrase_wav = _say_to_wav16k("turbine. valve", voice="Daniel")
    phrase_res = engine.recognize_speech_wav(
        ws,
        phrase_wav,
        tenant_id=tenant,
        scene_id="ow2_phrase",
        max_dtw_distance=dtw_thresh,
        continuous=True,
        commit_unknowns=False,
    )
    spotted_words = {h.word for h in phrase_res.hits}
    phrase_recall = sum(1 for w in phrase_words_expected if w in spotted_words) / len(
        phrase_words_expected
    )

    # Unheard OOD spoken word rejection at the exact same DTW threshold
    ood_wav = _say_to_wav16k("galaxy", voice="Albert")
    ood_res = engine.recognize_speech_wav(
        ws,
        ood_wav,
        tenant_id=tenant,
        scene_id="ow2_ood",
        max_dtw_distance=dtw_thresh,
        commit_unknowns=True,
    )
    ood_rej = len(ood_res.hits) == 0 and len(ood_res.unknown_structures) >= 1

    passed = (
        frame_cos > 0.99
        and dtw_diff < 1e-3
        and sub_diff < 1e-3
        and iso_acc >= 0.75
        and phrase_recall >= 0.50
        and ood_rej
    )
    return RealWorldTrackSummary(
        track_id="native_speech_grounding",
        passed=passed,
        primary_score=round(
            0.5 * iso_acc + 0.3 * phrase_recall + 0.2 * (1.0 if ood_rej else 0.0), 4
        ),
        metrics={
            "cross_speaker_acc": round(iso_acc, 4),
            "iso_correct": iso_correct,
            "iso_total": iso_total,
            "continuous_phrase_recall": round(phrase_recall, 4),
            "spotted_words": sorted(spotted_words),
            "ood_rejected": ood_rej,
            "articulatory_tokens_sample": list(phrase_res.articulatory_sequence[:8]),
            "rust_python_frame_cos": round(frame_cos, 6),
            "rust_python_dtw_diff": round(dtw_diff, 6),
        },
    )


def _run_ow3_multimodal_dialogue_qa(rng: np.random.Generator) -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    tenant = "ow3_tenant"
    scene = "ow3_plant"

    # 1. Book curriculum
    ReadingCurriculumIngestor().ingest_book(
        "The turbine is a rotary machine. Turbine temperature must stay below 80 degrees. "
        "The valve regulates coolant flow.",
        ws,
        source_name="manual_ow3.md",
        tenant_id=tenant,
    )

    # 2. Natural visual concept learned & observed
    vis_eng = VisualConceptGroundingEngine()
    train_img = _render_natural_textured_image("coral_stripes", rng=rng)
    vis_eng.learn_concept_from_image(ws, train_img, concept_label="turbine", tenant_id=tenant)
    live_img = _render_natural_textured_image("coral_stripes", rng=rng, brightness=15.0, dx=5)
    vis_eng.recognize_and_ground(ws, live_img, tenant_id=tenant, scene_id=scene)

    # 3. Native spoken word learned & heard in live scene audio
    spk_eng = NativeSpeechGroundingEngine()
    spk_eng.seed_phonetic_priors(ws, tenant_id=tenant)
    for v in ("Daniel", "Eddy (English (US))"):
        spk_eng.learn_spoken_word(
            ws, _say_to_wav16k("turbine", voice=v), word="turbine", tenant_id=tenant, speaker_id=v
        )
    live_speech = _say_to_wav16k("turbine", voice="Daniel")
    AudioToSymbolicDeRenderer().commit_to_workspace(
        ws, live_speech, tenant_id=tenant, scene_id=scene, auto_native_speech=True
    )

    # 4. Contradictory sensor telemetry (94.5 C > 80 C)
    pkt = SensoryPacket(
        signals_1d={"turbine_temperature": [94.5] * 25},
        channels={
            "turbine_temperature": SensoryChannelSpec(
                channel_id="turbine_temperature",
                modality=ModalitySource.THERMAL,
                unit="C",
                sample_rate_hz=20.0,
            )
        },
        timestamp_s=0.1,
    )
    SensoryToSymbolicDeRenderer().commit_to_workspace(ws, pkt, tenant_id=tenant, scene_id=scene)

    # 5. Bind & verify via MultimodalKnowledgeBridge
    bridge = MultimodalKnowledgeBridge()
    bridge.commit_scene_to_book_knowledge(ws, tenant_id=tenant, scene_id=scene)
    bridge.commit_book_verification(ws, tenant_id=tenant, scene_id=scene)

    rt = MultimodalDialogueRuntime(workspace=ws, bridge=bridge)

    t1 = rt.process_text(
        "What does the sensor show about turbine?", tenant_id=tenant, scene_id=scene
    )
    t2 = rt.process_text("Are there any contradictions?", tenant_id=tenant, scene_id=scene)
    t3 = rt.process_text("What does the scene show overall?", tenant_id=tenant, scene_id=scene)
    t4 = rt.process_text("Tell me about the vortex.", tenant_id=tenant, scene_id=scene)
    t5 = rt.process_text("The valve is operational.", tenant_id=tenant, scene_id=scene)
    t6 = rt.process_speech_wav(
        _say_to_wav16k("turbine", voice="Daniel"), tenant_id=tenant, scene_id=scene
    )

    checks_ok = [
        t1.is_known and ("94.5" in t1.answer or "contradict" in t1.answer.lower()),
        t2.is_known and "contradict" in t2.answer.lower(),
        t3.is_known and ("vision" in t3.modalities_used and "sensory" in t3.modalities_used),
        (not t4.is_known) and t4.uncertainty >= 0.75,
        t5.intent == "assertion" and t5.is_known,
        t6.is_known and "turbine" in t6.query.lower() and "audio" in t6.modalities_used,
    ]
    qa_acc = sum(1 for c in checks_ok if c) / len(checks_ok)
    passed = qa_acc >= 0.85 and (not t4.is_known)
    return RealWorldTrackSummary(
        track_id="multimodal_dialogue_qa",
        passed=passed,
        primary_score=round(qa_acc, 4),
        metrics={
            "qa_accuracy": round(qa_acc, 4),
            "checks_passed": sum(1 for c in checks_ok if c),
            "checks_total": len(checks_ok),
            "abstention_correct": not t4.is_known,
            "voice_query_decoded": t6.query,
        },
    )


def _run_ow4_external_manifest_e2e(rng: np.random.Generator) -> RealWorldTrackSummary:
    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"
    if not Path(ffmpeg_bin).exists():
        raise RuntimeError("ffmpeg required for OW4 external corpus E2E")

    with tempfile.TemporaryDirectory(prefix="hbllm_ow4_") as td:
        root = Path(td)
        # 1. Book chapter
        (root / "manual.md").write_text(
            "A turbine operates at high speed. Turbine temperature must stay below 80 degrees.",
            encoding="utf-8",
        )
        # 2. Few-shot visual + speech concept subfolders
        vc_dir = root / "visual_concepts" / "turbine"
        vc_dir.mkdir(parents=True)
        (vc_dir / "shot0.jpg").write_bytes(_render_natural_textured_image("coral_stripes", rng=rng))
        (root / "scene.jpg").write_bytes(
            _render_natural_textured_image("coral_stripes", rng=rng, brightness=12.0)
        )

        sc_dir = root / "speech_concepts" / "turbine"
        sc_dir.mkdir(parents=True)
        speech_wav = _say_to_wav16k("turbine", voice="Daniel")
        (sc_dir / "daniel.wav").write_bytes(speech_wav)

        # 3. Compressed .mp3 audio file
        mp3_tmp = root / "live_say.wav"
        mp3_tmp.write_bytes(speech_wav)
        mp3_path = root / "live_audio.mp3"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(mp3_tmp),
                "-c:a",
                "libmp3lame",
                str(mp3_path),
            ],
            check=True,
        )
        mp3_tmp.unlink()

        # 4. CSV sensor telemetry
        (root / "sensors.csv").write_text(
            "t_s,turbine_temperature\n0.0,91.0\n0.1,92.5\n0.2,93.0\n",
            encoding="utf-8",
        )

        # 5. Short MP4 video clip
        fdir = root / "_frames"
        fdir.mkdir()
        for idx in range(6):
            img = Image.new("RGBA", (128, 96), (255, 255, 255, 255))
            arr = np.asarray(img, dtype=np.uint8).copy()
            x0 = 20 + idx * 5
            arr[30:54, x0 : x0 + 24] = (200, 45, 45, 255)
            Image.fromarray(arr, mode="RGBA").save(fdir / f"f_{idx:03d}.png")
        t_arr = np.arange(int(0.6 * 16000), dtype=np.float32) / 16000.0
        wav_bg = _encode_wav_python(0.5 * np.sin(2.0 * math.pi * 440.0 * t_arr), 16000)
        (fdir / "bg.wav").write_bytes(wav_bg)
        mp4_path = root / "clip.mp4"
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-framerate",
                "10",
                "-i",
                str(fdir / "f_%03d.png"),
                "-i",
                str(fdir / "bg.wav"),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-shortest",
                str(mp4_path),
            ],
            check=True,
        )
        shutil.rmtree(fdir)

        rep = evaluate_external_directory(root)

    passed = (
        rep.books_ingested == 1
        and rep.images_grounded == 1
        and rep.audios_grounded == 1
        and rep.videos_grounded == 1
        and rep.sensory_files_grounded == 1
        and rep.natural_visual_matches >= 1
        and rep.speech_utterances >= 1
        and len(rep.linked_concepts) >= 1
        and any(v.get("verdict") == "contradicts" for v in rep.verified_beliefs)
    )
    return RealWorldTrackSummary(
        track_id="external_corpus_manifest_e2e",
        passed=passed,
        primary_score=1.0 if passed else 0.0,
        metrics=rep.to_dict(),
    )


def _run_ow5_bidirectional_speech_synthesis() -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    tenant = "ow5_tenant"
    engine = NativeSpeechGroundingEngine()
    engine.seed_phonetic_priors(ws, tenant_id=tenant)

    # 1. Rust vs Python articulatory speech synthesizer parity
    toks = ("plosive_burst", "vowel_open", "nasal", "fricative_sibilant")
    w_rs = synthesize_articulatory_speech(toks, sample_rate=16000, f0_hz=135.0, use_native=True)
    w_py = synthesize_articulatory_speech(toks, sample_rate=16000, f0_hz=135.0, use_native=False)
    fr_rs = extract_speech_frames(w_rs, use_native=True)
    fr_py = extract_speech_frames(w_py, use_native=False)
    parity_dtw = dtw_speech_distance(
        [f.mfcc_cmvn for f in fr_rs], [f.mfcc_cmvn for f in fr_py], use_native=True
    )

    # 2. Spectral contrast between sibilant and back vowel
    sib_wav = synthesize_articulatory_speech(
        ("fricative_sibilant", "fricative_sibilant"), use_native=True
    )
    vow_wav = synthesize_articulatory_speech(("vowel_back", "vowel_back"), use_native=True)
    f_sib = extract_speech_frames(sib_wav, use_native=True)
    f_vow = extract_speech_frames(vow_wav, use_native=True)
    high_sib = sum(f.high_ratio for f in f_sib) / max(1, len(f_sib))
    high_vow = sum(f.high_ratio for f in f_vow) / max(1, len(f_vow))

    # 3. SoundPatch SoundOp.SPEECH synthesis + closed-loop verification
    projector = SymbolicAudioProjector()
    speech_node = SoundNode(op=SoundOp.SPEECH, id="sp_ow5", text="turbine valve")
    patch = AudioPatch(
        tenant_id=tenant,
        scene_id="ow5",
        seq=1,
        ops=(
            AudioPatchOp(
                op=AudioPatchOpType.UPSERT,
                id="ev_sp_ow5",
                node=speech_node.to_dict(),
                placement=(0.05, 0.8, 0.8, 0.0, 0.0),
            ),
        ),
        sample_rate=16000,
        duration_s=1.0,
    )
    mixed_wav = projector.synthesize_patch(patch, use_native=True, synthesize_speech=True)
    _, mixed_pcm = _decode_wav_python(mixed_wav)

    real_wav = _say_to_wav16k("turbine valve", voice="Daniel")
    abs_res = engine.verify_speech_analysis_by_synthesis(
        real_wav, ws, tenant_id=tenant, use_native=True
    )
    txt_wav = synthesize_text_speech("turbine alert", use_native=True)
    passed = (
        parity_dtw < 0.08
        and high_sib > high_vow + 0.25
        and float(np.sqrt(np.mean(mixed_pcm * mixed_pcm))) > 0.02
        and len(txt_wav) > 2000
        and abs_res.passed
    )
    return RealWorldTrackSummary(
        track_id="bidirectional_speech_synthesis",
        passed=passed,
        primary_score=round(
            min(1.0, 0.5 * abs_res.articulatory_similarity + 0.5 * (1.0 - min(1.0, parity_dtw))),
            4,
        ),
        metrics={
            "rust_python_synth_dtw": round(parity_dtw, 5),
            "sibilant_high_ratio": round(high_sib, 4),
            "vowel_high_ratio": round(high_vow, 4),
            "analysis_by_synth_art_sim": round(abs_res.articulatory_similarity, 4),
            "analysis_by_synth_dtw": round(abs_res.dtw_distance, 4),
            "analysis_by_synth_passed": abs_res.passed,
        },
    )


def _run_ow6_active_curiosity_and_skill(rng: np.random.Generator) -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    tenant = "ow6_tenant"
    scene = "ow6_scene"

    ReadingCurriculumIngestor().ingest_book(
        "The cobalt gear regulates pressure. A turbine is a rotary machine.",
        ws,
        source_name="manual_ow6.md",
        tenant_id=tenant,
    )

    # 1. Unknown visual object + co-occurring OCR text -> autonomous OCR self-teaching
    unk_img = _render_natural_textured_image("cobalt_grid", rng=rng)
    vis_concepts = VisualConceptGroundingEngine()
    rec_pre = vis_concepts.recognize_and_ground(ws, unk_img, tenant_id=tenant, scene_id=scene)
    ImageToSymbolicDeRenderer().commit_to_workspace(
        ws,
        unk_img,
        tenant_id=tenant,
        scene_id=scene,
        ocr_regions=[OcrTextRegion(text="cobalt gear", bbox=(50.0, 40.0, 60.0, 24.0))],
    )

    learner = ActiveMultimodalLearner(visual_concepts=vis_concepts)
    prompts_before = learner.discover_curiosity_prompts(
        ws, tenant_id=tenant, scene_id=scene, commit_goals=True
    )
    self_out = learner.self_teach_from_cross_modal_context(ws, tenant_id=tenant, scene_id=scene)

    # Unseen shifted image of the self-taught concept must now recognize as 'cobalt_gear'
    probe_img = _render_natural_textured_image(
        "cobalt_grid", rng=rng, brightness=16.0, dx=-8, blur_r=0.6
    )
    rec_post = vis_concepts.recognize_and_ground(
        ws, probe_img, tenant_id=tenant, scene_id=f"{scene}_probe"
    )
    vis_taught_ok = any(
        (not m.is_unknown) and m.concept_label == "cobalt_gear" for m in rec_post.matches
    )

    # 2. Unknown spoken word -> interactive resolve from stored hypothesis template (no wav re-upload)
    spk = NativeSpeechGroundingEngine()
    spk.seed_phonetic_priors(ws, tenant_id=tenant)
    unk_speech_wav = _say_to_wav16k("pressure", voice="Daniel")
    spk_res_pre = spk.recognize_speech_wav(
        ws, unk_speech_wav, tenant_id=tenant, scene_id=f"{scene}_spk", commit_unknowns=True
    )
    spk_hyp_id = spk_res_pre.unknown_structures[0].structure_id
    res_out = learner.resolve_curiosity_with_label(
        ws, hypothesis_id=spk_hyp_id, label="pressure", tenant_id=tenant
    )
    spk_res_post = spk.recognize_speech_wav(
        ws, unk_speech_wav, tenant_id=tenant, scene_id=f"{scene}_spk2", commit_unknowns=False
    )
    spk_taught_ok = bool(spk_res_post.hits and spk_res_post.hits[0].word == "pressure")

    # 3. Consolidate homoiconic ISA v2 SkillNode with executable bytecode_stream
    skill = learner.consolidate_multimodal_skill(
        ws,
        skill_name="verify_cobalt_gear",
        tenant_id=tenant,
        scene_id=scene,
        target_concept="cobalt_gear",
    )
    skill_ok = (
        skill.bytecode_stream is not None
        and len(skill.bytecode_stream.get("instructions", [])) >= 4
        and any(i.get("opcode") == "EXECUTE" for i in skill.bytecode_stream["instructions"])
    )

    passed = (
        len(rec_pre.unknown_structures) >= 1
        and len(prompts_before) >= 1
        and len(self_out.learned_concept_ids) >= 1
        and vis_taught_ok
        and len(res_out.learned_concept_ids) >= 1
        and spk_taught_ok
        and skill_ok
    )
    return RealWorldTrackSummary(
        track_id="active_curiosity_self_teaching_and_skill",
        passed=passed,
        primary_score=1.0 if passed else 0.0,
        metrics={
            "prompts_discovered": len(prompts_before),
            "vis_self_taught": vis_taught_ok,
            "spk_interactive_resolved": spk_taught_ok,
            "skill_id": skill.id,
            "skill_has_bytecode": skill_ok,
        },
    )


def _run_ow7_live_streaming_multimodal(rng: np.random.Generator) -> RealWorldTrackSummary:
    from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor

    ws = HCIRWorkspaceState()
    tenant = "ow7_tenant"
    scene = "ow7_scene"
    ReadingCurriculumIngestor().ingest_book(
        "The turbine temperature must stay below 80 degrees. Cobalt gear regulates turbine speed.",
        ws,
        source_name="ow7_manual.md",
        tenant_id=tenant,
    )

    vis = VisualConceptGroundingEngine()
    spk = NativeSpeechGroundingEngine()
    for spk_voice in ("Daniel", "Eddy (English (US))"):
        spk.learn_spoken_word(
            ws,
            _say_to_wav16k("turbine", voice=spk_voice),
            word="turbine",
            tenant_id=tenant,
            speaker_id=spk_voice,
        )

    # 1. Rust vs Python StreamingSpeechVad parity on unseen speaker chunked speech
    live_wav = _say_to_wav16k("turbine", voice="Albert")
    _, spk_pcm = _decode_wav_python(live_wav)
    sil_pre = np.zeros(int(0.30 * 16000), dtype=np.float32)
    sil_post = np.zeros(int(0.50 * 16000), dtype=np.float32)
    full_f32 = np.concatenate([sil_pre, spk_pcm, sil_post])
    full_i16 = np.round(np.clip(full_f32, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()

    vad_rs = StreamingSpeechVadAdapter(use_native=True)
    vad_py = StreamingSpeechVadAdapter(use_native=False)
    segs_rs: list[dict[str, Any]] = []
    segs_py: list[dict[str, Any]] = []
    chunk_sz = 640  # 20ms mono i16
    for off in range(0, len(full_i16), chunk_sz):
        c = full_i16[off : off + chunk_sz]
        segs_rs.extend(vad_rs.push_pcm_bytes(c))
        segs_py.extend(vad_py.push_pcm_bytes(c))
    if (f_rs := vad_rs.flush()) is not None:
        segs_rs.append(f_rs)
    if (f_py := vad_py.flush()) is not None:
        segs_py.append(f_py)

    vad_parity_ok = (
        vad_rs.is_native
        and len(segs_rs) == len(segs_py)
        and len(segs_rs) >= 1
        and abs(float(segs_rs[0]["start_s"]) - float(segs_py[0]["start_s"])) <= 0.04
    )

    # 2. Live session: bounded camera frames + telemetry contradiction + streaming audio dialogue
    session = LiveMultimodalStreamSession(
        ws,
        tenant_id=tenant,
        scene_id=scene,
        config=LiveStreamConfig(
            max_camera_window=4, motion_stride_frames=3, telemetry_commit_batch=4
        ),
        visual_concepts=vis,
        speech_engine=spk,
    )

    motion_seen: list[str] = []
    self_taught_seen: list[str] = []
    for idx in range(5):
        img_bg = Image.new("RGBA", (140, 110), (245, 245, 245, 255))
        arr = np.asarray(img_bg, dtype=np.uint8).copy()
        x0 = 20 + idx * 8
        arr[35:65, x0 : x0 + 28] = (45, 90, 210, 255)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
        ocrs = [OcrTextRegion(text="cobalt gear", bbox=(float(x0), 40.0, 28.0, 20.0))]
        upd = session.ingest_camera_frame(buf.getvalue(), timestamp_s=idx * 0.1, ocr_regions=ocrs)
        motion_seen.extend(upd.motion_kinds)
        self_taught_seen.extend(upd.self_taught_labels)

    verdicts: list[str] = []
    for s_idx, temp_val in enumerate((89.0, 91.5, 93.0, 94.5)):
        t_upd = session.ingest_telemetry_sample(
            "turbine_temperature", temp_val, unit="C", timestamp_s=s_idx * 0.1
        )
        verdicts.extend(str(v.get("verdict")) for v in t_upd.verified_beliefs)

    audio_words: list[str] = []
    reply_wavs: list[str] = []
    for off in range(0, len(full_i16), chunk_sz):
        a_upd = session.ingest_audio_pcm(full_i16[off : off + chunk_sz])
        audio_words.extend(a_upd.recognized_words)
        if a_upd.reply_wav_b64:
            reply_wavs.append(a_upd.reply_wav_b64)
    fl_upd = session.flush_audio()
    audio_words.extend(fl_upd.recognized_words)
    if fl_upd.reply_wav_b64:
        reply_wavs.append(fl_upd.reply_wav_b64)

    passed = (
        vad_parity_ok
        and session.camera_window_len <= 4
        and any(m.startswith("motion_") for m in motion_seen)
        and "cobalt_gear" in self_taught_seen
        and "contradicts" in verdicts
        and "turbine" in audio_words
        and len(reply_wavs) >= 1
    )
    return RealWorldTrackSummary(
        track_id="live_streaming_multimodal_loop",
        passed=passed,
        primary_score=1.0 if passed else 0.0,
        metrics={
            "vad_native_parity": vad_parity_ok,
            "vad_segments": len(segs_rs),
            "camera_window_len": session.camera_window_len,
            "motion_kinds": sorted(set(motion_seen)),
            "self_taught_labels": sorted(set(self_taught_seen)),
            "telemetry_verdicts": sorted(set(verdicts)),
            "audio_words_recognized": audio_words,
            "voice_replies_synthesized": len(reply_wavs),
        },
    )


def run_r2_openworld_benchmark(*, seed: int = 42) -> OpenWorldBenchmarkReport:
    """Execute all 7 Pure-Native Open-World Multimodal tracks (Zero LLMs, Zero Moonshine)."""
    rng = np.random.default_rng(seed)
    tracks = {
        "natural_visual_concepts": _run_ow1_natural_visual_concepts(rng),
        "native_speech_grounding": _run_ow2_native_speech_grounding(),
        "multimodal_dialogue_qa": _run_ow3_multimodal_dialogue_qa(rng),
        "external_corpus_manifest_e2e": _run_ow4_external_manifest_e2e(rng),
        "bidirectional_speech_synthesis": _run_ow5_bidirectional_speech_synthesis(),
        "active_curiosity_self_teaching_and_skill": _run_ow6_active_curiosity_and_skill(rng),
        "live_streaming_multimodal_loop": _run_ow7_live_streaming_multimodal(rng),
    }
    return OpenWorldBenchmarkReport(
        seed=seed,
        all_passed=all(t.passed for t in tracks.values()),
        tracks=tracks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HBLLM Track R2 Open-World Multimodal Suite")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--external-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.external_dir is not None:
        ext_rep = evaluate_external_directory(args.external_dir)
        print(json.dumps(ext_rep.to_dict(), indent=2) if args.json else ext_rep.to_dict())
        return

    rep = run_r2_openworld_benchmark(seed=args.seed)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(f"Open-World R2 Benchmark (seed={rep.seed}, all_passed={rep.all_passed}):")
        for tid, ts in rep.tracks.items():
            print(
                f"  - {tid}: passed={ts.passed}, score={ts.primary_score:.4f}, metrics={ts.metrics}"
            )


__all__ = [
    "OpenWorldBenchmarkReport",
    "run_r2_openworld_benchmark",
]

if __name__ == "__main__":
    main()
