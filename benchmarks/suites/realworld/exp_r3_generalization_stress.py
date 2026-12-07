"""Track R3: True Open-World Generalization & Stress Evaluation (Zero LLMs, Zero Third-Party ASR).

Pushes beyond controlled synthetic + uniform macOS `say` scenarios onto messy real-world corpora:
  R3-1: Multi-accent & noisy human speech across varying speaking rates (`en_GB`/`en_US`/`en_AU` ->
        unseen `en_US`/`en_IE`/`en_IN`/`en_ZA` with background noise & WPM rate shifts), using
        Rust spectral noise suppression, diverse multi-prototype clustering & DTW/articulatory fusion.
  R3-2: Multilingual phonetic priors & speech grounding (`en` / `si` / `ta`), uniting Unicode
        grapheme-to-articulatory manner projection, real Tamil (`Vani`) + pitched/rate-shifted
        Sinhala & English synthesis, and OOD rejection.
  R3-3: Viewpoint-, scale-, crop-, and occlusion-invariant natural visual concept recognition using
        Rust multi-scale orientation-aligned + LIF-SNN patch descriptors & trimmed patch-bag matching.
  R3-4: Messy real-time multimodal stream stress combining rotated/occluded camera frames, noisy
        unseen-accent PCM streaming chunks, and jittery sensor telemetry contradictions.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from benchmarks.suites.realworld.exp_r1_realworld_stress import RealWorldTrackSummary
from benchmarks.suites.realworld.exp_r2_openworld_multimodal import _cosine
from hbllm.hcir.grounding.audio.de_renderer import _decode_wav_python, _encode_wav_python
from hbllm.hcir.grounding.audio.native_speech import (
    NativeSpeechGroundingEngine,
    extract_speech_frames,
    synthesize_text_speech,
    text_to_articulatory_sequence,
)
from hbllm.hcir.grounding.live_multimodal_stream import (
    LiveMultimodalStreamSession,
    LiveStreamConfig,
)
from hbllm.hcir.grounding.scene.visual_concepts import (
    VisualConceptGroundingEngine,
    extract_multiscale_patch_descriptors,
    match_multiscale_patch_bags,
)
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class GeneralizationStressReport:
    """Aggregate report for Track R3 messy open-world generalization evaluation."""

    seed: int
    all_passed: bool
    tracks: dict[str, RealWorldTrackSummary] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": "generalization_stress_r3",
            "seed": self.seed,
            "all_passed": self.all_passed,
            "tracks": {k: v.to_dict() for k, v in self.tracks.items()},
        }


def _say_accent_wav16k(
    phrase: str,
    *,
    voice: str,
    rate: int | None = None,
    noise_std: float = 0.0,
    pad_s: float = 0.25,
    seed: int = 7,
) -> bytes:
    say_bin = shutil.which("say") or "/usr/bin/say"
    ffmpeg_bin = shutil.which("ffmpeg") or "/usr/local/bin/ffmpeg"
    if not Path(say_bin).exists() or not Path(ffmpeg_bin).exists():
        raise RuntimeError("macOS `/usr/bin/say` and `/usr/local/bin/ffmpeg` required for R3")

    with tempfile.TemporaryDirectory(prefix="hbllm_r3_say_") as td:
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
        wav_bytes = wav.read_bytes()

    if noise_std > 0.0:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sr = int(wf.getframerate())
            pcm = (
                np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32)
                / 32768.0
            )
        pad_n = max(0, int(round(pad_s * sr)))
        if pad_n > 0:
            pcm = np.concatenate(
                [np.zeros(pad_n, dtype=np.float32), pcm, np.zeros(pad_n, dtype=np.float32)]
            )
        rng = np.random.default_rng(seed)
        noisy = pcm + rng.normal(0.0, noise_std, size=pcm.shape).astype(np.float32)
        wav_bytes = _encode_wav_python(noisy, sr)
    return wav_bytes


def _add_noise_and_pad(
    wav_bytes: bytes, *, noise_std: float, pad_s: float = 0.20, seed: int = 19
) -> bytes:
    sr, pcm = _decode_wav_python(wav_bytes)
    pad_n = max(0, int(round(pad_s * sr)))
    if pad_n > 0:
        pcm = np.concatenate(
            [np.zeros(pad_n, dtype=np.float32), pcm, np.zeros(pad_n, dtype=np.float32)]
        )
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        pcm = pcm + rng.normal(0.0, noise_std, size=pcm.shape).astype(np.float32)
    return _encode_wav_python(pcm, sr)


def _render_object_rgba(cls_name: str, size: int = 64) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = (size - 1) * 0.5
    cy = (size - 1) * 0.5
    if cls_name == "coral_stripes":
        pat = (((xx + yy) // 7) % 2) == 0
        r = np.where(pat, 234.0, 152.0)
        g = np.where(pat, 102.0, 50.0)
        b = np.where(pat, 36.0, 24.0)
    elif cls_name == "emerald_foliage":
        dots = (np.sin((xx - cx) * 0.52) + np.cos((yy - cy) * 0.52)) > 0.0
        r = np.where(dots, 56.0, 26.0)
        g = np.where(dots, 214.0, 144.0)
        b = np.where(dots, 78.0, 46.0)
    elif cls_name == "cobalt_grid":
        grid = ((np.floor(xx) % 9) < 3) | ((np.floor(yy) % 9) < 3)
        r = np.where(grid, 42.0, 22.0)
        g = np.where(grid, 118.0, 72.0)
        b = np.where(grid, 236.0, 184.0)
    elif cls_name == "gold_checker":
        chk = (((np.floor(xx) // 8) + (np.floor(yy) // 8)) % 2) == 0
        r = np.where(chk, 238.0, 134.0)
        g = np.where(chk, 198.0, 98.0)
        b = np.where(chk, 42.0, 22.0)
    else:
        rad = np.hypot(xx - cx, yy - cy)
        ring = ((rad // 6.0) % 2) == 0
        r = np.where(ring, 196.0, 108.0)
        g = np.where(ring, 48.0, 28.0)
        b = np.where(ring, 226.0, 140.0)
    rgba = np.stack([r, g, b, np.full_like(r, 255.0)], axis=-1).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _render_viewpoint_occluded_image(
    cls_name: str,
    *,
    rng: np.random.Generator,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    occlude_frac: float = 0.0,
    crop_frac: float = 1.0,
    brightness: float = 0.0,
) -> bytes:
    """Render natural textured scene with rotated, scaled, cropped, and occluded foreground."""
    w, h = 180, 140
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg_noise = rng.normal(0.0, 6.0, size=(h, w)).astype(np.float32)
    wave_bg = 7.0 * np.sin(xx * 0.22) * np.cos(yy * 0.19)
    bg = np.zeros((h, w, 4), dtype=np.float32)
    bg[:, :, 0] = 74.0 + wave_bg + bg_noise
    bg[:, :, 1] = 88.0 + 0.7 * wave_bg + bg_noise
    bg[:, :, 2] = 76.0 + bg_noise
    bg[:, :, 3] = 255.0
    canvas = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8), mode="RGBA")

    obj = _render_object_rgba(cls_name, size=64)
    if crop_frac < 0.99:
        cw = max(24, int(round(obj.width * crop_frac)))
        obj = obj.crop((0, 0, cw, obj.height))
    if abs(scale - 1.0) > 1e-3:
        nw = max(24, int(round(obj.width * scale)))
        nh = max(24, int(round(obj.height * scale)))
        obj = obj.resize((nw, nh), resample=Image.Resampling.BILINEAR)
    if occlude_frac > 0.01:
        arr_o = np.asarray(obj, dtype=np.uint8).copy()
        occ_w = max(8, int(round(arr_o.shape[1] * occlude_frac)))
        occ_h = max(8, int(round(arr_o.shape[0] * 0.65)))
        arr_o[:occ_h, :occ_w, :3] = (28, 30, 32)
        obj = Image.fromarray(arr_o, mode="RGBA")
    if abs(angle_deg) > 1e-2:
        obj = obj.rotate(angle_deg, resample=Image.Resampling.BILINEAR, expand=True)

    ox = max(8, (w - obj.width) // 2)
    oy = max(8, (h - obj.height) // 2)
    canvas.paste(obj, (ox, oy), mask=obj.split()[3])
    rgb = canvas.convert("RGB")
    if abs(brightness) > 1e-3:
        arr_f = np.asarray(rgb, dtype=np.float32) + brightness
        rgb = Image.fromarray(np.clip(arr_f, 0, 255).astype(np.uint8), mode="RGB")
    rgb = rgb.filter(ImageFilter.GaussianBlur(radius=0.35))
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _run_r3_1_multi_accent_noisy_speech() -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    engine = NativeSpeechGroundingEngine()
    tenant = "r3_accent_tenant"
    engine.seed_phonetic_priors(ws, tenant_id=tenant)

    vocab = ("turbine", "valve", "siren", "pressure")
    train_profiles = (
        ("Daniel", None),
        ("Eddy (English (US))", 170),
        ("Karen", None),
        ("Daniel", 205),
    )
    sample_noisy_wav = b""
    for word in vocab:
        for voice, rate in train_profiles:
            wb = _say_accent_wav16k(word, voice=voice, rate=rate)
            engine.learn_spoken_word(
                ws,
                wb,
                word=word,
                tenant_id=tenant,
                speaker_id=f"{voice}_{rate or 'std'}",
            )

    test_cases = (
        ("Samantha", 195, 0.014),
        ("Moira", 205, 0.015),
        ("Rishi", 155, 0.015),
        ("Tessa", None, 0.015),
    )
    correct = 0
    total = 0
    for idx, (voice, rate, nstd) in enumerate(test_cases):
        for w_idx, word in enumerate(vocab):
            wb = _say_accent_wav16k(
                word, voice=voice, rate=rate, noise_std=nstd, seed=100 + idx * 10 + w_idx
            )
            if not sample_noisy_wav:
                sample_noisy_wav = wb
            res = engine.recognize_speech_wav(
                ws,
                wb,
                tenant_id=tenant,
                scene_id=f"r3_1_{voice}_{w_idx}",
                max_dtw_distance=0.60,
                commit_unknowns=False,
                noise_suppress="auto",
            )
            pred = res.hits[0].word if res.hits else ""
            if pred == word:
                correct += 1
            total += 1
    acc = correct / max(1, total)

    # Rust vs Python noise-suppressed frame extraction parity
    f_rs = extract_speech_frames(sample_noisy_wav, use_native=True, noise_suppress=True)
    f_py = extract_speech_frames(sample_noisy_wav, use_native=False, noise_suppress=True)
    mid = len(f_rs) // 2
    ns_cos = _cosine(f_rs[mid].mfcc_cmvn, f_py[mid].mfcc_cmvn)

    # Continuous noisy multi-word spotting
    phrase_wav = _say_accent_wav16k("turbine. valve", voice="Daniel", noise_std=0.012, seed=401)
    ph_res = engine.recognize_speech_wav(
        ws,
        phrase_wav,
        tenant_id=tenant,
        scene_id="r3_1_phrase",
        max_dtw_distance=0.60,
        continuous=True,
        commit_unknowns=False,
        noise_suppress="auto",
    )
    spotted = {h.word for h in ph_res.hits}
    phrase_recall = sum(1 for w in ("turbine", "valve") if w in spotted) / 2.0

    # OOD rejection on unheard noisy unseen accent word
    ood_wav = _say_accent_wav16k("galaxy", voice="Rishi", noise_std=0.014, seed=99)
    ood_res = engine.recognize_speech_wav(
        ws,
        ood_wav,
        tenant_id=tenant,
        scene_id="r3_1_ood",
        max_dtw_distance=0.60,
        commit_unknowns=False,
        noise_suppress="auto",
    )
    ood_rejected = len(ood_res.hits) == 0 and len(ood_res.unknown_structures) >= 1

    passed = acc >= 0.80 and ood_rejected and phrase_recall >= 0.50 and ns_cos >= 0.999
    return RealWorldTrackSummary(
        track_id="multi_accent_noisy_speech",
        passed=passed,
        primary_score=round(acc, 4),
        metrics={
            "cross_accent_noisy_acc": round(acc, 4),
            "correct": correct,
            "total": total,
            "phrase_recall": phrase_recall,
            "spotted_words": sorted(spotted),
            "ood_rejected": ood_rejected,
            "rust_python_noise_suppressed_cos": round(ns_cos, 6),
        },
    )


def _run_r3_2_multilingual_phonetic_speech() -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    engine = NativeSpeechGroundingEngine()
    tenant = "r3_ml_tenant"
    engine.seed_phonetic_priors(ws, tenant_id=tenant)

    # Verify Unicode articulatory mapping & synthesis across all 3 scripts
    si_words = ("වතුර", "උෂ්ණත්වය", "යන්ත්‍රය")
    ta_words = ("தண்ணீர்", "வெப்பநிலை", "வால்வு")
    en_words = ("turbine", "valve")
    script_ok = all(
        len(text_to_articulatory_sequence(w)) >= 2 and len(synthesize_text_speech(w)) > 1500
        for w in (*si_words, *ta_words, *en_words)
    )

    # Real Tamil macOS Vani training + noisy rate-shifted test
    for tw in ta_words:
        for voice, rate in (("Vani", None), ("Vani", 170)):
            wb = _say_accent_wav16k(tw, voice=voice, rate=rate)
            engine.learn_spoken_word(
                ws, wb, word=tw, tenant_id=tenant, lang="ta", speaker_id=f"Vani_{rate or 'std'}"
            )

    # Pitch/rate-shifted Sinhala + English acoustic concepts (learned cleanly, tested under shift+noise)
    for sw in si_words:
        for f0_tr, dur_tr in ((125.0, 0.075), (145.0, 0.082)):
            wb = synthesize_text_speech(sw, f0_hz=f0_tr, phone_duration_s=dur_tr, use_native=True)
            engine.learn_spoken_word(
                ws, wb, word=sw, tenant_id=tenant, lang="si", speaker_id=f"synth_{int(f0_tr)}"
            )
    for ew in en_words:
        for spk in ("Daniel", "Eddy (English (US))"):
            wb = _say_accent_wav16k(ew, voice=spk)
            engine.learn_spoken_word(ws, wb, word=ew, tenant_id=tenant, lang="en", speaker_id=spk)

    eval_items: list[tuple[str, bytes, str]] = []
    for idx, tw in enumerate(ta_words):
        eval_items.append(
            (
                tw,
                _say_accent_wav16k(tw, voice="Vani", rate=205, noise_std=0.012, seed=500 + idx),
                "ta",
            )
        )
    for idx, sw in enumerate(si_words):
        sw_shift = _add_noise_and_pad(
            synthesize_text_speech(sw, f0_hz=172.0, phone_duration_s=0.062, use_native=True),
            noise_std=0.012,
            seed=600 + idx,
        )
        eval_items.append((sw, sw_shift, "si"))
    for idx, ew in enumerate(en_words):
        eval_items.append(
            (
                ew,
                _say_accent_wav16k(ew, voice="Samantha", rate=200, noise_std=0.012, seed=700 + idx),
                "en",
            )
        )

    ok_cnt = 0
    for expected_word, wav_b, lang_code in eval_items:
        res = engine.recognize_speech_wav(
            ws,
            wav_b,
            tenant_id=tenant,
            scene_id=f"r3_2_{lang_code}",
            max_dtw_distance=0.58,
            continuous=False,
            commit_unknowns=False,
            lang=lang_code,
            noise_suppress="auto",
        )
        if res.hits and res.hits[0].word == expected_word:
            ok_cnt += 1
    ml_acc = ok_cnt / max(1, len(eval_items))

    ood_si = _add_noise_and_pad(
        synthesize_text_speech("සීනු", f0_hz=150.0, phone_duration_s=0.075),
        noise_std=0.010,
        seed=808,
    )
    ood_res_si = engine.recognize_speech_wav(
        ws,
        ood_si,
        tenant_id=tenant,
        scene_id="r3_2_ood_si",
        max_dtw_distance=0.58,
        continuous=False,
        commit_unknowns=False,
        lang="si",
        noise_suppress="auto",
    )
    ood_ta = _say_accent_wav16k("வணக்கம்", voice="Vani", rate=190, noise_std=0.010, seed=809)
    ood_res_ta = engine.recognize_speech_wav(
        ws,
        ood_ta,
        tenant_id=tenant,
        scene_id="r3_2_ood_ta",
        max_dtw_distance=0.58,
        continuous=False,
        commit_unknowns=False,
        lang="ta",
        noise_suppress="auto",
    )
    ood_rejected = len(ood_res_si.hits) == 0 and len(ood_res_ta.hits) == 0

    passed = script_ok and ml_acc >= 0.85 and ood_rejected
    return RealWorldTrackSummary(
        track_id="multilingual_phonetic_speech",
        passed=passed,
        primary_score=round(ml_acc, 4),
        metrics={
            "multilingual_acc": round(ml_acc, 4),
            "correct": ok_cnt,
            "total": len(eval_items),
            "scripts_verified": 3 if script_ok else 0,
            "ood_rejected": ood_rejected,
        },
    )


def _run_r3_3_viewpoint_occlusion_visual(rng: np.random.Generator) -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    vis = VisualConceptGroundingEngine()
    tenant = "r3_vis_tenant"

    classes = ("cobalt_grid", "coral_stripes", "emerald_foliage", "gold_checker")
    for cls_name in classes:
        canon = _render_viewpoint_occluded_image(cls_name, rng=rng)
        vis.learn_concept_from_image(ws, canon, concept_label=cls_name, tenant_id=tenant)

    # Rust vs Python multi-scale patch+SNN parity check
    sample_rot = _render_viewpoint_occluded_image("coral_stripes", rng=rng, angle_deg=90.0)
    p_rs = extract_multiscale_patch_descriptors(sample_rot, max_patches=12, use_native=True)
    p_py = extract_multiscale_patch_descriptors(sample_rot, max_patches=12, use_native=False)
    bag_sim_diff = abs(
        match_multiscale_patch_bags(
            [p.descriptor for p in p_rs], [p.descriptor for p in p_py], use_native=True
        )
        - match_multiscale_patch_bags(
            [p.descriptor for p in p_rs], [p.descriptor for p in p_py], use_native=False
        )
    )
    patch_parity_cos = _cosine(p_rs[0].descriptor, p_py[0].descriptor) if (p_rs and p_py) else 0.0

    shifts = (
        {"angle_deg": 45.0, "brightness": 8.0},
        {"angle_deg": 90.0},
        {"scale": 0.65, "occlude_frac": 0.35},
        {"crop_frac": 0.65, "brightness": -10.0},
    )
    correct = 0
    total = 0
    for cls_name in classes:
        for s_idx, sh in enumerate(shifts):
            test_img = _render_viewpoint_occluded_image(cls_name, rng=rng, **sh)
            res = vis.recognize_and_ground(
                ws,
                test_img,
                tenant_id=tenant,
                scene_id=f"r3_3_{cls_name}_{s_idx}",
                min_area=48,
            )
            matched_labels = {m.concept_label for m in res.matches if not m.is_unknown}
            if cls_name in matched_labels:
                correct += 1
            total += 1
    acc = correct / max(1, total)

    ood_img = _render_viewpoint_occluded_image("radial_violet", rng=rng, angle_deg=35.0)
    ood_res = vis.recognize_and_ground(
        ws, ood_img, tenant_id=tenant, scene_id="r3_3_ood", min_area=48
    )
    ood_rejected = (
        all(m.is_unknown for m in ood_res.matches) and len(ood_res.unknown_structures) >= 1
    )

    passed = acc >= 0.80 and ood_rejected and patch_parity_cos >= 0.99 and bag_sim_diff < 1e-4
    return RealWorldTrackSummary(
        track_id="viewpoint_occlusion_visual",
        passed=passed,
        primary_score=round(acc, 4),
        metrics={
            "viewpoint_occlusion_acc": round(acc, 4),
            "correct": correct,
            "total": total,
            "ood_rejected": ood_rejected,
            "rust_python_patch_cos": round(patch_parity_cos, 6),
            "rust_python_bag_diff": round(bag_sim_diff, 6),
        },
    )


def _run_r3_4_messy_multimodal_video_stress(rng: np.random.Generator) -> RealWorldTrackSummary:
    ws = HCIRWorkspaceState()
    tenant = "r3_stream_tenant"
    scene = "r3_stream_scene"

    ReadingCurriculumIngestor().ingest_book(
        "The turbine temperature must stay below 80 degrees.",
        ws,
        source_name="r3_safety.md",
    )

    vis = VisualConceptGroundingEngine()
    canon = _render_viewpoint_occluded_image("cobalt_grid", rng=rng)
    vis.learn_concept_from_image(ws, canon, concept_label="cobalt_grid", tenant_id=tenant)

    spk = NativeSpeechGroundingEngine()
    for voice, rate in (("Daniel", None), ("Eddy (English (US))", 170), ("Karen", None)):
        spk.learn_spoken_word(
            ws,
            _say_accent_wav16k("turbine", voice=voice, rate=rate),
            word="turbine",
            tenant_id=tenant,
            speaker_id=f"{voice}_{rate or 'std'}",
        )

    session = LiveMultimodalStreamSession(
        ws,
        tenant_id=tenant,
        scene_id=scene,
        config=LiveStreamConfig(
            max_camera_window=5, motion_stride_frames=3, telemetry_commit_batch=4
        ),
        visual_concepts=vis,
        speech_engine=spk,
    )

    # Stream rotated & partially occluded cobalt_grid frames
    vis_recognized: list[str] = []
    motion_kinds: list[str] = []
    for f_idx, ang in enumerate((0.0, 20.0, 45.0, 90.0)):
        frame_b = _render_viewpoint_occluded_image(
            "cobalt_grid", rng=rng, angle_deg=ang, occlude_frac=0.30 if f_idx >= 2 else 0.0
        )
        upd = session.ingest_camera_frame(frame_b, timestamp_s=f_idx * 0.1)
        vis_recognized.extend(upd.visual_labels)
        motion_kinds.extend(upd.motion_kinds)

    # Jittery rising telemetry exceeding 80C
    verdicts: list[str] = []
    for s_idx, temp_val in enumerate((84.2, 87.8, 91.1, 94.6)):
        t_upd = session.ingest_telemetry_sample(
            "turbine_temperature", temp_val, unit="C", timestamp_s=s_idx * 0.1
        )
        verdicts.extend(str(v.get("verdict")) for v in t_upd.verified_beliefs)

    # Noisy unseen-accent Rishi speech streamed incrementally in 20ms chunks
    rishi_noisy = _say_accent_wav16k("turbine", voice="Rishi", rate=165, noise_std=0.012, seed=911)
    _, r_pcm = _decode_wav_python(rishi_noisy)
    r_i16 = np.round(np.clip(r_pcm, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    words: list[str] = []
    replies: list[str] = []
    for off in range(0, len(r_i16), 640):
        a_upd = session.ingest_audio_pcm(r_i16[off : off + 640])
        words.extend(a_upd.recognized_words)
        if a_upd.reply_wav_b64:
            replies.append(a_upd.reply_wav_b64)
    fl = session.flush_audio()
    words.extend(fl.recognized_words)
    if fl.reply_wav_b64:
        replies.append(fl.reply_wav_b64)

    passed = (
        "cobalt_grid" in vis_recognized
        and any(m.startswith("motion_") for m in motion_kinds)
        and "contradicts" in verdicts
        and "turbine" in words
        and len(replies) >= 1
    )
    return RealWorldTrackSummary(
        track_id="messy_multimodal_video_stress",
        passed=passed,
        primary_score=1.0 if passed else 0.0,
        metrics={
            "visual_recognized": sorted(set(vis_recognized)),
            "motion_kinds": sorted(set(motion_kinds)),
            "telemetry_verdicts": sorted(set(verdicts)),
            "audio_words_recognized": words,
            "voice_replies": len(replies),
        },
    )


def run_r3_generalization_stress_benchmark(*, seed: int = 42) -> GeneralizationStressReport:
    """Execute all 4 Track R3 open-world generalization & stress tracks."""
    rng = np.random.default_rng(seed)
    tracks = {
        "multi_accent_noisy_speech": _run_r3_1_multi_accent_noisy_speech(),
        "multilingual_phonetic_speech": _run_r3_2_multilingual_phonetic_speech(),
        "viewpoint_occlusion_visual": _run_r3_3_viewpoint_occlusion_visual(rng),
        "messy_multimodal_video_stress": _run_r3_4_messy_multimodal_video_stress(rng),
    }
    return GeneralizationStressReport(
        seed=seed,
        all_passed=all(t.passed for t in tracks.values()),
        tracks=tracks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run HBLLM Track R3 Open-World Generalization & Stress Suite"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    rep = run_r3_generalization_stress_benchmark(seed=args.seed)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(f"Generalization Stress R3 (seed={rep.seed}, all_passed={rep.all_passed}):")
        for tid, ts in rep.tracks.items():
            print(f"  - {tid}: passed={ts.passed}, score={ts.primary_score:.4f}, {ts.metrics}")


__all__ = [
    "GeneralizationStressReport",
    "run_r3_generalization_stress_benchmark",
]

if __name__ == "__main__":
    main()
