"""Unit & Stress Tests for Track R3: Noisy/Multi-Accent en/si/ta Speech & Viewpoint/Occlusion Vision."""

from __future__ import annotations

import numpy as np

from benchmarks.suites.realworld.exp_r3_generalization_stress import (
    _add_noise_and_pad,
    _render_viewpoint_occluded_image,
    run_r3_generalization_stress_benchmark,
)
from hbllm.hcir.grounding.audio.native_speech import (
    extract_speech_frames,
    synthesize_text_speech,
    text_to_articulatory_sequence,
)
from hbllm.hcir.grounding.scene.visual_concepts import (
    extract_multiscale_patch_descriptors,
    match_multiscale_patch_bags,
)


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return float(dot / max(1e-9, na * nb))


def test_rust_python_noise_suppressed_speech_and_en_si_ta_parity() -> None:
    # Multilingual phonetic script projection + synthesis across en / si / ta
    for word in ("turbine", "වතුර", "උෂ්ණත්වය", "தண்ணீர்", "வெப்பநிலை"):
        seq = text_to_articulatory_sequence(word)
        assert len(seq) >= 2
        wav_rs = synthesize_text_speech(word, use_native=True)
        wav_py = synthesize_text_speech(word, use_native=False)
        assert len(wav_rs) > 1500 and len(wav_py) > 1500

    noisy = _add_noise_and_pad(
        synthesize_text_speech("turbine", f0_hz=145.0, use_native=True),
        noise_std=0.025,
        seed=77,
    )
    fr_rs = extract_speech_frames(noisy, use_native=True, noise_suppress=True)
    fr_py = extract_speech_frames(noisy, use_native=False, noise_suppress=True)
    assert len(fr_rs) == len(fr_py) >= 20
    mid = len(fr_rs) // 2
    assert _cosine(fr_rs[mid].mfcc_cmvn, fr_py[mid].mfcc_cmvn) > 0.999


def test_rust_python_multiscale_patch_snn_viewpoint_and_occlusion_invariance() -> None:
    rng = np.random.default_rng(55)
    base_img = _render_viewpoint_occluded_image("coral_stripes", rng=rng)
    rot_occ_img = _render_viewpoint_occluded_image(
        "coral_stripes", rng=rng, angle_deg=90.0, scale=0.75, occlude_frac=0.35
    )
    diff_img = _render_viewpoint_occluded_image("cobalt_grid", rng=rng)

    p_rs = extract_multiscale_patch_descriptors(rot_occ_img, max_patches=12, use_native=True)
    p_py = extract_multiscale_patch_descriptors(rot_occ_img, max_patches=12, use_native=False)
    assert len(p_rs) == len(p_py) >= 4
    assert _cosine(p_rs[0].descriptor, p_py[0].descriptor) > 0.999
    assert len(p_rs[0].spike_rates) == 8

    p_base = extract_multiscale_patch_descriptors(base_img, max_patches=12, use_native=True)
    p_diff = extract_multiscale_patch_descriptors(diff_img, max_patches=12, use_native=True)

    sim_same = match_multiscale_patch_bags(
        [p.descriptor for p in p_rs], [p.descriptor for p in p_base], use_native=True
    )
    sim_same_py = match_multiscale_patch_bags(
        [p.descriptor for p in p_rs], [p.descriptor for p in p_base], use_native=False
    )
    sim_diff = match_multiscale_patch_bags(
        [p.descriptor for p in p_diff], [p.descriptor for p in p_base], use_native=True
    )
    assert abs(sim_same - sim_same_py) < 1e-4
    assert sim_same > sim_diff + 0.10


def test_r3_generalization_stress_suite_passes() -> None:
    rep = run_r3_generalization_stress_benchmark(seed=42)
    assert rep.all_passed, f"R3 failed tracks: {[k for k, v in rep.tracks.items() if not v.passed]}"
