"""Tests for Track R1 real-world robustness across Vision, Audio, Sensory, Video MP4, and External Corpora."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from benchmarks.suites.realworld import (
    evaluate_external_directory,
    run_r1_realworld_stress_benchmark,
)
from benchmarks.suites.realworld.exp_r1_realworld_stress import (
    _apply_reverb_and_noise,
    _degrade_image_jpeg,
    _encode_mp4_from_frames_and_wav,
    _render_textured_pan_frame,
)
from hbllm.hcir.grounding.audio import AudioHypothesisCommitter, AudioToSymbolicDeRenderer
from hbllm.hcir.grounding.audio.de_renderer import _encode_wav_python
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import SensoryChannelSpec, SensoryPacket
from hbllm.hcir.grounding.motion import SynchronizedAVDeRenderer, demux_video_container
from hbllm.hcir.grounding.scene import ImageToSymbolicDeRenderer, extract_ocr_regions_tesseract
from hbllm.hcir.grounding.sensory import SensoryToSymbolicDeRenderer
from hbllm.hcir.nodes import EventNode, NodeLifecycle, PhysicalEntityNode, WorldVariableNode
from hbllm.hcir.workspace import HCIRWorkspaceState


def _font(size: int = 24) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract binary not installed")
def test_realworld_illumination_normalization_and_tesseract_ocr() -> None:
    """Real Tesseract OCR + quadratic illumination normalization recover shaded JPEG diagrams."""
    rng = np.random.default_rng(7)
    img = Image.new("RGB", (360, 210), (240, 244, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([45, 35, 165, 120], fill=(32, 92, 210))
    draw.text((55, 145), "TURBINE", fill=(15, 23, 42), font=_font(24))
    jpeg_bytes = _degrade_image_jpeg(img, rng=rng)

    ocr = extract_ocr_regions_tesseract(jpeg_bytes, min_confidence=0.4)
    assert any("TURBINE" in r.text.upper() for r in ocr)

    ws = HCIRWorkspaceState()
    res = ImageToSymbolicDeRenderer().de_render(
        jpeg_bytes,
        tenant_id="t_rw_v",
        scene_id="sc_rw_v",
        color_tolerance=40,
        min_area=300,
        normalize_illumination=True,
        auto_ocr=True,
    )
    ws.commit_operations(res.operations, author="test_rw_vis", tenant_id="t_rw_v")
    assert any(
        isinstance(n, PhysicalEntityNode)
        and n.entity_type == "visual_text"
        and "TURBINE" in str(n.properties.get("text") or "").upper()
        for n in ws.graph.all_nodes()
    )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg binary not installed")
def test_realworld_reverb_noise_floor_sensory_nans_and_mp4_pan(tmp_path: Path) -> None:
    """Verify SNR=10dB reverb audio, NaN sensory dropouts, and ffmpeg H.264 MP4 pan recovery."""
    rng = np.random.default_rng(11)
    sr = 16000
    t = np.arange(int(sr * 1.1), dtype=np.float32) / float(sr)
    clean = np.zeros_like(t)
    mask = (t >= 0.15) & (t < 0.70)
    clean[mask] = 0.6 * np.sin(2.0 * np.pi * 520.0 * (t[mask] - 0.15))
    noisy_wav = _encode_wav_python(_apply_reverb_and_noise(clean, sr=sr, snr_db=10.0, rng=rng), sr)

    ws_a = HCIRWorkspaceState()
    aud_res = AudioToSymbolicDeRenderer().de_render(
        noisy_wav,
        tenant_id="t_rw_a",
        scene_id="sc_rw_a",
        energy_threshold=0.03,
        min_duration_s=0.05,
        commit_mode="hypothesis_only",
        adaptive_noise_floor=True,
    )
    ws_a.commit_operations(aud_res.operations, author="test_rw_aud", tenant_id="t_rw_a")
    promo = AudioHypothesisCommitter().commit_promotions(
        ws_a, tenant_id="t_rw_a", scene_id="sc_rw_a", min_confidence=0.55
    )
    assert promo.promoted_event_ids

    # Sensory NaN/Inf dropouts
    ws_s = HCIRWorkspaceState()
    vals = [20.0 + 0.5 * i for i in range(40)]
    vals[0] = float("nan")
    vals[15] = float("inf")
    vals[-1] = float("nan")
    sen_res = SensoryToSymbolicDeRenderer().de_render(
        SensoryPacket(
            signals_1d={"ch_nan": vals},
            channels={
                "ch_nan": SensoryChannelSpec(
                    channel_id="ch_nan",
                    modality=ModalitySource.THERMAL,
                    unit="C",
                    sample_rate_hz=20.0,
                )
            },
            timestamp_s=1.0,
        ),
        tenant_id="t_rw_s",
        scene_id="sc_rw_s",
    )
    ws_s.commit_operations(sen_res.operations, author="test_rw_sen", tenant_id="t_rw_s")
    var = ws_s.graph.get_node("var_sc_rw_s_ch_nan")
    assert isinstance(var, WorldVariableNode) and math.isfinite(float(var.value))

    # Real ffmpeg MP4 + camera pan compensation + synchronized WAV
    frames = [
        _render_textured_pan_frame(
            w=320,
            h=180,
            cam_x=3.5 * i,
            cam_y=0.0,
            world_objects=[
                (90.0, 55.0, 26.0, 26.0, (235, 165, 25), "rect"),
                (60.0 + 13.0 * i, 120.0, 26.0, 26.0, (35, 195, 135), "ellipse"),
            ],
            brightness_bias=2.0 * i,
            rng=rng,
        )
        for i in range(8)
    ]
    mp4_path = _encode_mp4_from_frames_and_wav(
        frames, noisy_wav, fps=10.0, out_mp4=tmp_path / "pan_clip.mp4"
    )
    av_pkt = demux_video_container(mp4_path, fps=10.0, sample_rate=sr, scene_id="sc_mp4")
    ws_m = HCIRWorkspaceState()
    av_res = SynchronizedAVDeRenderer().de_render_and_commit(
        ws_m,
        av_pkt,
        tenant_id="t_rw_m",
        scene_id="sc_mp4",
        normalize_illumination=True,
        compensate_camera_motion=True,
        adaptive_noise_floor=True,
    )
    kinds = {
        n.event_kind
        for n in ws_m.graph.all_nodes()
        if isinstance(n, EventNode)
        and n.scope.tenant_id == "t_rw_m"
        and n.lifecycle != NodeLifecycle.FORGOTTEN
        and n.event_kind.startswith("motion_")
    }
    assert "motion_rest" in kinds and "motion_translate" in kinds
    assert av_res.correlations_count >= 1


@pytest.mark.skipif(
    shutil.which("tesseract") is None or shutil.which("ffmpeg") is None,
    reason="tesseract and ffmpeg binaries required",
)
def test_r1_realworld_benchmark_and_external_directory_runner(tmp_path: Path) -> None:
    """All 5 Track R1 real-world stress tracks pass and external directory ingestion works E2E."""
    rep = run_r1_realworld_stress_benchmark(seed=42)
    assert rep.all_passed is True
    for tid in (
        "visual_realworld",
        "audio_realworld",
        "video_mp4_realworld",
        "sensory_realworld",
        "multichapter_book_grounding",
    ):
        assert rep.tracks[tid].passed is True

    # Build a small external folder with .md + .jpg + .wav + .mp4 and evaluate directly
    (tmp_path / "manual.md").write_text(
        "# System\nA turbine is a rotating machine. A turbine is above 80 degrees.\n",
        encoding="utf-8",
    )
    rng = np.random.default_rng(99)
    img = Image.new("RGB", (320, 180), (240, 244, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 30, 160, 100], fill=(32, 88, 210))
    draw.text((48, 120), "TURBINE", fill=(15, 23, 42), font=_font(24))
    (tmp_path / "diagram.jpg").write_bytes(_degrade_image_jpeg(img, rng=rng))

    sr = 16000
    t = np.arange(int(sr * 0.6), dtype=np.float32) / float(sr)
    wav = _encode_wav_python((0.5 * np.sin(2.0 * np.pi * 600.0 * t)).astype(np.float32), sr)
    (tmp_path / "tone.wav").write_bytes(wav)

    frames = [
        _render_textured_pan_frame(
            w=240,
            h=160,
            cam_x=2.0 * i,
            cam_y=0.0,
            world_objects=[(50.0 + 10.0 * i, 80.0, 24.0, 24.0, (35, 195, 135), "ellipse")],
            brightness_bias=1.0 * i,
            rng=rng,
        )
        for i in range(6)
    ]
    _encode_mp4_from_frames_and_wav(frames, wav, fps=10.0, out_mp4=tmp_path / "clip.mp4")

    ext = evaluate_external_directory(tmp_path, tenant_id="ext_t", scene_id="ext_s")
    assert ext.books_ingested == 1
    assert ext.images_grounded == 1
    assert ext.audios_grounded == 1
    assert ext.videos_grounded == 1
    assert ext.correlations_committed >= 1
    assert ext.linked_concepts
