"""Track R1: Real-World Multimodal Stress & External-Corpus Evaluation.

Evaluates 5 real-world stress tracks without mocked OCR or synthetic shortcuts:
  R1: Visual (2D lighting gradient + vignette + blur + noise + JPEG q=45 + real Tesseract OCR)
  R2: Audio (multi-tap room reverb + colored noise @ SNR=10 dB + DC offset + AudioHypothesisCommitter)
  R3: Video (.mp4 H.264+AAC encoded & demuxed via ffmpeg + camera pan + brightness drift + occlusion)
  R4: Sensory (10% NaN packet dropouts + Gaussian jitter + linear drift + outlier spikes)
  R5: Multi-chapter book curriculum + degraded quad-modal grounding + belief verification

Also exposes ``evaluate_external_directory(path)`` for user-supplied real `.txt/.md`,
`.png/.jpg`, `.wav`, and `.mp4/.webm/.mkv` corpora.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import random
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from hbllm.hcir.grounding.audio import (
    AudioHypothesisCommitter,
    AudioToSymbolicDeRenderer,
    NativeSpeechGroundingEngine,
    SymbolicAudioProjector,
)
from hbllm.hcir.grounding.audio.de_renderer import _encode_wav_python
from hbllm.hcir.grounding.contracts.enums import ModalitySource
from hbllm.hcir.grounding.contracts.sensory_scene import (
    DiscreteSensorReading,
    SensoryChannelSpec,
    SensoryPacket,
)
from hbllm.hcir.grounding.knowledge_bridge import MultimodalKnowledgeBridge
from hbllm.hcir.grounding.motion import (
    SynchronizedAVDeRenderer,
    demux_video_container,
)
from hbllm.hcir.grounding.scene import (
    ImageToSymbolicDeRenderer,
    SymbolicSceneProjector,
    VisualConceptGroundingEngine,
)
from hbllm.hcir.grounding.sensory import (
    CrossModalBindingEngine,
    SensoryHypothesisCommitter,
    SensoryToSymbolicDeRenderer,
    SymbolicSensoryProjector,
)
from hbllm.hcir.language.reading_curriculum import ReadingCurriculumIngestor
from hbllm.hcir.nodes import (
    EventNode,
    HypothesisNode,
    PhysicalEntityNode,
    PredictionErrorNode,
    WorldVariableNode,
)
from hbllm.hcir.workspace import HCIRWorkspaceState


@dataclass(frozen=True)
class RealWorldTrackSummary:
    """Measured outcome of one real-world stress track."""

    track_id: str
    passed: bool
    primary_score: float
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "passed": self.passed,
            "primary_score": float(self.primary_score),
            "metrics": dict(self.metrics),
        }


@dataclass(frozen=True)
class RealWorldBenchmarkReport:
    """Aggregated 5-track Real-World Multimodal Stress report."""

    seed: int
    all_passed: bool
    tracks: dict[str, RealWorldTrackSummary] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "all_passed": self.all_passed,
            "tracks": {k: v.to_dict() for k, v in self.tracks.items()},
        }


@dataclass(frozen=True)
class ExternalCorpusReport:
    """Summary of ingesting and grounding an external directory of real multimodal files."""

    directory: str
    books_ingested: int
    images_grounded: int
    audios_grounded: int
    videos_grounded: int
    correlations_committed: int
    linked_concepts: tuple[str, ...]
    verified_beliefs: tuple[dict[str, Any], ...]
    speech_utterances: int = 0
    natural_visual_matches: int = 0
    unknown_visual_structures: int = 0
    unknown_speech_structures: int = 0
    sensory_files_grounded: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "directory": self.directory,
            "books_ingested": self.books_ingested,
            "images_grounded": self.images_grounded,
            "audios_grounded": self.audios_grounded,
            "videos_grounded": self.videos_grounded,
            "correlations_committed": self.correlations_committed,
            "linked_concepts": list(self.linked_concepts),
            "verified_beliefs": list(self.verified_beliefs),
            "speech_utterances": self.speech_utterances,
            "natural_visual_matches": self.natural_visual_matches,
            "unknown_visual_structures": self.unknown_visual_structures,
            "unknown_speech_structures": self.unknown_speech_structures,
            "sensory_files_grounded": self.sensory_files_grounded,
        }


def _load_crisp_font(size: int = 24) -> Any:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _degrade_image_jpeg(
    img: Image.Image, *, rng: np.random.Generator, blur_r: float = 0.7, noise_std: float = 5.0
) -> bytes:
    """Apply smooth 2D illumination gradient + vignette + blur + sensor noise + JPEG q=45."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    illum = -28.0 * xs + 18.0 * ys - 22.0 * (xs * xs + ys * ys)
    noisy = rgb + illum[:, :, None] + rng.normal(0.0, noise_std, size=rgb.shape).astype(np.float32)
    degraded = Image.fromarray(np.clip(np.round(noisy), 0, 255).astype(np.uint8), mode="RGB")
    if blur_r > 0.0:
        degraded = degraded.filter(ImageFilter.GaussianBlur(radius=blur_r))
    buf = io.BytesIO()
    degraded.save(buf, format="JPEG", quality=45)
    return buf.getvalue()


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax0, ay0, ax1, ay1 = a[0], a[1], a[0] + a[2], a[1] + a[3]
    bx0, by0, bx1, by1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    union = max(1e-6, a[2] * a[3] + b[2] * b[3] - inter)
    return inter / union


def _run_track_r1_visual(rng: np.random.Generator) -> RealWorldTrackSummary:
    font = _load_crisp_font(size=24)
    de = ImageToSymbolicDeRenderer()
    proj = SymbolicSceneProjector()

    cases: list[
        tuple[str, list[tuple[str, tuple[float, float, float, float], tuple[int, int, int]]], str]
    ] = [
        (
            "rw_vis_0",
            [
                ("rect", (40.0, 40.0, 120.0, 90.0), (28, 78, 216)),
                ("ellipse", (220.0, 45.0, 90.0, 90.0), (16, 145, 95)),
            ],
            "TURBINE",
        ),
        (
            "rw_vis_1",
            [
                ("rect", (50.0, 35.0, 140.0, 95.0), (200, 55, 45)),
                ("rect", (230.0, 50.0, 85.0, 75.0), (30, 110, 200)),
            ],
            "VALVE",
        ),
        (
            "rw_vis_2",
            [
                ("ellipse", (55.0, 45.0, 95.0, 95.0), (130, 50, 190)),
                ("rect", (200.0, 45.0, 125.0, 85.0), (210, 120, 20)),
            ],
            "SENSOR",
        ),
    ]

    prim_f1s: list[float] = []
    ious: list[float] = []
    ocr_hits = 0
    for idx, (sc_id, specs, label) in enumerate(cases):
        img = Image.new("RGB", (380, 230), (240, 244, 248))
        draw = ImageDraw.Draw(img)
        for kind, (x, y, bw, bh), col in specs:
            if kind == "ellipse":
                draw.ellipse([x, y, x + bw, y + bh], fill=col)
            else:
                draw.rectangle([x, y, x + bw, y + bh], fill=col)
        draw.text((45, 165), label, fill=(15, 23, 42), font=font)
        jpeg_bytes = _degrade_image_jpeg(img, rng=rng)

        ws = HCIRWorkspaceState()
        tenant = f"rw_vis_{idx}"
        res = de.de_render(
            jpeg_bytes,
            tenant_id=tenant,
            scene_id=sc_id,
            color_tolerance=40,
            min_area=400,
            normalize_illumination=True,
            auto_ocr=True,
        )
        ws.commit_operations(res.operations, author="rw_vis", tenant_id=tenant)

        shape_nodes = [
            n
            for n in ws.graph.all_nodes()
            if isinstance(n, PhysicalEntityNode)
            and n.scope.tenant_id == tenant
            and n.entity_type != "visual_text"
        ]
        ocr_nodes = [
            n
            for n in ws.graph.all_nodes()
            if isinstance(n, PhysicalEntityNode)
            and n.scope.tenant_id == tenant
            and n.entity_type == "visual_text"
        ]
        if any(
            label
            in str(
                n.properties.get("text")
                or n.name
                or (n.properties.get("ocr") or {}).get("text")
                or ""
            ).upper()
            for n in ocr_nodes
        ):
            ocr_hits += 1

        # Greedy bipartite IoU match
        matched = 0
        pred_boxes: list[tuple[float, float, float, float]] = []
        for sn in shape_nodes:
            raw_b = sn.properties.get("bbox")
            if isinstance(raw_b, (list, tuple)) and len(raw_b) >= 4:
                pred_boxes.append(
                    (float(raw_b[0]), float(raw_b[1]), float(raw_b[2]), float(raw_b[3]))
                )
        for _, gt_box, _ in specs:
            best = max((_bbox_iou(gt_box, pb) for pb in pred_boxes), default=0.0)
            ious.append(best)
            if best >= 0.70:
                matched += 1
        prec = matched / max(1, len(shape_nodes))
        rec = matched / max(1, len(specs))
        prim_f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)

        patch = proj.project_diff(ws.graph, tenant_id=tenant, scene_id=sc_id, full=True)
        assert patch.ops

    mean_f1 = sum(prim_f1s) / float(len(prim_f1s))
    mean_iou = sum(ious) / float(len(ious))
    ocr_rec = ocr_hits / float(len(cases))
    passed = mean_f1 >= 0.90 and mean_iou >= 0.80 and ocr_rec >= 0.66
    return RealWorldTrackSummary(
        track_id="visual_realworld",
        passed=passed,
        primary_score=round(0.5 * mean_f1 + 0.5 * ocr_rec, 4),
        metrics={
            "mean_primitive_f1": round(mean_f1, 4),
            "mean_iou": round(mean_iou, 4),
            "ocr_recall": round(ocr_rec, 4),
        },
    )


def _apply_reverb_and_noise(
    clean: np.ndarray, *, sr: int, snr_db: float, rng: np.random.Generator
) -> np.ndarray:
    ir_len = int(0.11 * sr)
    ir = np.zeros(ir_len, dtype=np.float32)
    ir[0] = 1.0
    for delay_ms, gain in ((22, 0.28), (51, 0.16), (86, 0.09)):
        idx = min(ir_len - 1, int((delay_ms / 1000.0) * sr))
        ir[idx] = gain
    reverb = np.convolve(clean, ir, mode="full")[: clean.size].astype(np.float32)

    white = rng.normal(0.0, 1.0, size=reverb.size).astype(np.float32)
    colored = np.empty_like(white)
    acc = 0.0
    for i in range(white.size):
        acc = 0.7 * acc + 0.3 * float(white[i])
        colored[i] = acc

    sig_pow = float(np.mean(reverb * reverb)) or 1e-6
    noise_pow = float(np.mean(colored * colored)) or 1e-6
    target_noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    scaled_noise = colored * math.sqrt(target_noise_pow / noise_pow)
    return np.clip(reverb + scaled_noise + 0.06, -1.0, 1.0).astype(np.float32)


def _run_track_r2_audio(rng: np.random.Generator) -> RealWorldTrackSummary:
    sr = 16000
    de = AudioToSymbolicDeRenderer()
    committer = AudioHypothesisCommitter()
    proj = SymbolicAudioProjector()

    f1s: list[float] = []
    onset_errs: list[float] = []
    for c_idx in range(3):
        dur_s = 1.4
        t = np.arange(int(sr * dur_s), dtype=np.float32) / float(sr)
        sig = np.zeros_like(t)
        gt_onsets = [0.15, 0.80]
        # Event 1: Tone or Harmonic
        m1 = (t >= 0.15) & (t < 0.55)
        tau1 = t[m1] - 0.15
        sig[m1] = 0.55 * np.sin(2.0 * np.pi * (440.0 + 60.0 * c_idx) * tau1)
        if c_idx == 1:
            sig[m1] += 0.25 * np.sin(2.0 * np.pi * 2.0 * 500.0 * tau1)
        # Event 2: Chirp or Tone
        m2 = (t >= 0.80) & (t < 1.25)
        tau2 = t[m2] - 0.80
        sig[m2] = 0.55 * np.sin(2.0 * np.pi * (320.0 * tau2 + 500.0 * tau2 * tau2))

        noisy = _apply_reverb_and_noise(sig, sr=sr, snr_db=10.0, rng=rng)
        wav_bytes = _encode_wav_python(noisy, sr)

        ws = HCIRWorkspaceState()
        tenant = f"rw_aud_{c_idx}"
        res = de.de_render(
            wav_bytes,
            tenant_id=tenant,
            scene_id=f"sc_aud_{c_idx}",
            energy_threshold=0.03,
            min_duration_s=0.05,
            commit_mode="hypothesis_only",
            adaptive_noise_floor=True,
        )
        ws.commit_operations(res.operations, author="rw_aud", tenant_id=tenant)
        committer.commit_promotions(
            ws, tenant_id=tenant, scene_id=f"sc_aud_{c_idx}", min_confidence=0.55
        )

        evs = [
            n
            for n in ws.graph.all_nodes()
            if isinstance(n, EventNode)
            and n.scope.tenant_id == tenant
            and n.event_kind.startswith("acoustic_")
        ]
        det_onsets = [float(e.event_timestamp) for e in evs]
        matched = 0
        for g_on in gt_onsets:
            best_d = min((abs(d - g_on) for d in det_onsets), default=1.0)
            onset_errs.append(best_d)
            if best_d <= 0.10:
                matched += 1
        prec = matched / max(1, len(det_onsets))
        rec = matched / len(gt_onsets)
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
        assert proj.project_diff(
            ws.graph, tenant_id=tenant, scene_id=f"sc_aud_{c_idx}", full=True
        ).ops

    mean_f1 = sum(f1s) / float(len(f1s))
    mean_onset = sum(onset_errs) / float(len(onset_errs))
    passed = mean_f1 >= 0.85 and mean_onset <= 0.08
    return RealWorldTrackSummary(
        track_id="audio_realworld",
        passed=passed,
        primary_score=round(mean_f1, 4),
        metrics={"event_f1": round(mean_f1, 4), "onset_mae_s": round(mean_onset, 4)},
    )


def _render_textured_pan_frame(
    *,
    w: int,
    h: int,
    cam_x: float,
    cam_y: float,
    world_objects: list[tuple[float, float, float, float, tuple[int, int, int], str]],
    brightness_bias: float,
    rng: np.random.Generator,
) -> bytes:
    """Render textured background scrolling with (-cam_x, -cam_y) + brightness drift."""
    ys = np.arange(h, dtype=np.float32)[:, None] + cam_y
    xs = np.arange(w, dtype=np.float32)[None, :] + cam_x
    tex = 11.0 * np.sin(0.28 * xs) * np.cos(0.24 * ys) + 7.0 * np.sin(0.11 * (xs + ys))
    base = np.empty((h, w, 3), dtype=np.float32)
    base[:, :, 0] = 28.0 + tex + brightness_bias
    base[:, :, 1] = 36.0 + tex + brightness_bias
    base[:, :, 2] = 52.0 + tex + brightness_bias
    noise = rng.normal(0.0, 2.0, size=base.shape).astype(np.float32)
    img = Image.fromarray(np.clip(np.round(base + noise), 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    for wx, wy, bw, bh, col, shape in world_objects:
        sx, sy = wx - cam_x, wy - cam_y
        x0, y0, x1, y1 = sx - bw * 0.5, sy - bh * 0.5, sx + bw * 0.5, sy + bh * 0.5
        if shape == "ellipse":
            draw.ellipse([x0, y0, x1, y1], fill=col)
        else:
            draw.rectangle([x0, y0, x1, y1], fill=col)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _encode_mp4_from_frames_and_wav(
    frames_png: list[bytes], wav_bytes: bytes, *, fps: float, out_mp4: Path
) -> Path:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary required for Track R3 MP4 encoding benchmark")
    with tempfile.TemporaryDirectory(prefix="hbllm_enc_") as tmpdir:
        tmp = Path(tmpdir)
        for idx, png in enumerate(frames_png):
            (tmp / f"f_{idx:04d}.png").write_bytes(png)
        wav_path = tmp / "track.wav"
        wav_path.write_bytes(wav_bytes)
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-framerate",
                str(fps),
                "-i",
                str(tmp / "f_%04d.png"),
                "-i",
                str(wav_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-shortest",
                str(out_mp4),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg MP4 encode failed: {proc.stderr.strip()}")
    return out_mp4


def _run_track_r3_video_mp4(rng: np.random.Generator) -> RealWorldTrackSummary:
    fps = 10.0
    n_frames = 12
    raw_frames: list[bytes] = []
    for i in range(n_frames):
        ts = i / fps
        objs: list[tuple[float, float, float, float, tuple[int, int, int], str]] = [
            (95.0, 55.0, 30.0, 30.0, (235, 165, 25), "rect")  # stationary world landmark
        ]
        if i not in (5, 6):  # 2-frame occlusion of moving target
            objs.append((70.0 + 135.0 * ts, 135.0, 28.0, 28.0, (35, 195, 135), "ellipse"))
        raw_frames.append(
            _render_textured_pan_frame(
                w=360,
                h=220,
                cam_x=4.0 * i,
                cam_y=1.0 * i,
                world_objects=objs,
                brightness_bias=2.5 * i,
                rng=rng,
            )
        )

    sr = 16000
    t_aud = np.arange(int(sr * (n_frames / fps)), dtype=np.float32) / float(sr)
    aud_sig = np.zeros_like(t_aud)
    m = (t_aud >= 0.15) & (t_aud < 0.85)
    aud_sig[m] = 0.6 * np.sin(2.0 * np.pi * 620.0 * (t_aud[m] - 0.15))
    wav_bytes = _encode_wav_python(
        aud_sig + rng.normal(0.0, 0.03, size=t_aud.size).astype(np.float32), sr
    )

    with tempfile.TemporaryDirectory(prefix="hbllm_mp4_") as tmpdir:
        mp4_path = _encode_mp4_from_frames_and_wav(
            raw_frames, wav_bytes, fps=fps, out_mp4=Path(tmpdir) / "realworld_pan.mp4"
        )
        pkt = demux_video_container(mp4_path, fps=fps, sample_rate=sr, scene_id="rw_mp4")

    ws = HCIRWorkspaceState()
    tenant = "rw_video"
    av_res = SynchronizedAVDeRenderer().de_render_and_commit(
        ws,
        pkt,
        tenant_id=tenant,
        scene_id="rw_mp4",
        normalize_illumination=True,
        compensate_camera_motion=True,
        adaptive_noise_floor=True,
        max_temporal_gap_s=2.0,
    )

    mot_evs = [
        n
        for n in ws.graph.all_nodes()
        if isinstance(n, EventNode)
        and n.scope.tenant_id == tenant
        and n.event_kind.startswith("motion_")
    ]
    kinds = {e.event_kind for e in mot_evs}
    has_rest_landmark = "motion_rest" in kinds
    has_moving_trans = "motion_translate" in kinds
    entity_count = len(av_res.motion_result.entity_ids)
    passed = (
        entity_count == 2
        and has_rest_landmark
        and has_moving_trans
        and bool(av_res.audio_result and av_res.audio_result.event_ids)
        and av_res.correlations_count >= 1
    )
    score = (
        (0.35 if has_rest_landmark else 0.0)
        + (0.35 if has_moving_trans else 0.0)
        + (0.15 if entity_count == 2 else 0.0)
        + (0.15 if av_res.correlations_count >= 1 else 0.0)
    )
    return RealWorldTrackSummary(
        track_id="video_mp4_realworld",
        passed=passed,
        primary_score=round(score, 4),
        metrics={
            "entities": entity_count,
            "motion_kinds": sorted(kinds),
            "correlations": av_res.correlations_count,
        },
    )


def _run_track_r4_sensory(rng: np.random.Generator) -> RealWorldTrackSummary:
    de = SensoryToSymbolicDeRenderer()
    committer = SensoryHypothesisCommitter()
    proj = SymbolicSensoryProjector()

    finite_ok = 0
    total_channels = 0
    for idx in range(3):
        n = 60
        sr = 20.0
        t = np.arange(n, dtype=np.float64) / sr
        ramp = 25.0 + 8.0 * t + rng.normal(0.0, 0.25, size=n)
        osc = 5.0 * np.sin(2.0 * np.pi * 2.0 * t) + rng.normal(0.0, 0.2, size=n)
        # Inject 10% NaN dropouts + 1 Inf dropout + outlier spike
        drop_idx = rng.choice(n, size=6, replace=False)
        ramp_list = [float(x) for x in ramp]
        osc_list = [float(x) for x in osc]
        for di in drop_idx:
            ramp_list[int(di)] = float("nan")
            osc_list[int(di)] = float("inf") if idx == 1 else float("nan")
        ramp_list[n // 2] = 68.0  # outlier spike

        pkt = SensoryPacket(
            signals_1d={"temp_rw": ramp_list, "vib_rw": osc_list},
            channels={
                "temp_rw": SensoryChannelSpec(
                    channel_id="temp_rw",
                    modality=ModalitySource.THERMAL,
                    unit="C",
                    sample_rate_hz=sr,
                ),
                "vib_rw": SensoryChannelSpec(
                    channel_id="vib_rw",
                    modality=ModalitySource.IMU,
                    unit="m/s^2",
                    sample_rate_hz=sr,
                ),
            },
            timestamp_s=10.0 + idx,
        )
        ws = HCIRWorkspaceState()
        tenant = f"rw_sen_{idx}"
        res = de.de_render(
            pkt, tenant_id=tenant, scene_id=f"sc_s_{idx}", commit_mode="hypothesis_only"
        )
        ws.commit_operations(res.operations, author="rw_sen", tenant_id=tenant)
        promo = committer.commit_promotions(
            ws, tenant_id=tenant, scene_id=f"sc_s_{idx}", min_confidence=0.50
        )
        assert promo.promoted_event_ids
        for ch_id in ("temp_rw", "vib_rw"):
            total_channels += 1
            var = ws.graph.get_node(f"var_sc_s_{idx}_{ch_id}")
            if (
                isinstance(var, WorldVariableNode)
                and isinstance(var.value, (int, float))
                and math.isfinite(float(var.value))
            ):
                finite_ok += 1
        assert proj.project_diff(ws.graph, tenant_id=tenant, scene_id=f"sc_s_{idx}", full=True).ops

    rate = finite_ok / float(max(1, total_channels))
    return RealWorldTrackSummary(
        track_id="sensory_realworld",
        passed=rate == 1.0,
        primary_score=round(rate, 4),
        metrics={"finite_channel_recovery_rate": round(rate, 4), "channels_tested": total_channels},
    )


def _run_track_r5_multichapter_book(rng: np.random.Generator) -> RealWorldTrackSummary:
    chapters = (
        "# Chapter 1: Turbines\n"
        "A turbine is a rotating machine. A turbine is above 90 degrees.\n"
        "# Chapter 2: Satellites\n"
        "A satellite orbits around its primary body.\n"
        "# Chapter 3: Valves\n"
        "A valve is a flow regulator. valve state is closed.\n"
        "# Chapter 4: Alarms\n"
        "A siren is an alert signal. A turbine causes siren.\n"
    )
    ws = HCIRWorkspaceState()
    tenant = "rw_book_tenant"
    scene = "rw_plant"
    ReadingCurriculumIngestor().ingest_book(
        chapters, ws, source_name="engineering_manual.md", tenant_id=tenant
    )

    # Degraded visual JPEG with real Tesseract OCR ("TURBINE")
    img = Image.new("RGB", (340, 200), (240, 244, 248))
    draw = ImageDraw.Draw(img)
    draw.rectangle([45, 35, 195, 130], fill=(32, 88, 210))
    draw.text((60, 145), "TURBINE", fill=(15, 23, 42), font=_load_crisp_font(size=24))
    vis_res = ImageToSymbolicDeRenderer().de_render(
        _degrade_image_jpeg(img, rng=rng),
        tenant_id=tenant,
        scene_id=scene,
        color_tolerance=40,
        min_area=300,
        normalize_illumination=True,
        auto_ocr=True,
    )
    ws.commit_operations(vis_res.operations, author="rw_b_vis", tenant_id=tenant)

    # Real H.264/AAC MP4 video + noisy audio for turbine alert
    frames: list[bytes] = []
    for i in range(8):
        frames.append(
            _render_textured_pan_frame(
                w=320,
                h=180,
                cam_x=2.0 * i,
                cam_y=0.0,
                world_objects=[(80.0 + 12.0 * i, 90.0, 26.0, 26.0, (25, 180, 130), "rect")],
                brightness_bias=1.5 * i,
                rng=rng,
            )
        )
    sr = 16000
    t_a = np.arange(int(sr * 0.8), dtype=np.float32) / float(sr)
    wav_raw = 0.6 * np.sin(2.0 * np.pi * 700.0 * t_a) + rng.normal(0.0, 0.03, size=t_a.size).astype(
        np.float32
    )
    with tempfile.TemporaryDirectory(prefix="hbllm_r5_") as tmpdir:
        mp4 = _encode_mp4_from_frames_and_wav(
            frames, _encode_wav_python(wav_raw, sr), fps=10.0, out_mp4=Path(tmpdir) / "plant.mp4"
        )
        av_pkt = demux_video_container(mp4, fps=10.0, sample_rate=sr, scene_id=scene)
    av_res = SynchronizedAVDeRenderer().de_render_and_commit(
        ws,
        av_pkt,
        tenant_id=tenant,
        scene_id=scene,
        normalize_illumination=True,
        compensate_camera_motion=True,
        adaptive_noise_floor=True,
        max_temporal_gap_s=2.0,
    )

    # NaN-corrupted sensory telemetry: turbine=115.0 (supports > 90) and valve="open" (contradicts "closed")
    turb_sig = [115.0 + float(x) for x in rng.normal(0.0, 0.3, size=24)]
    turb_sig[4] = float("nan")
    turb_sig[12] = float("nan")
    sen_res = SensoryToSymbolicDeRenderer().de_render(
        SensoryPacket(
            signals_1d={"turbine": turb_sig},
            discrete_events=[
                DiscreteSensorReading(
                    channel_id="valve",
                    state_value="open",
                    timestamp_s=0.1,
                    modality=ModalitySource.TACTILE,
                )
            ],
            channels={
                "turbine": SensoryChannelSpec(
                    channel_id="turbine",
                    modality=ModalitySource.THERMAL,
                    unit="C",
                    sample_rate_hz=10.0,
                ),
                "valve": SensoryChannelSpec(
                    channel_id="valve", modality=ModalitySource.TACTILE, unit="state"
                ),
            },
            timestamp_s=0.1,
        ),
        tenant_id=tenant,
        scene_id=scene,
    )
    ws.commit_operations(sen_res.operations, author="rw_b_sen", tenant_id=tenant)

    CrossModalBindingEngine(max_temporal_gap_s=2.0).commit_correlations(
        ws, tenant_id=tenant, scene_id=scene
    )
    bridge = MultimodalKnowledgeBridge()
    ost_labels: dict[str, list[str]] = {}
    if av_res.audio_result and av_res.audio_result.event_ids:
        ost_labels[av_res.audio_result.event_ids[0]] = ["siren"]
    kb_res = bridge.commit_scene_to_book_knowledge(
        ws, tenant_id=tenant, scene_id=scene, ostensive_labels=ost_labels
    )
    checks = bridge.commit_book_verification(ws, tenant_id=tenant, scene_id=scene)
    verdicts = [c.verdict for c in checks]
    prof = bridge.recall_concept_modalities(ws.graph, "turbine", tenant_id=tenant)

    has_supports = "supports" in verdicts
    has_contradicts = "contradicts" in verdicts
    has_pe = any(
        isinstance(n, PredictionErrorNode) and n.scope.tenant_id == tenant
        for n in ws.graph.all_nodes()
    )
    turb_ok = prof is not None and bool(prof.sensory_node_ids) and bool(prof.book_belief_ids)
    passed = (
        has_supports and has_contradicts and has_pe and turb_ok and bool(kb_res.linked_concept_ids)
    )
    score = (int(has_supports) + int(has_contradicts) + int(has_pe) + int(turb_ok)) / 4.0
    return RealWorldTrackSummary(
        track_id="multichapter_book_grounding",
        passed=passed,
        primary_score=round(score, 4),
        metrics={
            "linked_concepts": list(kb_res.linked_concept_ids),
            "checks": [c.verdict for c in checks],
            "turbine_modalities": {
                "vision": len(prof.visual_node_ids) if prof else 0,
                "motion": len(prof.motion_node_ids) if prof else 0,
                "audio": len(prof.audio_node_ids) if prof else 0,
                "sensory": len(prof.sensory_node_ids) if prof else 0,
            },
        },
    )


def _transcode_audio_to_wav16k(path: Path) -> bytes:
    """Convert `.wav/.mp3/.m4a/.flac/.ogg` audio file into 16 kHz mono PCM16 WAV bytes."""
    if path.suffix.lower() == ".wav":
        return path.read_bytes()
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(f"ffmpeg required to transcode external audio file {path.name}")
    with tempfile.TemporaryDirectory(prefix="hbllm_ext_aud_") as td:
        out_wav = Path(td) / "conv.wav"
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(path),
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(out_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not out_wav.is_file():
            raise RuntimeError(f"ffmpeg audio decode failed for {path.name}: {proc.stderr.strip()}")
        return out_wav.read_bytes()


def _parse_external_sensory_file(path: Path) -> SensoryPacket | None:
    """Parse external `.csv` or `.json` sensor telemetry logs into a ``SensoryPacket``."""
    suf = path.suffix.lower()
    channels: dict[str, SensoryChannelSpec] = {}
    signals: dict[str, list[float]] = {}
    sample_rate = 10.0

    if suf == ".json":
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(payload, dict) and isinstance(payload.get("signals_1d"), dict):
            raw_sigs = payload["signals_1d"]
            sample_rate = float(payload.get("sample_rate_hz", 10.0))
            for ch_name, vals in raw_sigs.items():
                if not isinstance(vals, list) or not vals:
                    continue
                clean_vals = [float(v) for v in vals]
                ch_meta = (payload.get("channels") or {}).get(ch_name, {})
                channels[str(ch_name)] = SensoryChannelSpec(
                    channel_id=str(ch_name),
                    modality=ModalitySource(
                        str(ch_meta.get("modality", ModalitySource.THERMAL.value))
                    ),
                    unit=str(ch_meta.get("unit", "")),
                    sample_rate_hz=float(ch_meta.get("sample_rate_hz", sample_rate)),
                )
                signals[str(ch_name)] = clean_vals
    elif suf == ".csv":
        with path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
        if rows and reader.fieldnames:
            time_cols = [
                c
                for c in reader.fieldnames
                if c.strip().lower() in ("t", "time", "timestamp", "t_s")
            ]
            ts: list[float] = []
            if time_cols:
                tcol = time_cols[0]
                for r in rows:
                    ts.append(float(r[tcol]))
                if len(ts) >= 2 and (ts[-1] - ts[0]) > 1e-6:
                    sample_rate = max(0.5, (len(ts) - 1) / (ts[-1] - ts[0]))
            for col in reader.fieldnames:
                c_clean = col.strip()
                if not c_clean or c_clean.lower() in ("t", "time", "timestamp", "t_s"):
                    continue
                vals = [float(r[col]) for r in rows if r.get(col) not in (None, "")]
                if vals:
                    signals[c_clean] = vals
                    channels[c_clean] = SensoryChannelSpec(
                        channel_id=c_clean,
                        modality=ModalitySource.THERMAL,
                        unit="",
                        sample_rate_hz=sample_rate,
                    )

    if not signals:
        return None
    return SensoryPacket(signals_1d=signals, channels=channels, timestamp_s=0.0)


def evaluate_external_directory(
    external_dir: str | Path, *, tenant_id: str = "external_eval", scene_id: str = "external"
) -> ExternalCorpusReport:
    """Ingest and ground a directory of real multimodal files and concept exemplars."""
    root = Path(external_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"External corpus directory not found: {root}")

    ws = HCIRWorkspaceState()
    ingestor = ReadingCurriculumIngestor()
    vis_de = ImageToSymbolicDeRenderer()
    aud_de = AudioToSymbolicDeRenderer()
    sen_de = SensoryToSymbolicDeRenderer()
    av_de = SynchronizedAVDeRenderer()
    vis_concepts = VisualConceptGroundingEngine()
    spk_engine = NativeSpeechGroundingEngine()
    spk_engine.seed_phonetic_priors(ws, tenant_id=tenant_id)

    has_vis_concepts = False
    vis_concept_root = root / "visual_concepts"
    if vis_concept_root.is_dir():
        for lbl_dir in sorted(vis_concept_root.iterdir()):
            if not lbl_dir.is_dir():
                continue
            for img_p in sorted(lbl_dir.iterdir()):
                if img_p.is_file() and img_p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                    vis_concepts.learn_concept_from_image(
                        ws,
                        img_p.read_bytes(),
                        concept_label=lbl_dir.name,
                        tenant_id=tenant_id,
                    )
                    has_vis_concepts = True

    spk_concept_root = root / "speech_concepts"
    if spk_concept_root.is_dir():
        for word_dir in sorted(spk_concept_root.iterdir()):
            if not word_dir.is_dir():
                continue
            for aud_p in sorted(word_dir.iterdir()):
                if aud_p.is_file() and aud_p.suffix.lower() in (
                    ".wav",
                    ".mp3",
                    ".m4a",
                    ".flac",
                    ".ogg",
                ):
                    wav_b = _transcode_audio_to_wav16k(aud_p)
                    spk_engine.learn_spoken_word(
                        ws,
                        wav_b,
                        word=word_dir.name,
                        tenant_id=tenant_id,
                        speaker_id=aud_p.stem,
                    )

    books = images = audios = videos = sensory_files = 0
    speech_utts = nat_matches = unk_vis = 0

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel_parts = p.relative_to(root).parts
        if rel_parts and rel_parts[0] in ("visual_concepts", "speech_concepts"):
            continue
        suf = p.suffix.lower()
        if suf in (".txt", ".md"):
            text = p.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                ingestor.ingest_book(text, ws, source_name=p.name, tenant_id=tenant_id)
                books += 1
        elif suf in (".png", ".jpg", ".jpeg"):
            img_bytes = p.read_bytes()
            res = vis_de.de_render(
                img_bytes,
                tenant_id=tenant_id,
                scene_id=scene_id,
                color_tolerance=36,
                normalize_illumination=True,
                auto_ocr=True,
                extract_natural_regions=True,
            )
            ws.commit_operations(res.operations, author="ext_vis", tenant_id=tenant_id)
            if has_vis_concepts:
                rec = vis_concepts.recognize_and_ground(
                    ws, img_bytes, tenant_id=tenant_id, scene_id=scene_id
                )
                nat_matches += len(rec.entity_ids)
                unk_vis += len(rec.unknown_structures)
            images += 1
        elif suf in (".wav", ".mp3", ".m4a", ".flac", ".ogg"):
            wav_b = _transcode_audio_to_wav16k(p)
            res_a = aud_de.commit_to_workspace(
                ws,
                wav_b,
                tenant_id=tenant_id,
                scene_id=scene_id,
                adaptive_noise_floor=True,
                auto_native_speech=True,
            )
            audios += 1
            speech_utts += len(res_a.speech_event_ids)
        elif suf in (".mp4", ".webm", ".mkv"):
            pkt = demux_video_container(p, scene_id=scene_id)
            av_res = av_de.de_render_and_commit(
                ws,
                pkt,
                tenant_id=tenant_id,
                scene_id=scene_id,
                normalize_illumination=True,
                compensate_camera_motion=True,
                adaptive_noise_floor=True,
                auto_native_speech=True,
            )
            videos += 1
            if av_res.audio_result is not None:
                speech_utts += len(av_res.audio_result.speech_event_ids)
        elif suf in (".csv", ".json"):
            s_pkt = _parse_external_sensory_file(p)
            if s_pkt is not None:
                sen_de.commit_to_workspace(
                    ws,
                    s_pkt,
                    tenant_id=tenant_id,
                    scene_id=scene_id,
                )
                sensory_files += 1

    unk_spk = sum(
        1
        for n in ws.graph.all_nodes()
        if isinstance(n, HypothesisNode)
        and n.scope.tenant_id == tenant_id
        and n.properties.get("kind") == "unknown_spoken_word"
    )

    corrs = CrossModalBindingEngine(max_temporal_gap_s=2.0).commit_correlations(
        ws, tenant_id=tenant_id, scene_id=scene_id
    )
    bridge = MultimodalKnowledgeBridge()
    kb = bridge.commit_scene_to_book_knowledge(ws, tenant_id=tenant_id, scene_id=scene_id)
    checks = bridge.commit_book_verification(ws, tenant_id=tenant_id, scene_id=scene_id)
    return ExternalCorpusReport(
        directory=str(root),
        books_ingested=books,
        images_grounded=images,
        audios_grounded=audios,
        videos_grounded=videos,
        correlations_committed=len(corrs),
        linked_concepts=kb.linked_concept_ids,
        verified_beliefs=tuple(
            {
                "belief_id": c.belief_id,
                "statement": c.statement,
                "verdict": c.verdict,
                "measured_value": c.measured_value,
            }
            for c in checks
        ),
        speech_utterances=speech_utts,
        natural_visual_matches=nat_matches,
        unknown_visual_structures=unk_vis,
        unknown_speech_structures=unk_spk,
        sensory_files_grounded=sensory_files,
    )


def run_r1_realworld_stress_benchmark(*, seed: int = 42) -> RealWorldBenchmarkReport:
    """Execute all 5 Real-World Multimodal Stress tracks."""
    _ = random.Random(seed)
    rng = np.random.default_rng(seed)

    tracks = {
        "visual_realworld": _run_track_r1_visual(rng),
        "audio_realworld": _run_track_r2_audio(rng),
        "video_mp4_realworld": _run_track_r3_video_mp4(rng),
        "sensory_realworld": _run_track_r4_sensory(rng),
        "multichapter_book_grounding": _run_track_r5_multichapter_book(rng),
    }
    return RealWorldBenchmarkReport(
        seed=seed,
        all_passed=all(t.passed for t in tracks.values()),
        tracks=tracks,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HBLLM Track R1 Real-World Multimodal Suite")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--external-dir", type=Path, default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.external_dir is not None:
        ext_rep = evaluate_external_directory(args.external_dir)
        if args.json:
            print(json.dumps(ext_rep.to_dict(), indent=2))
        else:
            print(
                f"External Corpus ({ext_rep.directory}): books={ext_rep.books_ingested}, "
                f"images={ext_rep.images_grounded}, audios={ext_rep.audios_grounded}, "
                f"videos={ext_rep.videos_grounded}, correlations={ext_rep.correlations_committed}, "
                f"concepts={len(ext_rep.linked_concepts)}, verified_beliefs={len(ext_rep.verified_beliefs)}"
            )
        return

    rep = run_r1_realworld_stress_benchmark(seed=args.seed)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(f"Real-World R1 Benchmark (seed={rep.seed}, all_passed={rep.all_passed}):")
        for tid, ts in rep.tracks.items():
            print(
                f"  - {tid}: passed={ts.passed}, score={ts.primary_score:.4f}, metrics={ts.metrics}"
            )


__all__ = [
    "ExternalCorpusReport",
    "RealWorldBenchmarkReport",
    "RealWorldTrackSummary",
    "evaluate_external_directory",
    "run_r1_realworld_stress_benchmark",
]

if __name__ == "__main__":
    main()
