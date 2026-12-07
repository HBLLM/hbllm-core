"""Synchronized Audio + Video Container Demuxing and Multimodal HCIR Ingestion (M2+A2)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hbllm.hcir.grounding.audio.de_renderer import (
    AudioDeRenderResult,
    AudioToSymbolicDeRenderer,
)
from hbllm.hcir.grounding.contracts.audio_scene import SpeechSpan
from hbllm.hcir.grounding.contracts.motion_scene import MotionClipPacket
from hbllm.hcir.grounding.motion.de_renderer import (
    MotionDeRenderResult,
    VideoMotionToSymbolicDeRenderer,
)
from hbllm.hcir.grounding.sensory.cross_modal import CrossModalBindingEngine
from hbllm.hcir.transactions import TransactionOperation


@dataclass(frozen=True)
class SynchronizedAVPacket:
    """Synchronized visual frame sequence + PCM16 WAV audio extracted from a video clip."""

    frames_png: tuple[tuple[float, bytes], ...] = ()
    wav_bytes: bytes = b""
    fps: float = 10.0
    scene_id: str = "default"
    timestamp_s: float = 0.0
    speech_spans: tuple[SpeechSpan, ...] = ()
    frame_id: str = "world_2d"


@dataclass(frozen=True)
class SynchronizedAVDeRenderResult:
    """Combined outcome of ingesting synchronized video/motion + audio + cross-modal edges."""

    motion_result: MotionDeRenderResult
    audio_result: AudioDeRenderResult | None
    correlations_count: int
    operations: list[TransactionOperation] = field(default_factory=list)


def demux_video_container(
    video_path: str | Path,
    *,
    fps: float = 10.0,
    sample_rate: int = 16000,
    max_frames: int = 120,
    scene_id: str | None = None,
) -> SynchronizedAVPacket:
    """Demux an MP4/WebM/MKV video container into timestamped PNG frames and PCM16 WAV via ffmpeg."""
    src = Path(video_path)
    if not src.is_file():
        raise FileNotFoundError(f"Video file not found: {src}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            "ffmpeg binary not found on PATH; install ffmpeg or pass pre-decoded frames_png/wav_bytes."
        )

    eff_fps = max(0.5, float(fps))
    eff_sr = max(8000, int(sample_rate))
    eff_max = max(1, int(max_frames))

    with tempfile.TemporaryDirectory(prefix="hbllm_av_") as tmpdir:
        tmp = Path(tmpdir)
        frame_pat = str(tmp / "frame_%06d.png")
        wav_path = tmp / "audio.wav"

        frame_proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-vf",
                f"fps={eff_fps}",
                "-frames:v",
                str(eff_max),
                frame_pat,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if frame_proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg frame extraction failed ({frame_proc.returncode}): {frame_proc.stderr.strip()}"
            )

        frame_files = sorted(tmp.glob("frame_*.png"))
        frames_png = tuple(
            (round(idx / eff_fps, 6), fp.read_bytes()) for idx, fp in enumerate(frame_files)
        )

        # Best-effort audio track extraction (some video clips are silent)
        wav_bytes = b""
        aud_proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-i",
                str(src),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ac",
                "1",
                "-ar",
                str(eff_sr),
                str(wav_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if aud_proc.returncode == 0 and wav_path.is_file():
            wav_bytes = wav_path.read_bytes()

    return SynchronizedAVPacket(
        frames_png=frames_png,
        wav_bytes=wav_bytes,
        fps=eff_fps,
        scene_id=scene_id or src.stem or "default",
    )


class SynchronizedAVDeRenderer:
    """Ingests synchronized video frames + audio track + speech spans and binds cross-modal edges."""

    def __init__(
        self,
        *,
        motion_de_renderer: VideoMotionToSymbolicDeRenderer | None = None,
        audio_de_renderer: AudioToSymbolicDeRenderer | None = None,
    ) -> None:
        self._motion = motion_de_renderer or VideoMotionToSymbolicDeRenderer()
        self._audio = audio_de_renderer or AudioToSymbolicDeRenderer()

    def de_render_and_commit(
        self,
        workspace: Any,
        packet: SynchronizedAVPacket,
        *,
        tenant_id: str,
        scene_id: str | None = None,
        commit_mode: str = "governed",
        motion_evidence_store: Any | None = None,
        audio_evidence_store: Any | None = None,
        speech_spans: Sequence[SpeechSpan | dict[str, Any]] | None = None,
        max_temporal_gap_s: float = 2.0,
        use_native: bool = True,
        normalize_illumination: bool = False,
        compensate_camera_motion: bool = False,
        adaptive_noise_floor: bool = False,
        auto_native_speech: bool = False,
    ) -> SynchronizedAVDeRenderResult:
        """De-render both video/motion and audio streams transactionally and link correlations."""
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        eff_scene = scene_id or packet.scene_id or "default"

        clip = MotionClipPacket(
            frames_png=packet.frames_png,
            fps=packet.fps,
            scene_id=eff_scene,
            timestamp_s=packet.timestamp_s,
            frame_id=packet.frame_id,
        )
        mot_res = self._motion.de_render(
            clip,
            tenant_id=tenant_id,
            scene_id=eff_scene,
            commit_mode=commit_mode,
            evidence_store=motion_evidence_store,
            use_native=use_native,
            normalize_illumination=normalize_illumination,
            compensate_camera_motion=compensate_camera_motion,
        )
        ops: list[TransactionOperation] = list(mot_res.operations)

        aud_res: AudioDeRenderResult | None = None
        if packet.wav_bytes:
            eff_speech = (
                list(speech_spans) if speech_spans is not None else list(packet.speech_spans)
            )
            aud_res = self._audio.de_render(
                packet.wav_bytes,
                tenant_id=tenant_id,
                scene_id=eff_scene,
                speech_spans=eff_speech,
                commit_mode=commit_mode,
                evidence_store=audio_evidence_store,
                use_native=use_native,
                adaptive_noise_floor=adaptive_noise_floor,
                auto_native_speech=auto_native_speech,
                speech_workspace=workspace,
            )
            ops.extend(aud_res.operations)

        if ops:
            workspace.commit_operations(
                ops,
                author="synchronized_av_de_renderer",
                tenant_id=tenant_id,
            )

        corrs = CrossModalBindingEngine(max_temporal_gap_s=max_temporal_gap_s).commit_correlations(
            workspace,
            tenant_id=tenant_id,
            scene_id=eff_scene,
        )
        return SynchronizedAVDeRenderResult(
            motion_result=mot_res,
            audio_result=aud_res,
            correlations_count=len(corrs),
            operations=ops,
        )


__all__ = [
    "SynchronizedAVDeRenderResult",
    "SynchronizedAVDeRenderer",
    "SynchronizedAVPacket",
    "demux_video_container",
]
