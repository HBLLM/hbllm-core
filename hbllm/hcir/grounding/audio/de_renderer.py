"""Audio (General Sounds + Speech) -> Symbolic Sound Graph de-renderer.

Converts raw PCM16 WAV buffers and temporally grounded ``SpeechSpan``s into
HCIR ``AudioObservationNode``s, ``EventNode``s (``SoundNode`` ASTs + temporal
placements), and Allen temporal / compositional edges (``IDENTIFIES``, ``BEFORE``,
``OVERLAPPING``, ``DURING``, ``PART_OF``) via ``TransactionOperation`` proposals.
"""

from __future__ import annotations

import hashlib
import io
import math
import uuid
import wave
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hbllm.hcir.graph import HCIREdge
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioPlacement,
    EnvelopeADSR,
    SoundNode,
    SoundOp,
    SpeechSpan,
)
from hbllm.hcir.nodes import (
    AudioObservationNode,
    EventNode,
    HCIREdgeType,
    HypothesisNode,
    NodeLifecycle,
)
from hbllm.hcir.transactions import TransactionOp, TransactionOperation
from hbllm.hcir.types import Provenance, Scope


@dataclass(frozen=True)
class RawAudioPrimitive:
    """Intermediate extracted acoustic region matching ``ExtractedAudioPrimitive``."""

    kind: str
    start_s: float
    duration_s: float
    f0_hz: float
    f1_hz: float
    harmonics: tuple[float, ...]
    spectral_centroid_hz: float
    bandwidth_hz: float
    spectral_flatness: float
    zcr: float
    gain: float
    attack_s: float
    decay_s: float
    sustain: float
    release_s: float
    confidence: float


@dataclass(frozen=True)
class AudioDeRenderResult:
    """Pure result returned by ``AudioToSymbolicDeRenderer.de_render``."""

    observation_node_id: str
    event_ids: list[str]
    speech_event_ids: list[str]
    operations: list[TransactionOperation]
    sample_rate: int
    duration_s: float
    primitives_count: int
    speech_count: int
    hypothesis_ids: list[str] = field(default_factory=list)
    evidence_ref: str = ""


def _decode_wav_python(wav_bytes: bytes) -> tuple[int, np.ndarray]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = int(wf.getframerate())
        channels = int(wf.getnchannels())
        sampwidth = int(wf.getsampwidth())
        raw = wf.readframes(wf.getnframes())
    if sr < 1000:
        raise ValueError(f"sample_rate must be >= 1000 Hz, got {sr}")
    if sampwidth != 2:
        raise ValueError(f"Unsupported sample width {sampwidth} (expected 2 bytes)")
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels == 2:
        arr = 0.5 * (arr[0::2] + arr[1::2])
    elif channels != 1:
        raise ValueError(f"Unsupported channel count {channels} (expected 1 or 2)")
    if arr.size == 0:
        raise ValueError("WAV contains zero audio frames")
    return sr, arr


def _encode_wav_python(samples: np.ndarray, sample_rate: int) -> bytes:
    clamped = np.clip(samples.astype(np.float32), -1.0, 1.0)
    pcm16 = np.round(clamped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _preprocess_noisy_wav(wav_bytes: bytes, *, energy_threshold: float) -> tuple[bytes, float]:
    """Remove DC offset, apply quiet-quantile STFT spectral subtraction, and adapt energy floor."""
    sr, raw = _decode_wav_python(wav_bytes)
    samples = raw.astype(np.float32) - float(np.mean(raw))
    n = int(samples.size)
    if n < 512:
        return _encode_wav_python(samples, sr), float(energy_threshold)

    def _frame_rms_list(sig: np.ndarray, flen: int = 512, hop: int = 160) -> list[float]:
        out_rms: list[float] = []
        for s in range(0, max(1, int(sig.size) - flen + 1), hop):
            seg = sig[s : s + flen]
            out_rms.append(float(np.sqrt(np.mean(seg * seg))))
        return out_rms or [float(np.sqrt(np.mean(sig * sig)))]

    init_rms = _frame_rms_list(samples)
    noise_rms = float(np.percentile(init_rms, 20))

    cleaned = samples
    if noise_rms > 0.008 and n >= 512:
        flen = 512
        hop = 128
        hann = np.hanning(flen).astype(np.float32)
        starts = list(range(0, n - flen + 1, hop))
        if not starts or starts[-1] + flen < n:
            starts.append(max(0, n - flen))
        specs: list[np.ndarray] = []
        stft_rms: list[float] = []
        for st in starts:
            seg = samples[st : st + flen]
            if seg.size < flen:
                padded = np.zeros(flen, dtype=np.float32)
                padded[: seg.size] = seg
                seg = padded
            stft_rms.append(float(np.sqrt(np.mean(seg * seg))))
            specs.append(np.fft.rfft(seg * hann))

        q_cut = float(np.percentile(stft_rms, 25))
        quiet_mags = [
            np.abs(sp) for sp, rm in zip(specs, stft_rms, strict=False) if rm <= q_cut + 1e-6
        ]
        if not quiet_mags:
            quiet_mags = [np.abs(specs[int(np.argmin(stft_rms))])]
        noise_mag = np.mean(np.stack(quiet_mags, axis=0), axis=0)

        acc = np.zeros(n, dtype=np.float32)
        wsum = np.zeros(n, dtype=np.float32)
        hann_sq = hann * hann
        for st, sp in zip(starts, specs, strict=False):
            mag = np.abs(sp)
            clean_mag = np.maximum(0.0, mag - 1.15 * noise_mag)
            clean_sp = clean_mag * np.exp(1j * np.angle(sp))
            rec = np.fft.irfft(clean_sp, n=flen).astype(np.float32) * hann
            end = min(n, st + flen)
            take = end - st
            acc[st:end] += rec[:take]
            wsum[st:end] += hann_sq[:take]
        safe_w = np.maximum(wsum, 0.35)
        cleaned = (acc / safe_w).astype(np.float32)

    clean_rms = _frame_rms_list(cleaned)
    clean_noise = float(np.percentile(clean_rms, 20))
    eff_thresh = max(float(energy_threshold), min(0.40, clean_noise * 2.5))
    return _encode_wav_python(cleaned, sr), eff_thresh


def _estimate_f0_acf_py(windowed: np.ndarray, sample_rate: int) -> float:
    n = int(windowed.size)
    sr = float(sample_rate)
    lag_min = max(2, int(math.floor(sr / 4000.0)))
    lag_max = min(n - 2, int(math.ceil(sr / 45.0)))
    if lag_min >= lag_max:
        return 0.0
    energy = float(np.dot(windowed, windowed))
    if energy <= 1e-8:
        return 0.0

    acf = np.zeros(lag_max + 1, dtype=np.float32)
    for lag in range(lag_min, lag_max + 1):
        acf[lag] = float(np.dot(windowed[: n - lag], windowed[lag:])) / energy

    global_max = float(np.max(acf[lag_min : lag_max + 1]))
    if global_max < 0.35:
        return 0.0

    thresh = global_max * 0.85
    chosen: int | None = None
    for lag in range(lag_min + 1, lag_max):
        if acf[lag] >= thresh and acf[lag] >= acf[lag - 1] and acf[lag] >= acf[lag + 1]:
            chosen = lag
            break
    if chosen is None:
        chosen = int(lag_min + int(np.argmax(acf[lag_min : lag_max + 1])))

    refined = float(chosen)
    if lag_min < chosen < lag_max:
        y0, y1, y2 = float(acf[chosen - 1]), float(acf[chosen]), float(acf[chosen + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-6:
            refined = float(chosen) + max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    return sr / refined if refined > 0.5 else 0.0


def _extract_audio_primitives_python(
    wav_bytes: bytes,
    energy_threshold: float = 0.03,
    min_duration_s: float = 0.025,
    max_events: int = 64,
) -> tuple[int, float, list[RawAudioPrimitive]]:
    """Pure-Python parity fallback mirroring ``hbllm_perception_rs.extract_audio_primitives``."""
    if energy_threshold <= 0.0 or min_duration_s <= 0.0 or max_events < 1:
        raise ValueError("Invalid audio extraction thresholds")
    sr, samples = _decode_wav_python(wav_bytes)
    total_dur = float(samples.size) / float(sr)

    frame_len = 512 if samples.size >= 512 else 64
    while frame_len * 2 <= samples.size and frame_len < 512:
        frame_len *= 2
    hop = max(16, frame_len // 2)
    hann = np.hanning(frame_len).astype(np.float32)
    bin_hz = float(sr) / float(frame_len)
    freqs = np.arange(frame_len // 2 + 1, dtype=np.float32) * bin_hz

    frames: list[dict[str, Any]] = []
    start = 0
    while start < samples.size:
        raw = np.zeros(frame_len, dtype=np.float32)
        end = min(start + frame_len, samples.size)
        seg = samples[start:end]
        raw[: seg.size] = seg
        rms = float(np.sqrt(np.mean(raw * raw)))
        if seg.size > 1:
            signs = seg >= 0.0
            zcr = float(np.sum(signs[1:] != signs[:-1])) / float(seg.size - 1)
        else:
            zcr = 0.0
        win = raw * hann
        mag = np.abs(np.fft.rfft(win)) * (2.0 / float(frame_len))
        f0 = _estimate_f0_acf_py(win, sr)

        m_sub = mag[1:]
        f_sub = freqs[1:]
        sum_mag = float(np.sum(m_sub))
        centroid = float(np.sum(f_sub * m_sub) / sum_mag) if sum_mag > 1e-8 else 0.0
        bw = (
            float(np.sqrt(np.sum(((f_sub - centroid) ** 2) * m_sub) / sum_mag))
            if sum_mag > 1e-8
            else 0.0
        )
        arith = sum_mag / float(max(1, m_sub.size))
        geo = float(np.exp(np.mean(np.log(m_sub + 1e-9))))
        flatness = min(1.0, max(0.0, geo / arith)) if arith > 1e-8 else 1.0
        ptm = float(np.max(m_sub) / arith) if arith > 1e-8 else 0.0

        frames.append(
            {
                "start_sample": start,
                "rms": rms,
                "zcr": zcr,
                "f0": f0,
                "centroid": centroid,
                "bw": bw,
                "flatness": flatness,
                "ptm": ptm,
                "mag": mag,
            }
        )
        if end == samples.size:
            break
        start += hop

    segments: list[tuple[int, int]] = []
    seg_start: int | None = None
    running_peak = 0.0
    valley_seen = False
    for idx, fm in enumerate(frames):
        active = fm["rms"] > energy_threshold
        if seg_start is None:
            if active:
                seg_start = idx
                running_peak = fm["rms"]
                valley_seen = False
        else:
            if not active:
                segments.append((seg_start, idx - 1))
                seg_start = None
                running_peak = 0.0
                valley_seen = False
            else:
                if fm["rms"] < running_peak * 0.35:
                    valley_seen = True
                prev_rms = frames[idx - 1]["rms"]
                if valley_seen and fm["rms"] > prev_rms * 2.0 and idx > seg_start:
                    segments.append((seg_start, idx - 1))
                    seg_start = idx
                    running_peak = fm["rms"]
                    valley_seen = False
                elif fm["rms"] > running_peak:
                    running_peak = fm["rms"]
    if seg_start is not None:
        segments.append((seg_start, len(frames) - 1))

    hop_s = float(hop) / float(sr)
    pulse_min_dur = min(min_duration_s, 0.015)
    out: list[RawAudioPrimitive] = []
    for s_idx, e_idx in segments:
        sf = frames[s_idx : e_idx + 1]
        s_samp = sf[0]["start_sample"]
        e_samp = min(samples.size, sf[-1]["start_sample"] + frame_len)
        start_s = float(s_samp) / float(sr)
        dur_s = float(e_samp - s_samp) / float(sr)
        peak_rms = max(f["rms"] for f in sf)
        if dur_s < min_duration_s and not (
            dur_s >= pulse_min_dur and peak_rms >= energy_threshold * 2.0
        ):
            continue

        mean_rms = sum(f["rms"] for f in sf) / float(len(sf))
        gain = max(0.02, min(1.0, peak_rms * 1.414))
        peak_idx = next((i for i, f in enumerate(sf) if f["rms"] >= peak_rms * 0.95), 0)
        attack_s = min(dur_s * 0.5, float(peak_idx + 1) * hop_s)
        rel_frames = 0
        for f in reversed(sf):
            if f["rms"] < peak_rms * 0.5:
                rel_frames += 1
            else:
                break
        release_s = min(dur_s * 0.5, float(max(1, rel_frames)) * hop_s)
        sustain = max(0.05, min(1.0, mean_rms / peak_rms)) if peak_rms > 1e-6 else 0.5
        decay_s = max(0.005, min(0.15, dur_s * 0.15))

        third = max(1, len(sf) // 3)
        f0_vals = [f["f0"] for f in sf[:third] if f["f0"] >= 40.0]
        f1_vals = [f["f0"] for f in sf[-third:] if f["f0"] >= 40.0]
        all_f0 = [f["f0"] for f in sf if f["f0"] >= 40.0]
        overall_f0 = float(np.median(all_f0)) if all_f0 else 0.0
        f0_hz = float(np.median(f0_vals)) if f0_vals else overall_f0
        f1_hz = float(np.median(f1_vals)) if f1_vals else f0_hz

        centroid = float(np.median([f["centroid"] for f in sf]))
        bw = max(40.0, float(np.median([f["bw"] for f in sf])))
        flatness = float(np.median([f["flatness"] for f in sf]))
        zcr = float(np.median([f["zcr"] for f in sf]))
        ptm = float(np.median([f["ptm"] for f in sf]))

        # Harmonic weights
        harmonics: tuple[float, ...] = (1.0,)
        if overall_f0 >= 40.0:
            avg_mag = np.mean([f["mag"] for f in sf], axis=0)
            nyq = float(sr) * 0.48
            weights: list[float] = []
            for h in range(1, 7):
                if overall_f0 * h >= nyq:
                    break
                cb = int(round((overall_f0 * h) / bin_hz))
                lo = max(1, cb - 2)
                hi = min(int(avg_mag.size) - 1, cb + 2)
                weights.append(float(np.max(avg_mag[lo : hi + 1])))
            if weights and weights[0] > 1e-7:
                harmonics = tuple([1.0] + [max(0.0, min(2.0, w / weights[0])) for w in weights[1:]])

        upper_sum = sum(harmonics[1:])
        is_chirp = (
            f0_hz >= 40.0 and f1_hz >= 40.0 and abs(f1_hz - f0_hz) / max(f0_hz, f1_hz) >= 0.10
        )
        is_noise = flatness >= 0.35 or (zcr >= 0.30 and ptm < 4.5)

        if dur_s <= 0.14 and attack_s <= 0.04 and not is_chirp:
            kind = "pulse"
            pf0 = overall_f0 if overall_f0 >= 40.0 else max(80.0, min(2000.0, centroid))
            out_f0, out_f1, out_h, conf = pf0, pf0, (1.0,), 0.90
        elif is_noise:
            kind = "noise"
            out_f0, out_f1, out_h, conf = (
                0.0,
                0.0,
                (1.0,),
                max(0.55, min(0.98, flatness)),
            )
        elif is_chirp:
            kind = "chirp"
            out_f0, out_f1, out_h, conf = f0_hz, f1_hz, (1.0,), 0.90
        elif overall_f0 >= 40.0 and upper_sum >= 0.22:
            kind = "harmonic"
            out_f0, out_f1, out_h, conf = overall_f0, overall_f0, harmonics, 0.92
        else:
            kind = "tone"
            tf0 = overall_f0 if overall_f0 >= 40.0 else max(60.0, centroid)
            out_f0, out_f1, out_h, conf = tf0, tf0, (1.0,), 0.88

        out.append(
            RawAudioPrimitive(
                kind=kind,
                start_s=start_s,
                duration_s=dur_s,
                f0_hz=out_f0,
                f1_hz=out_f1,
                harmonics=out_h,
                spectral_centroid_hz=centroid,
                bandwidth_hz=bw,
                spectral_flatness=flatness,
                zcr=zcr,
                gain=gain,
                attack_s=attack_s,
                decay_s=decay_s,
                sustain=sustain,
                release_s=release_s,
                confidence=conf,
            )
        )
        if len(out) >= max_events:
            break

    return sr, total_dur, out


def _extract_audio_primitives(
    wav_bytes: bytes,
    *,
    energy_threshold: float,
    min_duration_s: float,
    max_events: int,
    use_native: bool,
) -> tuple[int, float, list[RawAudioPrimitive]]:
    sr, samples = _decode_wav_python(wav_bytes)
    total_dur = float(samples.size) / float(sr)
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            native_prims = hbllm_perception_rs.extract_audio_primitives(
                wav_bytes,
                energy_threshold=energy_threshold,
                min_duration_s=min_duration_s,
                max_events=max_events,
            )
            return (
                sr,
                total_dur,
                [
                    RawAudioPrimitive(
                        kind=str(p.kind),
                        start_s=float(p.start_s),
                        duration_s=float(p.duration_s),
                        f0_hz=float(p.f0_hz),
                        f1_hz=float(p.f1_hz),
                        harmonics=tuple(float(h) for h in p.harmonics),
                        spectral_centroid_hz=float(p.spectral_centroid_hz),
                        bandwidth_hz=float(p.bandwidth_hz),
                        spectral_flatness=float(p.spectral_flatness),
                        zcr=float(p.zcr),
                        gain=float(p.gain),
                        attack_s=float(p.attack_s),
                        decay_s=float(p.decay_s),
                        sustain=float(p.sustain),
                        release_s=float(p.release_s),
                        confidence=float(p.confidence),
                    )
                    for p in native_prims
                ],
            )
        except ImportError:
            pass
    return _extract_audio_primitives_python(
        wav_bytes,
        energy_threshold=energy_threshold,
        min_duration_s=min_duration_s,
        max_events=max_events,
    )


def _primitive_to_sound_node(prim: RawAudioPrimitive, sound_id: str) -> SoundNode:
    op = SoundOp(prim.kind)
    env = EnvelopeADSR(
        attack_s=prim.attack_s,
        decay_s=prim.decay_s,
        sustain=prim.sustain,
        release_s=prim.release_s,
    )
    if op == SoundOp.NOISE:
        return SoundNode(
            op=SoundOp.NOISE,
            id=sound_id,
            spectral_centroid_hz=prim.spectral_centroid_hz,
            bandwidth_hz=prim.bandwidth_hz,
            envelope=env,
        )
    if op == SoundOp.CHIRP:
        return SoundNode(
            op=SoundOp.CHIRP,
            id=sound_id,
            f0_hz=prim.f0_hz,
            f1_hz=prim.f1_hz,
            envelope=env,
        )
    if op == SoundOp.HARMONIC:
        return SoundNode(
            op=SoundOp.HARMONIC,
            id=sound_id,
            f0_hz=prim.f0_hz,
            harmonics=prim.harmonics,
            envelope=env,
        )
    return SoundNode(
        op=op,
        id=sound_id,
        f0_hz=prim.f0_hz,
        envelope=env,
    )


class AudioToSymbolicDeRenderer:
    """De-renders WAV audio and speech spans into HCIR ``TransactionOperation``s."""

    def de_render(
        self,
        wav_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        speech_spans: Sequence[SpeechSpan | dict[str, Any]] = (),
        energy_threshold: float = 0.03,
        min_duration_s: float = 0.025,
        max_events: int = 64,
        commit_mode: str = "governed",
        evidence_store: Any | None = None,
        use_native: bool = True,
        adaptive_noise_floor: bool = False,
        auto_native_speech: bool = False,
        speech_workspace: Any | None = None,
        read_only: bool = False,
    ) -> AudioDeRenderResult:
        if not tenant_id:
            raise ValueError("tenant_id must be non-empty")
        if commit_mode not in ("governed", "hypothesis_only"):
            raise ValueError(f"Unsupported commit_mode {commit_mode!r}")

        proc_wav = wav_bytes
        eff_energy_thresh = energy_threshold
        if adaptive_noise_floor:
            proc_wav, eff_energy_thresh = _preprocess_noisy_wav(
                wav_bytes, energy_threshold=energy_threshold
            )

        sr, total_dur, primitives = _extract_audio_primitives(
            proc_wav,
            energy_threshold=eff_energy_thresh,
            min_duration_s=min_duration_s,
            max_events=max_events,
            use_native=use_native,
        )
        raw_speech: Sequence[SpeechSpan | dict[str, Any]] = speech_spans
        if auto_native_speech and not speech_spans and speech_workspace is not None:
            from hbllm.hcir.grounding.audio.native_speech import NativeSpeechGroundingEngine

            # Never perform nested side-effect commits before the outer transaction (MM-014).
            native_res = NativeSpeechGroundingEngine().recognize_speech_wav(
                speech_workspace,
                wav_bytes,
                tenant_id=tenant_id,
                scene_id=scene_id,
                commit_unknowns=False,
                use_native=use_native,
            )
            raw_speech = native_res.spans
        if read_only:
            evidence_store = None
        normalized_speech = [
            s if isinstance(s, SpeechSpan) else SpeechSpan.from_dict(s)
            for s in raw_speech
            if (s.text if isinstance(s, SpeechSpan) else str(s.get("text", "")).strip())
        ]

        scope = Scope(tenant_id=tenant_id)
        prov = Provenance(
            created_by="symbolic_audio_de_renderer",
            source_node="symbolic_audio_de_renderer",
        )
        audio_hash = hashlib.sha256(wav_bytes).hexdigest()
        obs_id = f"aud_obs_{scene_id}_{audio_hash[:12]}"
        transcript = " ".join(sp.text for sp in normalized_speech).strip()
        event_kind_summary = (
            "mixed_soundscape"
            if len({p.kind for p in primitives}) > 1
            else (primitives[0].kind if primitives else "silence")
        )

        evidence_ref = ""
        obs_props: dict[str, Any] = {"scene_id": scene_id}
        if evidence_store is not None:
            evidence_ref = str(evidence_store.put_wav(tenant_id, wav_bytes))
            obs_props["evidence_ref"] = evidence_ref

        obs_node = AudioObservationNode(
            id=obs_id,
            scope=scope,
            provenance=prov,
            lifecycle=NodeLifecycle.OBSERVED,
            audio_hash=audio_hash,
            label=f"De-rendered soundscape {scene_id} ({len(primitives)} events, {len(normalized_speech)} speech spans)",
            event_type=event_kind_summary,
            start_time=0.0,
            end_time=total_dur,
            duration=total_dur,
            transcript=transcript,
            raw_payload={
                "scene_id": scene_id,
                "sample_rate": sr,
                "duration_s": total_dur,
                "primitives_count": len(primitives),
            },
            sensor_source="symbolic_audio_de_renderer",
            properties=obs_props,
        )

        ops: list[TransactionOperation] = [
            TransactionOperation(op=TransactionOp.UPSERT_NODE, node=obs_node)
        ]

        acoustic_entries: list[dict[str, Any]] = []
        event_ids: list[str] = []
        hypothesis_ids: list[str] = []
        for idx, prim in enumerate(primitives):
            ev_id = f"snd_{scene_id}_ev_{idx}"
            hyp_id = f"hyp_aud_{scene_id}_ev_{idx}"
            sound_form = _primitive_to_sound_node(prim, sound_id=f"snd_{idx}")
            placement = AudioPlacement(
                start_s=prim.start_s,
                duration_s=prim.duration_s,
                gain=prim.gain,
            )
            ev_data: dict[str, Any] = {
                "scene_id": scene_id,
                "sound_form": sound_form.to_dict(),
                "placement": list(placement.as_tuple()),
                "track": 0,
                "sample_rate": sr,
                "total_duration_s": total_dur,
                "features": {
                    "kind": prim.kind,
                    "f0_hz": prim.f0_hz,
                    "f1_hz": prim.f1_hz,
                    "spectral_centroid_hz": prim.spectral_centroid_hz,
                    "bandwidth_hz": prim.bandwidth_hz,
                    "spectral_flatness": prim.spectral_flatness,
                    "zcr": prim.zcr,
                },
            }
            hyp_node = HypothesisNode(
                id=hyp_id,
                scope=scope,
                provenance=prov,
                lifecycle=(
                    NodeLifecycle.VALIDATED if commit_mode == "governed" else NodeLifecycle.OBSERVED
                ),
                statement=f"Acoustic hypothesis {prim.kind} at t={prim.start_s:.3f}s",
                confidence=prim.confidence,
                properties={
                    "scene_id": scene_id,
                    "observation_id": obs_id,
                    "audio_hypothesis": {
                        "target_event_id": ev_id,
                        "event_kind": f"acoustic_{prim.kind}",
                        "event_data": ev_data,
                        "event_timestamp": prim.start_s,
                        "confidence": prim.confidence,
                        "is_speech": False,
                        "start_s": prim.start_s,
                        "end_s": prim.start_s + prim.duration_s,
                    },
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=hyp_node))
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_ahyp_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.IDENTIFIES,
                        sources=[obs_id],
                        targets=[hyp_id],
                        provenance=prov,
                    ),
                )
            )
            hypothesis_ids.append(hyp_id)

            if commit_mode == "governed":
                ev_node = EventNode(
                    id=ev_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    event_kind=f"acoustic_{prim.kind}",
                    event_data=ev_data,
                    event_timestamp=prim.start_s,
                    confidence=prim.confidence,
                    properties={"scene_id": scene_id},
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=ev_node))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_aid_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[ev_id],
                            provenance=prov,
                        ),
                    )
                )
                acoustic_entries.append(
                    {
                        "id": ev_id,
                        "start_s": prim.start_s,
                        "end_s": prim.start_s + prim.duration_s,
                    }
                )
                event_ids.append(ev_id)
            else:
                acoustic_entries.append(
                    {
                        "id": ev_id,
                        "start_s": prim.start_s,
                        "end_s": prim.start_s + prim.duration_s,
                    }
                )

        # Temporal ordering & overlap edges across extracted acoustic events (governed mode)
        if commit_mode == "governed":
            for i in range(len(acoustic_entries)):
                a = acoustic_entries[i]
                for j in range(i + 1, len(acoustic_entries)):
                    b = acoustic_entries[j]
                    overlap = min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"])
                    if overlap > 0.01:
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge=HCIREdge(
                                    id=f"e_aov_{uuid.uuid4().hex[:10]}",
                                    edge_type=HCIREdgeType.OVERLAPPING,
                                    sources=[a["id"]],
                                    targets=[b["id"]],
                                    properties={"overlap_s": overlap},
                                    provenance=prov,
                                ),
                            )
                        )
                    elif a["end_s"] <= b["start_s"] + 0.025 and j == i + 1:
                        ops.append(
                            TransactionOperation(
                                op=TransactionOp.ADD_EDGE,
                                edge=HCIREdge(
                                    id=f"e_bef_{uuid.uuid4().hex[:10]}",
                                    edge_type=HCIREdgeType.BEFORE,
                                    sources=[a["id"]],
                                    targets=[b["id"]],
                                    properties={"gap_s": max(0.0, b["start_s"] - a["end_s"])},
                                    provenance=prov,
                                ),
                            )
                        )

        # Speech spans + DURING / PART_OF binding to overlapping acoustic events
        speech_event_ids: list[str] = []
        for idx, sp in enumerate(normalized_speech):
            sp_id = f"snd_{scene_id}_speech_{idx}"
            sp_hyp_id = f"hyp_aud_{scene_id}_speech_{idx}"
            sp_dur = max(0.01, sp.end_s - sp.start_s)
            speech_form = SoundNode(
                op=SoundOp.SPEECH,
                id=f"speech_{idx}",
                text=sp.text,
                lang=sp.lang,
                speaker_id=sp.speaker_id,
            )
            placement = AudioPlacement(start_s=sp.start_s, duration_s=sp_dur, gain=0.7)

            best_parent: dict[str, Any] | None = None
            best_ratio = 0.0
            for ac in acoustic_entries:
                overlap = min(sp.end_s, ac["end_s"]) - max(sp.start_s, ac["start_s"])
                if overlap > 0.0:
                    ratio = overlap / sp_dur
                    if ratio >= 0.4 and ratio > best_ratio:
                        best_ratio = ratio
                        best_parent = ac

            sp_data: dict[str, Any] = {
                "scene_id": scene_id,
                "sound_form": speech_form.to_dict(),
                "placement": list(placement.as_tuple()),
                "track": 1,
                "sample_rate": sr,
                "total_duration_s": total_dur,
                "speech": sp.to_dict(),
            }
            if best_parent is not None:
                sp_data["parent_event_id"] = best_parent["id"]
                sp_data["local_offset_s"] = sp.start_s - best_parent["start_s"]

            sp_hyp_node = HypothesisNode(
                id=sp_hyp_id,
                scope=scope,
                provenance=prov,
                lifecycle=(
                    NodeLifecycle.VALIDATED if commit_mode == "governed" else NodeLifecycle.OBSERVED
                ),
                statement=f"Speech hypothesis at t={sp.start_s:.3f}s",
                confidence=sp.confidence,
                properties={
                    "scene_id": scene_id,
                    "observation_id": obs_id,
                    "audio_hypothesis": {
                        "target_event_id": sp_id,
                        "event_kind": "acoustic_speech",
                        "event_data": sp_data,
                        "event_timestamp": sp.start_s,
                        "confidence": sp.confidence,
                        "is_speech": True,
                        "speech_parent_id": best_parent["id"] if best_parent is not None else None,
                        "overlap_ratio": best_ratio,
                        "local_offset_s": (
                            sp.start_s - best_parent["start_s"] if best_parent is not None else 0.0
                        ),
                    },
                },
            )
            ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=sp_hyp_node))
            ops.append(
                TransactionOperation(
                    op=TransactionOp.ADD_EDGE,
                    edge=HCIREdge(
                        id=f"e_shyp_{uuid.uuid4().hex[:10]}",
                        edge_type=HCIREdgeType.IDENTIFIES,
                        sources=[obs_id],
                        targets=[sp_hyp_id],
                        provenance=prov,
                    ),
                )
            )
            hypothesis_ids.append(sp_hyp_id)

            if commit_mode == "governed":
                sp_node = EventNode(
                    id=sp_id,
                    scope=scope,
                    provenance=prov,
                    lifecycle=NodeLifecycle.OBSERVED,
                    event_kind="acoustic_speech",
                    event_data=sp_data,
                    event_timestamp=sp.start_s,
                    confidence=sp.confidence,
                    properties={"scene_id": scene_id},
                )
                ops.append(TransactionOperation(op=TransactionOp.UPSERT_NODE, node=sp_node))
                ops.append(
                    TransactionOperation(
                        op=TransactionOp.ADD_EDGE,
                        edge=HCIREdge(
                            id=f"e_sid_{uuid.uuid4().hex[:10]}",
                            edge_type=HCIREdgeType.IDENTIFIES,
                            sources=[obs_id],
                            targets=[sp_id],
                            provenance=prov,
                        ),
                    )
                )
                if best_parent is not None:
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_sdur_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.DURING,
                                sources=[sp_id],
                                targets=[best_parent["id"]],
                                properties={"overlap_ratio": best_ratio},
                                provenance=prov,
                            ),
                        )
                    )
                    ops.append(
                        TransactionOperation(
                            op=TransactionOp.ADD_EDGE,
                            edge=HCIREdge(
                                id=f"e_spart_{uuid.uuid4().hex[:10]}",
                                edge_type=HCIREdgeType.PART_OF,
                                sources=[sp_id],
                                targets=[best_parent["id"]],
                                properties={
                                    "relation": "speech_on",
                                    "local_offset_s": sp.start_s - best_parent["start_s"],
                                },
                                provenance=prov,
                            ),
                        )
                    )
                speech_event_ids.append(sp_id)

        return AudioDeRenderResult(
            observation_node_id=obs_id,
            event_ids=event_ids,
            speech_event_ids=speech_event_ids,
            operations=ops,
            sample_rate=sr,
            duration_s=total_dur,
            primitives_count=len(primitives),
            speech_count=len(normalized_speech),
            hypothesis_ids=hypothesis_ids,
            evidence_ref=evidence_ref,
        )

    def commit_to_workspace(
        self,
        workspace: Any,
        wav_bytes: bytes,
        *,
        tenant_id: str,
        scene_id: str = "default",
        speech_spans: Sequence[SpeechSpan | dict[str, Any]] = (),
        energy_threshold: float = 0.03,
        min_duration_s: float = 0.025,
        max_events: int = 64,
        commit_mode: str = "governed",
        evidence_store: Any | None = None,
        use_native: bool = True,
        adaptive_noise_floor: bool = False,
        auto_native_speech: bool = False,
    ) -> AudioDeRenderResult:
        """De-render audio and commit resulting nodes/edges transactionally."""
        result = self.de_render(
            wav_bytes,
            tenant_id=tenant_id,
            scene_id=scene_id,
            speech_spans=speech_spans,
            energy_threshold=energy_threshold,
            min_duration_s=min_duration_s,
            max_events=max_events,
            commit_mode=commit_mode,
            evidence_store=evidence_store,
            use_native=use_native,
            adaptive_noise_floor=adaptive_noise_floor,
            auto_native_speech=auto_native_speech,
            speech_workspace=workspace,
        )
        workspace.commit_operations(
            result.operations,
            author="symbolic_audio_de_renderer",
            tenant_id=tenant_id,
        )
        return result
