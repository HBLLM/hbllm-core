"""Four-axis audio verification metrics and Stage 1A Python/Rust parity DSP bridge."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from hbllm.hcir.grounding.audio.de_renderer import RawAudioPrimitive, _decode_wav_python
from hbllm.hcir.grounding.contracts.audio_scene import (
    AudioVerificationMetrics,
    GroundTruthAudioEvent,
    SegmentReconstructionMeasurement,
)
from hbllm.hcir.nodes import EventNode


def _analyze_frames_py(
    samples: np.ndarray, sample_rate: int
) -> tuple[int, int, list[dict[str, Any]]]:
    frame_len = 512 if samples.size >= 512 else 64
    while frame_len * 2 <= samples.size and frame_len < 512:
        frame_len *= 2
    hop = max(16, frame_len // 2)
    hann = np.hanning(frame_len).astype(np.float32)
    sr = float(sample_rate)
    bin_hz = sr / float(frame_len)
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
    return frame_len, hop, frames


def _segment_frames_py(
    frames: Sequence[Mapping[str, Any]], energy_threshold: float
) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    seg_start: int | None = None
    running_peak = 0.0
    valley_seen = False
    for idx, fm in enumerate(frames):
        rms = float(fm["rms"])
        active = rms > energy_threshold
        if seg_start is None:
            if active:
                seg_start = idx
                running_peak = rms
                valley_seen = False
        else:
            if not active:
                segments.append((seg_start, idx - 1))
                seg_start = None
                running_peak = 0.0
                valley_seen = False
            else:
                if rms < running_peak * 0.35:
                    valley_seen = True
                prev_rms = float(frames[idx - 1]["rms"])
                if valley_seen and rms > prev_rms * 2.0 and idx > seg_start:
                    segments.append((seg_start, idx - 1))
                    seg_start = idx
                    running_peak = rms
                    valley_seen = False
                elif rms > running_peak:
                    running_peak = rms
    if seg_start is not None:
        segments.append((seg_start, len(frames) - 1))
    return segments


def _spectral_distance_frames(
    frames_a: Sequence[Mapping[str, Any]], frames_b: Sequence[Mapping[str, Any]]
) -> float:
    count = min(len(frames_a), len(frames_b))
    if count == 0:
        return 0.0
    diff_sum = 0.0
    total_sum = 0.0
    for idx in range(count):
        ma = frames_a[idx]["mag"][1:]
        mb = frames_b[idx]["mag"][1:]
        la = np.log1p(12.0 * ma)
        lb = np.log1p(12.0 * mb)
        diff_sum += float(np.sum(np.abs(la - lb)))
        total_sum += float(np.sum(la + lb))
    if total_sum < 1e-6:
        return 0.0
    return float(max(0.0, min(1.0, diff_sum / total_sum)))


def _envelope_distance_frames(
    frames_a: Sequence[Mapping[str, Any]], frames_b: Sequence[Mapping[str, Any]]
) -> float:
    count = min(len(frames_a), len(frames_b))
    if count == 0:
        return 0.0
    diff_sum = sum(abs(float(frames_a[i]["rms"]) - float(frames_b[i]["rms"])) for i in range(count))
    total_sum = sum(float(frames_a[i]["rms"]) + float(frames_b[i]["rms"]) for i in range(count))
    if total_sum < 1e-6:
        return 0.0
    return float(max(0.0, min(1.0, diff_sum / total_sum)))


def _interval_iou(a: tuple[float, float], b: tuple[float, float]) -> float:
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    if inter <= 0.0:
        return 0.0
    union = max(1e-6, max(a[1], b[1]) - min(a[0], b[0]))
    return max(0.0, min(1.0, inter / union))


def _greedy_interval_match(
    spans_a: Sequence[tuple[float, float]],
    spans_b: Sequence[tuple[float, float]],
) -> tuple[list[tuple[int, int, float]], float, float, float]:
    """Return ``(matched_pairs, mean_iou, mean_onset_err_s, mean_offset_err_s)``."""
    if not spans_a and not spans_b:
        return ([], 1.0, 0.0, 0.0)
    candidates: list[tuple[float, int, int]] = []
    for i, sa in enumerate(spans_a):
        for j, sb in enumerate(spans_b):
            iou = _interval_iou(sa, sb)
            if iou > 0.0:
                candidates.append((iou, i, j))
    candidates.sort(key=lambda t: t[0], reverse=True)

    used_a: set[int] = set()
    used_b: set[int] = set()
    matched: list[tuple[int, int, float]] = []
    iou_sum = 0.0
    onset_sum = 0.0
    offset_sum = 0.0
    for iou, i, j in candidates:
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        matched.append((i, j, iou))
        iou_sum += iou
        onset_sum += abs(spans_a[i][0] - spans_b[j][0])
        offset_sum += abs(spans_a[i][1] - spans_b[j][1])

    unmatched_dur = sum(
        max(0.0, spans_a[i][1] - spans_a[i][0]) for i in range(len(spans_a)) if i not in used_a
    ) + sum(max(0.0, spans_b[j][1] - spans_b[j][0]) for j in range(len(spans_b)) if j not in used_b)
    denom = float(max(1, max(len(spans_a), len(spans_b))))
    mean_iou = max(0.0, min(1.0, iou_sum / denom))
    mean_onset = (onset_sum + 0.5 * unmatched_dur) / denom
    mean_offset = (offset_sum + 0.5 * unmatched_dur) / denom
    return matched, mean_iou, mean_onset, mean_offset


def compute_segmented_audio_residuals(
    wav_a_bytes: bytes,
    wav_b_bytes: bytes,
    windows: Sequence[tuple[float, float]],
    *,
    use_native: bool = True,
) -> list[dict[str, float]]:
    """Compute per-window acoustic and envelope residuals via Rust ALU or Python parity."""
    win_list = [(float(s), float(e)) for s, e in windows]
    if not win_list:
        return []
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            raw = hbllm_perception_rs.compute_segmented_audio_residuals(
                wav_a_bytes, wav_b_bytes, win_list
            )
            return [{str(k): float(v) for k, v in item.items()} for item in raw]
        except ImportError:
            pass

    sr, a = _decode_wav_python(wav_a_bytes)
    _, b = _decode_wav_python(wav_b_bytes)
    max_dur = float(max(a.size, b.size)) / float(sr)
    out: list[dict[str, float]] = []
    for ws_raw, we_raw in win_list:
        if not math.isfinite(ws_raw) or not math.isfinite(we_raw) or we_raw <= ws_raw:
            raise ValueError(f"Invalid segment window ({ws_raw}, {we_raw}): end must exceed start")
        ws = max(0.0, min(max_dur, ws_raw))
        we = max(ws + (1.0 / float(sr)), min(max_dur, we_raw))
        s_idx = int(math.floor(ws * float(sr)))
        e_idx = max(s_idx + 1, int(math.ceil(we * float(sr))))
        win_len = max(64, e_idx - s_idx)
        seg_a = np.zeros(win_len, dtype=np.float32)
        seg_b = np.zeros(win_len, dtype=np.float32)
        if s_idx < a.size:
            ca = min(a.size, e_idx) - s_idx
            seg_a[:ca] = a[s_idx : s_idx + ca]
        if s_idx < b.size:
            cb = min(b.size, e_idx) - s_idx
            seg_b[:cb] = b[s_idx : s_idx + cb]
        _, _, fa = _analyze_frames_py(seg_a, sr)
        _, _, fb = _analyze_frames_py(seg_b, sr)
        out.append(
            {
                "start_s": ws,
                "end_s": we,
                "acoustic_error": _spectral_distance_frames(fa, fb),
                "envelope_error": _envelope_distance_frames(fa, fb),
            }
        )
    return out


def compute_audio_temporal_alignment(
    wav_a_bytes: bytes,
    wav_b_bytes: bytes,
    *,
    energy_threshold: float = 0.03,
    use_native: bool = True,
) -> dict[str, float]:
    """Compute active-span IoU, boundary errors, and envelope distance."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            res = hbllm_perception_rs.compute_audio_temporal_alignment(
                wav_a_bytes, wav_b_bytes, energy_threshold=float(energy_threshold)
            )
            return {str(k): float(v) for k, v in res.items()}
        except ImportError:
            pass

    if energy_threshold <= 0.0:
        raise ValueError("energy_threshold must be > 0")
    sr, a = _decode_wav_python(wav_a_bytes)
    _, b = _decode_wav_python(wav_b_bytes)
    max_len = max(a.size, b.size)
    pa = np.zeros(max_len, dtype=np.float32)
    pb = np.zeros(max_len, dtype=np.float32)
    pa[: a.size] = a
    pb[: b.size] = b
    flen_a, _, fa = _analyze_frames_py(pa, sr)
    flen_b, _, fb = _analyze_frames_py(pb, sr)
    env_err = _envelope_distance_frames(fa, fb)
    spans_a = [
        (
            float(fa[s]["start_sample"]) / float(sr),
            float(min(max_len, fa[e]["start_sample"] + flen_a)) / float(sr),
        )
        for s, e in _segment_frames_py(fa, energy_threshold)
    ]
    spans_b = [
        (
            float(fb[s]["start_sample"]) / float(sr),
            float(min(max_len, fb[e]["start_sample"] + flen_b)) / float(sr),
        )
        for s, e in _segment_frames_py(fb, energy_threshold)
    ]
    _, mean_iou, mean_onset, mean_offset = _greedy_interval_match(spans_a, spans_b)
    temporal_err = max(0.0, min(1.0, 0.5 * (1.0 - mean_iou) + 0.5 * env_err))
    return {
        "temporal_error": temporal_err,
        "mean_iou": mean_iou,
        "mean_onset_error_s": mean_onset,
        "mean_offset_error_s": mean_offset,
        "envelope_error": env_err,
    }


def extract_audio_window_signature(
    wav_bytes: bytes,
    start_s: float,
    end_s: float,
    *,
    use_native: bool = True,
) -> dict[str, Any]:
    """Extract domain-blind spectral and temporal envelope signatures over `[start_s, end_s]`."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            raw = hbllm_perception_rs.extract_audio_window_signature(
                wav_bytes, float(start_s), float(end_s)
            )
            return dict(raw)
        except ImportError:
            pass

    from hbllm.hcir.grounding.audio.de_renderer import _estimate_f0_acf_py

    sr, samples = _decode_wav_python(wav_bytes)
    if not math.isfinite(start_s) or not math.isfinite(end_s) or end_s <= start_s:
        raise ValueError(f"Invalid window ({start_s}, {end_s})")
    s_idx = min(samples.size - 1, max(0, int(math.floor(start_s * float(sr)))))
    e_idx = max(s_idx + 1, min(samples.size, int(math.ceil(end_s * float(sr)))))
    seg = samples[s_idx:e_idx]
    pad = np.zeros(max(64, seg.size), dtype=np.float32)
    pad[: seg.size] = seg
    flen, hop, frames = _analyze_frames_py(pad, sr)
    hann = np.hanning(flen).astype(np.float32)
    f0_list: list[float] = []
    for fm in frames:
        st = int(fm["start_sample"])
        raw = np.zeros(flen, dtype=np.float32)
        chunk = pad[st : min(pad.size, st + flen)]
        raw[: chunk.size] = chunk
        fm["f0"] = _estimate_f0_acf_py(raw * hann, sr)
        if fm["f0"] >= 40.0:
            f0_list.append(float(fm["f0"]))

    rms_mean = float(np.mean([fm["rms"] for fm in frames]))
    rms_peak = float(max(fm["rms"] for fm in frames))
    crest = max(1.0, min(20.0, rms_peak / rms_mean)) if rms_mean > 1e-6 else 1.0
    dur_s = max(1.0 / float(sr), float(e_idx - s_idx) / float(sr))
    hop_s = float(hop) / float(sr)
    peak_idx = next((i for i, f in enumerate(frames) if f["rms"] >= rms_peak * 0.95), 0)
    attack_s = min(dur_s * 0.5, float(peak_idx + 1) * hop_s)
    rel_frames = 0
    for f in reversed(frames):
        if f["rms"] < rms_peak * 0.5:
            rel_frames += 1
        else:
            break
    release_s = min(dur_s * 0.5, float(max(1, rel_frames)) * hop_s)
    third = max(1, len(frames) // 3)
    overall_f0 = float(np.median(f0_list)) if f0_list else 0.0
    f0_start_vals = [float(f["f0"]) for f in frames[:third] if f["f0"] >= 40.0]
    f1_end_vals = [float(f["f0"]) for f in frames[-third:] if f["f0"] >= 40.0]
    f0_hz = float(np.median(f0_start_vals)) if f0_start_vals else overall_f0
    f1_hz = float(np.median(f1_end_vals)) if f1_end_vals else f0_hz
    d_log_f0 = math.log(f1_hz / f0_hz) if f0_hz >= 40.0 and f1_hz >= 40.0 else 0.0

    flux = 0.0
    if len(frames) > 1:
        for idx in range(1, len(frames)):
            m0 = frames[idx - 1]["mag"][1:]
            m1 = frames[idx]["mag"][1:]
            denom = float(np.sum(m0 + m1))
            if denom > 1e-6:
                flux += float(np.sum(np.abs(m1 - m0))) / denom
        flux /= float(len(frames) - 1)

    bin_hz = float(sr) / float(flen)
    freqs = np.arange(flen // 2 + 1, dtype=np.float32)[1:] * bin_hz
    bands = [0.0, 0.0, 0.0, 0.0]
    m_b0 = freqs < 300.0
    m_b1 = (freqs >= 300.0) & (freqs < 1000.0)
    m_b2 = (freqs >= 1000.0) & (freqs < 3000.0)
    m_b3 = freqs >= 3000.0
    for f in frames:
        m = f["mag"][1:]
        bands[0] += float(np.sum(m[m_b0]))
        bands[1] += float(np.sum(m[m_b1]))
        bands[2] += float(np.sum(m[m_b2]))
        bands[3] += float(np.sum(m[m_b3]))
    bsum = sum(bands)
    if bsum > 1e-8:
        bands = [b / bsum for b in bands]

    return {
        "rms_mean": rms_mean,
        "rms_peak": rms_peak,
        "crest_factor": crest,
        "f0_hz": f0_hz,
        "f1_hz": f1_hz,
        "delta_log_f0": d_log_f0,
        "spectral_centroid_hz": float(np.median([f["centroid"] for f in frames])),
        "bandwidth_hz": max(40.0, float(np.median([f["bw"] for f in frames]))),
        "spectral_flatness": float(np.median([f["flatness"] for f in frames])),
        "zcr": float(np.median([f["zcr"] for f in frames])),
        "peak_to_mean_ratio": float(np.median([f["ptm"] for f in frames])),
        "spectral_flux": max(0.0, min(1.0, flux)),
        "band_ratios": bands,
        "attack_ratio": max(0.0, min(1.0, attack_s / dur_s)),
        "release_ratio": max(0.0, min(1.0, release_s / dur_s)),
    }


def _estimate_f0_from_mag_py(mag: np.ndarray, sample_rate: int, frame_len: int) -> float:
    if mag.size < 4:
        return 0.0
    bin_hz = float(sample_rate) / float(frame_len)
    min_bin = max(1, int(math.ceil(40.0 / bin_hz)))
    if min_bin >= mag.size:
        return 0.0
    peak_bin = int(min_bin + int(np.argmax(mag[min_bin:])))
    peak_val = float(mag[peak_bin])
    if peak_val <= 1e-6:
        return 0.0
    chosen = peak_bin
    for div in (2, 3):
        cand = peak_bin // div
        if cand >= min_bin and cand > 0:
            lo = max(min_bin, cand - 1)
            hi = min(int(mag.size) - 1, cand + 1)
            sub_idx = int(lo + int(np.argmax(mag[lo : hi + 1])))
            if float(mag[sub_idx]) >= peak_val * 0.45:
                chosen = sub_idx
    refined = float(chosen)
    if min_bin < chosen < mag.size - 1:
        y0, y1, y2 = float(mag[chosen - 1]), float(mag[chosen]), float(mag[chosen + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-7:
            refined = float(chosen) + max(-0.5, min(0.5, 0.5 * (y0 - y2) / denom))
    return max(40.0, refined * bin_hz)


def extract_residual_audio_primitives(
    orig_wav_bytes: bytes,
    synth_wav_bytes: bytes,
    *,
    residual_threshold: float = 0.035,
    min_duration_s: float = 0.025,
    max_events: int = 16,
    use_native: bool = True,
) -> list[RawAudioPrimitive]:
    """Phase-invariant STFT residual pursuit recovering missing spectral primitives."""
    if use_native:
        try:
            import hbllm_perception_rs  # type: ignore[import-not-found]

            raw = hbllm_perception_rs.extract_residual_audio_primitives(
                orig_wav_bytes,
                synth_wav_bytes,
                residual_threshold=float(residual_threshold),
                min_duration_s=float(min_duration_s),
                max_events=int(max_events),
            )
            return [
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
                for p in raw
            ]
        except ImportError:
            pass

    sr, orig = _decode_wav_python(orig_wav_bytes)
    _, synth = _decode_wav_python(synth_wav_bytes)
    max_len = max(orig.size, synth.size)
    op = np.zeros(max_len, dtype=np.float32)
    sp = np.zeros(max_len, dtype=np.float32)
    op[: orig.size] = orig
    sp[: synth.size] = synth
    flen, hop, fo = _analyze_frames_py(op, sr)
    _, _, fs = _analyze_frames_py(sp, sr)
    count = min(len(fo), len(fs))
    if count == 0:
        return []
    bin_hz = float(sr) / float(flen)
    freqs = np.arange(flen // 2 + 1, dtype=np.float32) * bin_hz

    res_frames: list[dict[str, Any]] = []
    for i in range(count):
        mag_res = np.maximum(0.0, fo[i]["mag"] - fs[i]["mag"]).astype(np.float32)
        mag_res[0] = 0.0
        m_sub = mag_res[1:]
        f_sub = freqs[1:]
        res_rms = float(np.sqrt(np.sum(m_sub * m_sub))) * 1.155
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
        zcr = min(1.0, max(0.0, 2.0 * centroid / float(sr))) if sum_mag > 1e-8 else 0.0
        f0 = (
            _estimate_f0_from_mag_py(mag_res, sr, flen)
            if (res_rms > residual_threshold * 0.5 and flatness < 0.38)
            else 0.0
        )
        res_frames.append(
            {
                "start_sample": fo[i]["start_sample"],
                "rms": res_rms,
                "zcr": zcr,
                "f0": f0,
                "centroid": centroid,
                "bw": bw,
                "flatness": flatness,
                "ptm": ptm,
                "mag": mag_res,
            }
        )

    hop_s = float(hop) / float(sr)
    pulse_min_dur = min(min_duration_s, 0.015)
    out: list[RawAudioPrimitive] = []
    for s_idx, e_idx in _segment_frames_py(res_frames, residual_threshold):
        sf = res_frames[s_idx : e_idx + 1]
        s_samp = int(sf[0]["start_sample"])
        e_samp = min(max_len, int(sf[-1]["start_sample"]) + flen)
        start_s = float(s_samp) / float(sr)
        dur_s = float(e_samp - s_samp) / float(sr)
        peak_rms = max(float(f["rms"]) for f in sf)
        if dur_s < min_duration_s and not (
            dur_s >= pulse_min_dur and peak_rms >= residual_threshold * 2.0
        ):
            continue
        mean_rms = sum(float(f["rms"]) for f in sf) / float(len(sf))
        gain = max(0.02, min(1.0, peak_rms * 1.414))
        peak_idx = next((idx for idx, f in enumerate(sf) if f["rms"] >= peak_rms * 0.95), 0)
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
        f0_vals = [float(f["f0"]) for f in sf[:third] if f["f0"] >= 40.0]
        f1_vals = [float(f["f0"]) for f in sf[-third:] if f["f0"] >= 40.0]
        all_f0 = [float(f["f0"]) for f in sf if f["f0"] >= 40.0]
        overall_f0 = float(np.median(all_f0)) if all_f0 else 0.0
        f0_hz = float(np.median(f0_vals)) if f0_vals else overall_f0
        f1_hz = float(np.median(f1_vals)) if f1_vals else f0_hz
        centroid = float(np.median([f["centroid"] for f in sf]))
        bw = max(40.0, float(np.median([f["bw"] for f in sf])))
        flatness = float(np.median([f["flatness"] for f in sf]))
        zcr = float(np.median([f["zcr"] for f in sf]))
        ptm = float(np.median([f["ptm"] for f in sf]))
        is_chirp = (
            f0_hz >= 40.0 and f1_hz >= 40.0 and abs(f1_hz - f0_hz) / max(f0_hz, f1_hz) >= 0.10
        )
        is_noise = flatness >= 0.35 or (zcr >= 0.30 and ptm < 4.5)
        if dur_s <= 0.14 and attack_s <= 0.04 and not is_chirp:
            kind = "pulse"
            pf0 = overall_f0 if overall_f0 >= 40.0 else max(80.0, min(2000.0, centroid))
            out_f0, out_f1, conf = pf0, pf0, 0.90
        elif is_noise:
            kind = "noise"
            out_f0, out_f1, conf = 0.0, 0.0, max(0.55, min(0.98, flatness))
        elif is_chirp:
            kind = "chirp"
            out_f0, out_f1, conf = f0_hz, f1_hz, 0.90
        else:
            kind = "tone"
            tf0 = overall_f0 if overall_f0 >= 40.0 else max(60.0, centroid)
            out_f0, out_f1, conf = tf0, tf0, 0.88

        out.append(
            RawAudioPrimitive(
                kind=kind,
                start_s=start_s,
                duration_s=dur_s,
                f0_hz=out_f0,
                f1_hz=out_f1,
                harmonics=(1.0,),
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
    return out


@dataclass(frozen=True)
class _PredictedSpan:
    seg_id: str
    kind: str
    start_s: float
    end_s: float


def _normalize_predicted_span(item: EventNode | Mapping[str, Any], idx: int) -> _PredictedSpan:
    if isinstance(item, EventNode):
        pl = item.event_data.get("placement")
        if isinstance(pl, (list, tuple)) and len(pl) >= 2:
            s = float(pl[0])
            d = max(0.01, float(pl[1]))
        else:
            s = float(item.event_timestamp)
            d = 0.25
        kind = item.event_kind.removeprefix("acoustic_")
        return _PredictedSpan(seg_id=item.id, kind=kind, start_s=s, end_s=s + d)

    seg_id = str(item.get("segment_id") or item.get("id") or f"seg_{idx}")
    s = float(item.get("start_s", 0.0))
    if "end_s" in item and item["end_s"] is not None:
        e = max(s + 0.01, float(item["end_s"]))
    else:
        e = s + max(0.01, float(item.get("duration_s", 0.25)))
    kind = str(item.get("kind", "")).removeprefix("acoustic_")
    return _PredictedSpan(seg_id=seg_id, kind=kind, start_s=s, end_s=e)


def evaluate_audio_verification(
    original_wav_bytes: bytes,
    synthesized_wav_bytes: bytes,
    *,
    predicted_events: Sequence[EventNode | Mapping[str, Any]] = (),
    ground_truth_events: Sequence[GroundTruthAudioEvent | Mapping[str, Any]] | None = None,
    predicted_semantic_labels: Mapping[str, str] | None = None,
    energy_threshold: float = 0.03,
    use_native: bool = True,
) -> AudioVerificationMetrics:
    """Evaluate 4-axis symbolic audio verification without fabricating missing GT labels."""
    from hbllm.hcir.grounding.audio.projector import _compute_audio_residual

    sr, orig_samples = _decode_wav_python(original_wav_bytes)
    sr_s, synth_samples = _decode_wav_python(synthesized_wav_bytes)
    compared_duration_s = max(
        float(orig_samples.size) / float(sr),
        float(synth_samples.size) / float(sr_s),
    )

    acoustic_err = _compute_audio_residual(
        original_wav_bytes, synthesized_wav_bytes, use_native=use_native
    )
    pcm_align = compute_audio_temporal_alignment(
        original_wav_bytes,
        synthesized_wav_bytes,
        energy_threshold=energy_threshold,
        use_native=use_native,
    )

    pred_spans = [_normalize_predicted_span(ev, i) for i, ev in enumerate(predicted_events)]
    seg_residuals = (
        compute_segmented_audio_residuals(
            original_wav_bytes,
            synthesized_wav_bytes,
            [(sp.start_s, sp.end_s) for sp in pred_spans],
            use_native=use_native,
        )
        if pred_spans
        else []
    )

    gt_list = [
        g if isinstance(g, GroundTruthAudioEvent) else GroundTruthAudioEvent.from_dict(g)
        for g in (ground_truth_events or ())
    ]

    pred_match_info: dict[int, tuple[int, float, float, float]] = {}
    matched_pairs: list[tuple[int, int, float]] = []
    gt_to_pred: dict[int, tuple[int, float]] = {}

    if gt_list:
        matched_pairs, gt_iou, gt_onset, gt_offset = _greedy_interval_match(
            [(sp.start_s, sp.end_s) for sp in pred_spans],
            [(g.start_s, g.end_s) for g in gt_list],
        )
        for p_idx, g_idx, iou in matched_pairs:
            onset_e = abs(pred_spans[p_idx].start_s - gt_list[g_idx].start_s)
            offset_e = abs(pred_spans[p_idx].end_s - gt_list[g_idx].end_s)
            pred_match_info[p_idx] = (g_idx, iou, onset_e, offset_e)
            gt_to_pred[g_idx] = (p_idx, iou)

        mean_iou = 0.5 * gt_iou + 0.5 * pcm_align["mean_iou"]
        mean_onset = 0.5 * gt_onset + 0.5 * pcm_align["mean_onset_error_s"]
        mean_offset = 0.5 * gt_offset + 0.5 * pcm_align["mean_offset_error_s"]
        temporal_err = max(
            0.0, min(1.0, 0.5 * (1.0 - mean_iou) + 0.5 * pcm_align["envelope_error"])
        )

        tp = sum(
            1
            for p_idx, g_idx, iou in matched_pairs
            if iou >= 0.2 and pred_spans[p_idx].kind == gt_list[g_idx].kind
        )
        prec = float(tp) / float(max(1, len(pred_spans)))
        rec = float(tp) / float(max(1, len(gt_list)))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        prim_class_err: float | None = max(0.0, min(1.0, 1.0 - f1))
    else:
        mean_iou = pcm_align["mean_iou"]
        mean_onset = pcm_align["mean_onset_error_s"]
        mean_offset = pcm_align["mean_offset_error_s"]
        temporal_err = pcm_align["temporal_error"]
        prim_class_err = None

    labeled_gt_indices = [idx for idx, g in enumerate(gt_list) if g.semantic_label is not None]
    if not labeled_gt_indices:
        semantic_err: float | None = None
    else:
        sem_map = predicted_semantic_labels or {}
        correct = 0
        for g_idx in labeled_gt_indices:
            match = gt_to_pred.get(g_idx)
            if match is None or match[1] < 0.1:
                continue
            pred_id = pred_spans[match[0]].seg_id
            if sem_map.get(pred_id) == gt_list[g_idx].semantic_label:
                correct += 1
        semantic_err = 1.0 - (float(correct) / float(len(labeled_gt_indices)))

    seg_measurements: list[SegmentReconstructionMeasurement] = []
    for idx, sp in enumerate(pred_spans):
        res_entry = seg_residuals[idx]
        minfo = pred_match_info.get(idx)
        if minfo is not None:
            g_idx, s_iou, s_onset, s_offset = minfo
            ref_id: str | None = gt_list[g_idx].event_id
            ref_kind: str | None = gt_list[g_idx].kind
        else:
            s_iou = pcm_align["mean_iou"]
            s_onset = pcm_align["mean_onset_error_s"]
            s_offset = pcm_align["mean_offset_error_s"]
            ref_id = None
            ref_kind = None
        seg_measurements.append(
            SegmentReconstructionMeasurement(
                segment_id=sp.seg_id,
                start_s=sp.start_s,
                end_s=sp.end_s,
                acoustic_error=float(res_entry["acoustic_error"]),
                envelope_error=float(res_entry["envelope_error"]),
                temporal_iou=float(s_iou),
                onset_error_s=float(s_onset),
                offset_error_s=float(s_offset),
                matched_reference_id=ref_id,
                predicted_kind=sp.kind,
                reference_kind=ref_kind,
            )
        )

    return AudioVerificationMetrics(
        acoustic_reconstruction_error=float(acoustic_err),
        temporal_reconstruction_error=float(temporal_err),
        primitive_classification_error=prim_class_err,
        semantic_grounding_error=semantic_err,
        compared_duration_s=float(compared_duration_s),
        sample_rate=int(sr),
        mean_temporal_iou=float(mean_iou),
        mean_onset_error_s=float(mean_onset),
        mean_offset_error_s=float(mean_offset),
        segment_measurements=tuple(seg_measurements),
    )


__all__ = [
    "compute_audio_temporal_alignment",
    "compute_segmented_audio_residuals",
    "evaluate_audio_verification",
    "extract_audio_window_signature",
    "extract_residual_audio_primitives",
]
